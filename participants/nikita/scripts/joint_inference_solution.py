"""Competition-style row-wise ONNX + routed weighted F2-192 inference.

The class keeps ONNX and F2 history on every row.  XGBoost trees are invoked
only after the causal router decision.  ``benchmark`` measures the actual
``PredictionModel.predict`` contract on one pinned logical CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if (PACKAGE_ROOT / "models").is_dir():
    OUT = PACKAGE_ROOT
    CONFIG = PACKAGE_ROOT / "config/solution_config.json"
    ONNX_MODEL = PACKAGE_ROOT / "models/baseline.onnx"
    A_MODEL = PACKAGE_ROOT / "models/weighted_f2_192.json"
else:
    OUT = ROOT / "participants/nikita/data/outputs/joint_inference_study"
    CONFIG = OUT / "solution_config.json"
    ONNX_MODEL = ROOT / "data/baseline/baseline.onnx"
    A_MODEL = OUT.parent / "boosting_potential_study/weighted_capacity_train3/model_multioutput.json"
RAW_COLUMNS = [
    f"i{i}_{group}{j}" for i in range(2)
    for group, count in (("p",22),("v",22),("dp",4),("dv",4)) for j in range(count)
] + [f"a{i}" for i in range(8)]


def import_xgboost():
    try:
        import xgboost as xgb
        return xgb
    except (ImportError, ModuleNotFoundError):
        # Local study environment has ORT under Python 3.11 and XGBoost's
        # pure-Python wrapper/DLL under the sibling Python 3.10 environment.
        # The competition package uses a normal installed xgboost.  This narrow
        # fallback is only for the reproducible local joint benchmark.
        site = os.environ.get("JOINT_XGBOOST_SITE")
        if not site:
            raise
        scipy = types.ModuleType("scipy"); scipy.__path__=[]
        sparse = types.ModuleType("scipy.sparse")
        dummy = type("csr_matrix",(),{})
        for name in ("csr_matrix","csr_array","csc_matrix","csc_array","coo_matrix","coo_array","spmatrix"):
            setattr(sparse,name,dummy)
        special=types.ModuleType("scipy.special")
        special.softmax=lambda x,axis=None: np.exp(x-np.max(x,axis=axis,keepdims=True))/np.exp(x-np.max(x,axis=axis,keepdims=True)).sum(axis=axis,keepdims=True)
        special.expit=lambda x:1/(1+np.exp(-x))
        scipy.sparse=sparse;scipy.special=special
        sys.modules.update({"scipy":scipy,"scipy.sparse":sparse,"scipy.special":special})
        sys.path.append(site)
        import xgboost as xgb
        return xgb


class OnlineF2:
    def __init__(self,names:list[str]):
        self.names=names;self.pos={name:i for i,name in enumerate(RAW_COLUMNS)}
        self.raw_columns=[];self.delta=[];self.ema=[]
        for out,name in enumerate(names):
            if name in self.pos:self.raw_columns.append((out,self.pos[name]));continue
            bits=name.split("_");kind="_".join(bits[:2]);lag=int(bits[2]);raw_name="_".join(bits[3:])
            if kind in {"p_delta","vt_delta"}:self.delta.append((out,self.pos[raw_name],lag))
            else:self.ema.append((out,self.pos[raw_name],lag))
        self.raw_out=np.asarray([x[0] for x in self.raw_columns]);self.raw_ix=np.asarray([x[1] for x in self.raw_columns])
        self.delta_out=np.asarray([x[0] for x in self.delta]);self.delta_ix=np.asarray([x[1] for x in self.delta]);self.delta_lag=np.asarray([x[2] for x in self.delta])
        self.ema_out=np.asarray([x[0] for x in self.ema]);self.ema_ix=np.asarray([x[1] for x in self.ema]);spans=np.asarray([x[2] for x in self.ema])
        self.alpha=(2/(spans+1)).astype(np.float32);self.reset()

    def reset(self):
        self.history=np.zeros((65,112),np.float32);self.previous=np.zeros(112,np.float32);self.ema_state=np.zeros(len(self.ema),np.float32);self.step=-1

    def update(self,state:np.ndarray,step:int) -> np.ndarray:
        if step==0:self.reset()
        if step!=self.step+1:raise ValueError("F2 rows must be consecutive")
        state=np.asarray(state,np.float32);out=np.empty(len(self.names),np.float32)
        out[self.raw_out]=state[self.raw_ix]
        if len(self.delta):
            available=step>=self.delta_lag;values=np.zeros(len(self.delta),np.float32)
            if np.any(available):
                slots=(step-self.delta_lag[available])%65
                values[available]=state[self.delta_ix[available]]-self.history[slots,self.delta_ix[available]]
            out[self.delta_out]=values
        if len(self.ema):
            change=np.zeros(len(self.ema),np.float32) if step==0 else state[self.ema_ix]-self.previous[self.ema_ix]
            self.ema_state=self.alpha*change+(1-self.alpha)*self.ema_state;out[self.ema_out]=self.ema_state
        self.history[step%65]=state;self.previous[:]=state;self.step=step
        return out


class PredictionModel:
    def __init__(self,budget:float=.25,enable_boost:bool=True,config_path:Path=CONFIG):
        config=json.loads(Path(config_path).read_text(encoding="utf-8"));self.config=config;self.budget=float(budget);self.enable_boost=enable_boost
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1;options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL;options.use_per_session_threads=True
        options.add_session_config_entry("session.intra_op.allow_spinning","0");options.add_session_config_entry("session.inter_op.allow_spinning","0")
        self.session=ort.InferenceSession(str(ONNX_MODEL),sess_options=options,providers=["CPUExecutionProvider"])
        self.hidden_0=np.zeros((1,1,128),np.float32);self.hidden_1=np.zeros((1,1,128),np.float32);self.current_seq=None;self.previous_step=None
        self.boost_calls=0;self.required_rows=0
        if enable_boost:
            xgb=import_xgboost();self.booster=xgb.Booster();self.booster.load_model(A_MODEL);self.booster.set_param({"nthread":1});self.f2=OnlineF2(config["schemas"]["f2"])
        self.router=config["routers"].get(str(self.budget),{})

    @staticmethod
    def affine(value:np.ndarray,params:list[dict]) -> np.ndarray:
        return np.asarray([params[k]["slope"]*value[k]+params[k]["intercept"] for k in range(2)],np.float32)

    def selected(self,prediction:np.ndarray) -> bool:
        if self.budget>=1:return True
        if self.budget<=0:return False
        feature=self.router["feature"]
        if feature=="onnx_abs_mean":value=float(np.mean(np.abs(prediction)))
        elif feature=="onnx_target_gap":value=float(abs(prediction[0]-prediction[1]))
        elif feature=="onnx_sum_abs":value=float(abs(prediction[0]+prediction[1]))
        else:raise RuntimeError(f"packaged router feature is unsupported online: {feature}")
        return value>=self.router["threshold"] if self.router["direction"]=="high" else value<=self.router["threshold"]

    def predict(self,data_point):
        seq=int(data_point.seq_ix);step=int(data_point.step_in_seq)
        if self.current_seq!=seq:
            if step!=0:raise ValueError("new sequence must start at zero")
            self.current_seq=seq;self.previous_step=None;self.hidden_0.fill(0);self.hidden_1.fill(0)
            if self.enable_boost:self.f2.reset()
        if self.previous_step is not None and step!=self.previous_step+1:raise ValueError("rows must be ordered")
        self.previous_step=step;state=np.asarray(data_point.state,np.float32)
        prediction,self.hidden_0,self.hidden_1=self.session.run(None,{"features":state.reshape(1,1,112),"hidden_0":self.hidden_0,"hidden_1":self.hidden_1})
        raw_onnx=np.asarray(prediction[0,0],np.float32);features=self.f2.update(state,step) if self.enable_boost else None
        if not data_point.need_prediction:return None
        self.required_rows+=1;onnx=self.affine(raw_onnx,self.config["calibration"]["onnx"])
        if not self.enable_boost or not self.selected(raw_onnx):return onnx
        self.boost_calls+=1;raw_boost=np.asarray(self.booster.inplace_predict(features.reshape(1,-1),iteration_range=(0,600))[0],np.float32)
        boost=self.affine(raw_boost,self.config["calibration"]["a"]);alpha=float(self.config["blends"]["a"]["alpha_boost"]);gamma=float(self.router.get("gamma",1.0))
        return (onnx+gamma*alpha*(boost-onnx)).astype(np.float32)


class Point:
    __slots__=("seq_ix","step_in_seq","need_prediction","state")


def benchmark(valid:Path,sequences:int=8) -> None:
    import psutil
    import pyarrow.parquet as pq

    pf=pq.ParquetFile(valid);ids=[]
    for rg in range(pf.metadata.num_row_groups):
        tab=pf.read_row_group(rg,columns=["seq_ix"],use_threads=False);ids.append((int(tab["seq_ix"][0].as_py()),rg))
    chosen=sorted(ids,key=lambda x:__import__("hashlib").blake2b(f"20261105:benchmark:{x[0]}".encode(),digest_size=16).digest())[:sequences]
    process=psutil.Process();previous_affinity=process.cpu_affinity();cpu=previous_affinity[0];process.cpu_affinity([cpu])
    variants=[("onnx",0.0,False),("routed_10",.1,True),("routed_25",.25,True),("routed_50",.5,True),("full_a",1.0,True)]
    records=[];point=Point()
    try:
        for name,budget,enabled in variants:
            model=PredictionModel(budget,enabled);per_seq=[];read_times=[]
            for sid,rg in chosen:
                t=time.perf_counter();tab=pf.read_row_group(rg,columns=["seq_ix","step_in_seq","need_prediction",*RAW_COLUMNS],use_threads=False)
                raw=np.column_stack([tab[c].to_numpy() for c in RAW_COLUMNS]).astype(np.float32);read_times.append(time.perf_counter()-t)
                steps=tab["step_in_seq"].to_numpy();need=tab["need_prediction"].to_numpy();t=time.perf_counter()
                for ix in range(len(raw)):
                    point.seq_ix=sid;point.step_in_seq=int(steps[ix]);point.need_prediction=bool(need[ix]);point.state=raw[ix];model.predict(point)
                per_seq.append(time.perf_counter()-t)
            records.append({"variant":name,"budget":budget,"sequences":sequences,"rows":sequences*20000,"required_rows":model.required_rows,
                "tree_calls":model.boost_calls,"tree_call_share":model.boost_calls/max(model.required_rows,1),"predict_seconds":sum(per_seq),"read_seconds":sum(read_times),
                "end_to_end_seconds":sum(per_seq)+sum(read_times),"per_sequence_p50_seconds":float(np.median(per_seq)),"per_sequence_p95_seconds":float(np.quantile(per_seq,.95)),
                "per_sequence_seconds":per_seq})
    finally:process.cpu_affinity(previous_affinity)
    base=next(r for r in records if r["variant"]=="onnx")
    for row in records:
        row["ratio_to_onnx"]=row["end_to_end_seconds"]/base["end_to_end_seconds"]
        # The first parquet pass pays the OS-cache cold start, while the public
        # competition contract times predict(), not this local file reader.
        # Keep end-to-end numbers, but base the cross-machine transfer on the
        # exact row-wise prediction loop so the ONNX denominator is comparable.
        row["predict_ratio_to_onnx"]=row["predict_seconds"]/base["predict_seconds"]
        row["local_1970_predict_minutes"]=row["predict_seconds"]/sequences*1970/60
        row["relative_projection_from_27min_onnx"]=27*row["predict_ratio_to_onnx"]
    payload={"status":"completed","threads":1,"logical_cpu":cpu,"sequences":[sid for sid,_ in chosen],"records":records,
             "versions":{"python":sys.version,"numpy":np.__version__,"onnxruntime":ort.__version__,"platform":platform.platform()},
             "projection_note":"27-minute values are ratio transfers from another machine, not direct wall-time measurements."}
    (OUT/"benchmark.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    fields=[k for k in records[0] if k!="per_sequence_seconds"]
    with (OUT/"tables/benchmark.csv").open("w",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows([{k:v for k,v in r.items() if k in fields} for r in records])
    print(json.dumps({"stage":"benchmark","records":records}))


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("benchmark",));p.add_argument("--valid",type=Path,required=True);p.add_argument("--sequences",type=int,default=8);a=p.parse_args();benchmark(a.valid,a.sequences)


if __name__=="__main__":main()
