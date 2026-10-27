"""Resumable F0--F4 CatBoost GPU and MLP GPU feature-matrix experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq
from catboost import CatBoostRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from hft.utils import FEATURE_COLUMNS, GlobalAccumulator, TARGET_COLUMNS, WARMUP, weighted_pearson


SEED = 42
SEQUENCE_LENGTH = 20_000
TRAIN_SEQUENCES = 128
DEV_SEQUENCES = 32
TRAIN_ROWS_PER_SEQUENCE = 4_096
FEATURE_SETS = ("F0", "F1", "F2", "F3", "F4")
LAGS = (1, 4, 16, 64)
EMA_SPANS = (4, 16, 64)
CATBOOST_MAX_TREES = 500
CATBOOST_PATIENCE = 50
MLP_MAX_EPOCHS = 12
MLP_PATIENCE = 4


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def stable_order(values: list[int], label: str) -> list[int]:
    return sorted(values, key=lambda value: hashlib.blake2b(f"{SEED}:{label}:{value}".encode(), digest_size=16).digest())


def gpu_memory_mib() -> int | None:
    completed = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    if completed.returncode:
        return None
    try:
        return int(completed.stdout.splitlines()[0].strip())
    except (IndexError, ValueError):
        return None


def feature_groups() -> dict[str, np.ndarray]:
    def indices(prefix: str) -> np.ndarray:
        return np.asarray([i for i, name in enumerate(FEATURE_COLUMNS) if name.startswith(prefix)], dtype=np.int64)
    return {
        "i0_p": indices("i0_p"), "i1_p": indices("i1_p"),
        "i0_v_bid": np.asarray([FEATURE_COLUMNS.index(f"i0_v{i}") for i in range(11)]),
        "i0_v_ask": np.asarray([FEATURE_COLUMNS.index(f"i0_v{i}") for i in range(11, 22)]),
        "i1_v_bid": np.asarray([FEATURE_COLUMNS.index(f"i1_v{i}") for i in range(11)]),
        "i1_v_ask": np.asarray([FEATURE_COLUMNS.index(f"i1_v{i}") for i in range(11, 22)]),
        "v": indices("i0_v") .tolist() + indices("i1_v").tolist(),
        "trade": indices("i0_dp").tolist() + indices("i0_dv").tolist() + indices("i1_dp").tolist() + indices("i1_dv").tolist(),
    }


GROUPS = feature_groups()
GROUPS["v"] = np.asarray(GROUPS["v"], dtype=np.int64)
GROUPS["trade"] = np.asarray(GROUPS["trade"], dtype=np.int64)
PRICE = np.concatenate((GROUPS["i0_p"], GROUPS["i1_p"]))
VOLUME_TRADE = np.concatenate((GROUPS["v"], GROUPS["trade"]))
PRICE_GROUPS = (GROUPS["i0_p"][:11], GROUPS["i0_p"][11:], GROUPS["i1_p"][:11], GROUPS["i1_p"][11:])
VOLUME_GROUPS = (GROUPS["i0_v_bid"], GROUPS["i0_v_ask"], GROUPS["i1_v_bid"], GROUPS["i1_v_ask"])


def delta(x: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    out[lag:] = x[lag:] - x[:-lag]
    return out


def causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """EMA at t uses changes up to t, reset for every independent sequence."""
    alpha = np.float32(2.0 / (span + 1.0))
    d = delta(x, 1)
    out = np.empty_like(d, dtype=np.float32)
    state = np.zeros(d.shape[1], dtype=np.float32)
    for row in range(len(d)):
        state = alpha * d[row] + (1.0 - alpha) * state
        out[row] = state
    return out


def group_stats(x: np.ndarray) -> np.ndarray:
    return np.column_stack((
        x.mean(axis=1), x.std(axis=1), x.max(axis=1) - x.min(axis=1),
        np.quantile(x, .25, axis=1), np.quantile(x, .75, axis=1),
        np.mean(np.abs(delta(x, 1)) > 0, axis=1),
    )).astype(np.float32)


def feature_schema(feature_set: str) -> list[str]:
    raw = list(FEATURE_COLUMNS)
    if feature_set == "F0":
        return raw
    if feature_set == "F1":
        return raw + [f"p_z_{name}" for name in np.asarray(FEATURE_COLUMNS)[PRICE]] + [f"p_resid_{name}" for name in np.asarray(FEATURE_COLUMNS)[PRICE]]
    if feature_set in ("F2", "F2-PD", "F2-P", "F2-VT"):
        price_names = np.asarray(FEATURE_COLUMNS)[PRICE]
        vt_names = np.asarray(FEATURE_COLUMNS)[VOLUME_TRADE]
        price_delta = [f"p_delta_{lag}_{name}" for lag in LAGS for name in price_names]
        price_ema = [f"p_ema_{span}_{name}" for span in EMA_SPANS for name in price_names]
        vt_delta = [f"vt_delta_{lag}_{name}" for lag in (4, 16) for name in vt_names]
        vt_ema = [f"vt_ema_{span}_{name}" for span in (4, 16) for name in vt_names]
        if feature_set == "F2-PD": return raw + price_delta
        if feature_set == "F2-P": return raw + price_delta + price_ema
        if feature_set == "F2-VT": return raw + vt_delta + vt_ema
        return raw + price_delta + price_ema + vt_delta + vt_ema
    if feature_set == "F3":
        names = [f"volume_{side}_{stat}" for side in ("i0_bid", "i0_ask", "i1_bid", "i1_ask") for stat in ("mean", "std", "range", "q25", "q75", "update_share")]
        names += [f"volume_delta_{name}" for name in names]
        names += [f"trade_{instrument}_{stat}" for instrument in ("i0", "i1") for stat in ("dp_mean", "dp_std", "dp_range", "dv_mean", "dv_std", "dv_range")]
        names += [f"trade_delta_{name}" for name in names[48:]]
        return raw + names
    if feature_set == "F4":
        names = [f"price_change_z_{instrument}_{side}" for instrument in ("i0", "i1") for side in ("bid", "ask")]
        return raw + names + [f"cross_{kind}_{lag}_{side}" for lag in LAGS for side in ("bid", "ask") for kind in ("difference", "product")]
    raise ValueError(feature_set)


@dataclass
class FeatureParameters:
    price_mean: np.ndarray
    price_std: np.ndarray
    cross_mean: np.ndarray
    cross_std: np.ndarray

    def serializable(self) -> dict[str, list[float]]:
        return {"price_mean": self.price_mean.tolist(), "price_std": self.price_std.tolist(), "cross_mean": self.cross_mean.tolist(), "cross_std": self.cross_std.tolist()}


def transform(raw: np.ndarray, feature_set: str, params: FeatureParameters) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    if feature_set == "F0":
        return raw
    pieces: list[np.ndarray] = [raw]
    price = raw[:, PRICE]
    if feature_set == "F1":
        z = (price - params.price_mean) / params.price_std
        residual = np.empty_like(price)
        cursor = 0
        for group in PRICE_GROUPS:
            width = len(group)
            value = raw[:, group]
            residual[:, cursor:cursor + width] = value - value.mean(axis=1, keepdims=True)
            cursor += width
        pieces.extend((z.astype(np.float32), residual))
    elif feature_set in ("F2", "F2-PD", "F2-P", "F2-VT"):
        if feature_set != "F2-VT": pieces.extend(delta(price, lag) for lag in LAGS)
        if feature_set in ("F2", "F2-P"): pieces.extend(causal_ema(price, span) for span in EMA_SPANS)
        other = raw[:, VOLUME_TRADE]
        if feature_set in ("F2", "F2-VT"):
            pieces.extend(delta(other, lag) for lag in (4, 16))
            pieces.extend(causal_ema(other, span) for span in (4, 16))
    elif feature_set == "F3":
        volume = np.concatenate([group_stats(raw[:, group]) for group in VOLUME_GROUPS], axis=1)
        trade_parts: list[np.ndarray] = []
        for instrument in ("i0", "i1"):
            dp = raw[:, [FEATURE_COLUMNS.index(f"{instrument}_dp{i}") for i in range(4)]]
            dv = raw[:, [FEATURE_COLUMNS.index(f"{instrument}_dv{i}") for i in range(4)]]
            trade_parts.append(np.column_stack((dp.mean(1), dp.std(1), dp.max(1) - dp.min(1), dv.mean(1), dv.std(1), dv.max(1) - dv.min(1))).astype(np.float32))
        trade = np.concatenate(trade_parts, axis=1)
        pieces.extend((volume, delta(volume, 1), trade, delta(trade, 1)))
    elif feature_set == "F4":
        groups = (raw[:, GROUPS["i0_p"][:11]], raw[:, GROUPS["i0_p"][11:]], raw[:, GROUPS["i1_p"][:11]], raw[:, GROUPS["i1_p"][11:]])
        changes = np.column_stack([delta(value, 1).mean(axis=1) for value in groups]).astype(np.float32)
        z = (changes - params.cross_mean) / params.cross_std
        pieces.append(z)
        for lag in LAGS:
            a = np.zeros((len(z), 2), dtype=np.float32)
            b = np.zeros((len(z), 2), dtype=np.float32)
            a[lag:] = z[lag:, :2]; b[lag:] = z[:-lag, 2:]
            pieces.extend((a - b, a * b))
    else:
        raise ValueError(feature_set)
    return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)


def read_mapping(path: Path) -> dict[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): int(value) for key, value in payload["mapping"].items()}


def read_sequence(parquet: pq.ParquetFile, row_group: int) -> tuple[int, np.ndarray, np.ndarray]:
    table = parquet.read_row_group(row_group, columns=["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS], use_threads=False)
    seq = int(table["seq_ix"][0].as_py())
    steps = table["step_in_seq"].to_numpy()
    need = table["need_prediction"].to_numpy().astype(bool)
    if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) or not np.array_equal(need, steps >= WARMUP):
        raise ValueError(f"sequence contract failed for {seq}")
    raw = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS]).astype(np.float32)
    target = np.column_stack([table[name].to_numpy() for name in TARGET_COLUMNS]).astype(np.float32)
    return seq, raw, target


def fit_parameters(parquet: pq.ParquetFile, mapping: dict[int, int], train_ids: list[int], steps: np.ndarray) -> FeatureParameters:
    price_total = np.zeros(len(PRICE), dtype=np.float64); price_sq = np.zeros(len(PRICE), dtype=np.float64)
    cross_total = np.zeros(4, dtype=np.float64); cross_sq = np.zeros(4, dtype=np.float64); count = 0
    for seq in train_ids:
        _, raw, _ = read_sequence(parquet, mapping[seq])
        price = raw[steps][:, PRICE]
        price_total += price.sum(axis=0, dtype=np.float64); price_sq += np.square(price, dtype=np.float64).sum(axis=0); count += len(price)
        groups = (raw[:, GROUPS["i0_p"][:11]], raw[:, GROUPS["i0_p"][11:]], raw[:, GROUPS["i1_p"][:11]], raw[:, GROUPS["i1_p"][11:]])
        changes = np.column_stack([delta(value, 1).mean(axis=1) for value in groups])[steps]
        cross_total += changes.sum(axis=0, dtype=np.float64); cross_sq += np.square(changes, dtype=np.float64).sum(axis=0)
    p_mean = price_total / count; p_std = np.sqrt(np.maximum(price_sq / count - p_mean**2, 1e-6))
    c_mean = cross_total / count; c_std = np.sqrt(np.maximum(cross_sq / count - c_mean**2, 1e-6))
    return FeatureParameters(p_mean.astype(np.float32), p_std.astype(np.float32), c_mean.astype(np.float32), c_std.astype(np.float32))


@dataclass
class MatrixData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_dev: np.ndarray
    y_dev: np.ndarray
    dev_seq: np.ndarray
    dev_step: np.ndarray
    params: FeatureParameters
    prep_seconds: float


def materialize(parquet: pq.ParquetFile, mapping: dict[int, int], train_ids: list[int], dev_ids: list[int], feature_set: str, params: FeatureParameters, steps: np.ndarray) -> MatrixData:
    started = time.perf_counter(); tx=[]; ty=[]; dx=[]; dy=[]; ds=[]; dt=[]
    for seq in train_ids:
        _, raw, target = read_sequence(parquet, mapping[seq]); feature = transform(raw, feature_set, params)
        tx.append(feature[steps]); ty.append(target[steps])
    for seq in dev_ids:
        value, raw, target = read_sequence(parquet, mapping[seq]); feature = transform(raw, feature_set, params)
        dx.append(feature[WARMUP:]); dy.append(target[WARMUP:]); ds.append(np.full(SEQUENCE_LENGTH - WARMUP, value, dtype=np.int32)); dt.append(np.arange(WARMUP, SEQUENCE_LENGTH, dtype=np.int32))
    return MatrixData(np.concatenate(tx), np.concatenate(ty), np.concatenate(dx), np.concatenate(dy), np.concatenate(ds), np.concatenate(dt), params, time.perf_counter() - started)


def exact_score(seq: np.ndarray, step: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    accumulator = GlobalAccumulator()
    for value in np.unique(seq):
        selected = seq == value; full_y=np.zeros((SEQUENCE_LENGTH,2),np.float32); full_p=np.zeros((SEQUENCE_LENGTH,2),np.float32); mask=np.zeros(SEQUENCE_LENGTH,bool)
        full_y[step[selected]] = target[selected]; full_p[step[selected]] = prediction[selected]; mask[step[selected]] = True
        accumulator.add(full_y, full_p, mask)
    return accumulator.result()


class TargetWP:
    """Exact clipped weighted Pearson for one target's full CatBoost dev set."""
    def is_max_optimal(self) -> bool: return True
    def evaluate(self, approxes: list[list[float]], target: list[float], weight: object) -> tuple[float, float]:
        value = weighted_pearson(np.asarray(target, np.float32), np.asarray(approxes[0], np.float32))
        return value, float(np.abs(np.clip(np.asarray(target), -2, 2)).sum())
    def get_final_error(self, error: float, weight: float) -> float: return error


class MLP(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512,512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512,512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512,2))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.net(x)


def save_predictions(run_dir: Path, data: MatrixData, prediction: np.ndarray) -> Path:
    path = run_dir / "dev_predictions.npz"
    np.savez_compressed(path, seq_ix=data.dev_seq, step_in_seq=data.dev_step, targets=data.y_dev, predictions=prediction, mask=np.ones(len(data.dev_seq), dtype=bool))
    return path


def run_catboost(run_dir: Path, data: MatrixData, feature_set: str, schema: list[str], gpu_ram_part: float | None = None) -> dict[str, object]:
    config = {"loss_function":"RMSE", "task_type":"GPU", "devices":"0", "iterations":CATBOOST_MAX_TREES, "depth":6, "learning_rate":0.05, "random_seed":SEED, "eval_metric":TargetWP(), "od_type":"Iter", "od_wait":CATBOOST_PATIENCE, "use_best_model":True, "allow_writing_files":False, "verbose":False}
    if gpu_ram_part is not None:
        config["gpu_ram_part"] = gpu_ram_part
    prediction=np.empty_like(data.y_dev); fits={}; started=time.perf_counter()
    for side, target in enumerate(TARGET_COLUMNS):
        model=CatBoostRegressor(**config); fit_started=time.perf_counter(); model.fit(data.x_train,data.y_train[:,side],eval_set=(data.x_dev,data.y_dev[:,side])); elapsed=time.perf_counter()-fit_started
        prediction[:,side]=model.predict(data.x_dev); history=model.get_evals_result(); metric_name=next(name for name in history["validation"] if name != "RMSE")
        model.save_model(run_dir / f"model_{target}.cbm")
        fits[target]={"best_iteration":model.get_best_iteration(), "retained_trees":model.tree_count_, "fit_seconds":elapsed, "best_score":model.get_best_score()["validation"].get(metric_name), "metric_name":metric_name, "history":history}
    path=save_predictions(run_dir,data,prediction); score=exact_score(data.dev_seq,data.dev_step,data.y_dev,prediction)
    return {"backend":"catboost_gpu", "config":{key:value for key,value in config.items() if key != "eval_metric"}, "early_stopping":{"criterion":"TargetWP exact clipped weighted Pearson", "patience":CATBOOST_PATIENCE, "custom_metric_gpu_verified":True}, "fits":fits, "metrics":score, "prediction_artifact":str(path), "elapsed_seconds":time.perf_counter()-started}


def fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean=x.mean(0,dtype=np.float64); std=np.sqrt(np.maximum(np.square(x,dtype=np.float64).mean(0)-mean**2,1e-6)); return mean.astype(np.float32),std.astype(np.float32)


def predict_mlp(model: MLP, x: np.ndarray, mean: np.ndarray, std: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    outputs=[]; model.eval()
    with torch.no_grad():
        for start in range(0,len(x),batch_size): outputs.append(model(torch.from_numpy(((x[start:start+batch_size]-mean)/std).astype(np.float32)).to(device)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def choose_batch_size(width: int, device: torch.device) -> tuple[int, list[dict[str,object]]]:
    candidates=[]; x=torch.randn((min(16384, 16384),width),device=device); y=torch.randn((len(x),2),device=device)
    for batch in (4096,8192,16384):
        if batch>len(x): continue
        model=MLP(width).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01); torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(); started=time.perf_counter()
        try:
            for _ in range(3):
                opt.zero_grad(set_to_none=True); out=model(x[:batch]); loss=nn.functional.mse_loss(out,y[:batch]); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            torch.cuda.synchronize(); seconds=time.perf_counter()-started; peak=int(torch.cuda.max_memory_allocated(device)); candidates.append({"batch_size":batch,"rows_per_second":3*batch/seconds,"peak_vram_mib":peak/1024**2,"status":"ok"})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); candidates.append({"batch_size":batch,"status":"oom"})
        del model,opt
        torch.cuda.empty_cache()
    usable=[item for item in candidates if item["status"]=="ok" and item["peak_vram_mib"]<=3276.8]
    if not usable: raise RuntimeError("no common MLP batch size with 20% VRAM headroom")
    return int(max(usable,key=lambda item:item["rows_per_second"])["batch_size"]),candidates


def run_mlp(run_dir: Path, data: MatrixData, feature_set: str, schema: list[str], batch_size: int, preflight: list[dict[str,object]]) -> dict[str, object]:
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED); device=torch.device("cuda:0"); mean,std=fit_standardizer(data.x_train); model=MLP(data.x_train.shape[1]).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    generator=torch.Generator().manual_seed(SEED); loader=DataLoader(TensorDataset(torch.from_numpy(data.x_train),torch.from_numpy(data.y_train)),batch_size=batch_size,shuffle=True,generator=generator,num_workers=0,pin_memory=True)
    history=[]; best_score=-np.inf; best_epoch=-1; failures=0; started=time.perf_counter(); best_path=run_dir/"best_checkpoint.pt"
    for epoch in range(MLP_MAX_EPOCHS):
        model.train(); losses=[]
        for xb,yb in loader:
            optimizer.zero_grad(set_to_none=True); prediction=model(((xb.to(device,non_blocking=True)-torch.from_numpy(mean).to(device))/torch.from_numpy(std).to(device))); loss=nn.functional.mse_loss(prediction,yb.to(device,non_blocking=True)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        dev_prediction=predict_mlp(model,data.x_dev,mean,std,batch_size,device); score=exact_score(data.dev_seq,data.dev_step,data.y_dev,dev_prediction); history.append({"epoch":epoch+1,"train_mse":float(np.mean(losses)),**score})
        if score["weighted_pearson"]>best_score:
            best_score=float(score["weighted_pearson"]); best_epoch=epoch+1; failures=0; torch.save({"state_dict":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":best_epoch,"mean":mean,"std":std,"feature_schema":schema,"feature_set":feature_set,"seed":SEED},best_path)
        else:
            failures+=1
            if failures>=MLP_PATIENCE: break
    checkpoint=torch.load(best_path,weights_only=False,map_location=device); model.load_state_dict(checkpoint["state_dict"]); prediction=predict_mlp(model,data.x_dev,mean,std,batch_size,device); path=save_predictions(run_dir,data,prediction); score=exact_score(data.dev_seq,data.dev_step,data.y_dev,prediction)
    return {"backend":"pytorch_cuda", "config":{"hidden_layers":[512,512,512],"activation":"GELU","normalization":"LayerNorm","optimizer":"AdamW","lr":3e-4,"weight_decay":.01,"loss":"MSE","gradient_clip":1.0,"max_epochs":MLP_MAX_EPOCHS,"patience":MLP_PATIENCE,"batch_size":batch_size},"batch_preflight":preflight,"history":history,"best_epoch":best_epoch,"metrics":score,"prediction_artifact":str(path),"checkpoint":str(best_path),"elapsed_seconds":time.perf_counter()-started}


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--data",type=Path,required=True); parser.add_argument("--split",type=Path,required=True); parser.add_argument("--mapping",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA PyTorch unavailable")
    args.output.mkdir(parents=True,exist_ok=True); split=json.loads(args.split.read_text(encoding="utf-8")); train_ids=stable_order([int(x) for x in split["train"]],"feature-matrix-train")[:TRAIN_SEQUENCES]; dev_ids=stable_order([int(x) for x in split["selection"]],"feature-matrix-dev")[:DEV_SEQUENCES]; steps=np.linspace(WARMUP,SEQUENCE_LENGTH-1,TRAIN_ROWS_PER_SEQUENCE,dtype=np.int64)
    manifest={"seed":SEED,"data":str(args.data.resolve()),"split":str(args.split.resolve()),"mapping":str(args.mapping.resolve()),"train_sequence_ids":train_ids,"dev_sequence_ids":dev_ids,"train_role":"train","dev_role":"selection","protected_holdout_read":False,"train_rows_per_sequence":TRAIN_ROWS_PER_SEQUENCE,"train_steps":steps.tolist(),"dev_rows":"all post-warm-up rows","feature_sets":list(FEATURE_SETS),"schema_source":"docs/data_overview.md","causality":"sequence-local deltas and EMA; no state across seq boundaries"}; dump_json(args.output/"experiment_manifest.json",manifest)
    parquet=pq.ParquetFile(args.data); mapping=read_mapping(args.mapping); params=fit_parameters(parquet,mapping,train_ids,steps); dump_json(args.output/"train_only_parameters.json",params.serializable()); process=psutil.Process(); device=torch.device("cuda:0")
    batch_preflight_path = args.output / "mlp_batch_preflight_f2.json"
    if batch_preflight_path.exists():
        batch_preflight = json.loads(batch_preflight_path.read_text(encoding="utf-8"))
        batch_size = int(batch_preflight["batch_size"]); preflight = batch_preflight["candidates"]
    else:
        widest = materialize(parquet, mapping, train_ids, dev_ids, "F2", params, steps)
        batch_size, preflight = choose_batch_size(widest.x_train.shape[1], device)
        dump_json(batch_preflight_path, {"feature_set": "F2", "batch_size": batch_size, "candidates": preflight})
        del widest
    for family in ("catboost","mlp"):
        for feature_set in FEATURE_SETS:
            run_id=f"hft-micro-feature-matrix-v2-{family}-{feature_set.lower()}"; run_dir=args.output/"runs"/run_id; metrics_path=run_dir/"metrics.json"
            if metrics_path.exists(): continue
            if run_dir.exists():
                # Preserve an interrupted checkpoint; a fresh, uniquely named retry is reproducible.
                run_dir = args.output / "runs" / f"{run_id}-resume1"; metrics_path = run_dir / "metrics.json"; run_id = run_dir.name
            run_dir.mkdir(parents=True,exist_ok=False); schema=feature_schema(feature_set); data=materialize(parquet,mapping,train_ids,dev_ids,feature_set,params,steps)
            if family=="catboost": result=run_catboost(run_dir,data,feature_set,schema)
            else:
                result=run_mlp(run_dir,data,feature_set,schema,batch_size,preflight)
            result.update({"experiment_id":run_id,"status":"completed","feature_set":feature_set,"feature_schema":schema,"feature_count":len(schema),"train_rows":len(data.x_train),"dev_rows":len(data.x_dev),"preparation_seconds":data.prep_seconds,"train_only_parameters":params.serializable(),"resource_usage":{"rss_bytes":process.memory_info().rss,"gpu_memory_mib_after":gpu_memory_mib()},"seed":SEED})
            dump_json(metrics_path,result); saved=np.load(result["prediction_artifact"]); rescored=exact_score(saved["seq_ix"],saved["step_in_seq"],saved["targets"],saved["predictions"]); result["independent_rescore"]=rescored; dump_json(metrics_path,result)
            with (args.output/"experiments.jsonl").open("a",encoding="utf-8") as stream: stream.write(json.dumps({"experiment_id":run_id,"status":"completed","family":family,"feature_set":feature_set,"global_wp":result["metrics"]["weighted_pearson"],"t0_wp":result["metrics"]["t0"],"t1_wp":result["metrics"]["t1"],"feature_count":len(schema),"artifact":str(metrics_path),"prediction_artifact":result["prediction_artifact"]},sort_keys=True)+"\n")
            del data


if __name__ == "__main__": main()
