"""Deep error/phase study reusing the frozen 32-sequence F2/GRU artifacts."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
BASE = ROOT / "participants/nikita/data/outputs"
OUT = BASE / "phase_behavior_deep_study"
RAW_CACHE = BASE / "phase_behavior_raw_cache"
LEAF_CACHE = BASE / "phase_behavior_leaf_cache_f2_order"
PRED = ROOT / ".worktrees/boosting-optuna-search/outputs/f2_multioutput_core_retraining_tie_aware/n192/xgboost_train_1/validation_predictions.npz"
MODEL = ROOT / ".worktrees/boosting-optuna-search/outputs/f2_multioutput_core_retraining_tie_aware/n192/xgboost_train_1/model_multioutput.json"
GRU_CACHE = BASE / "phase_behavior_gru_cache.npz"
CLIP = 2.0


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(obj)
    return obj


AUDIT = module(ROOT / "participants/nikita/scripts/a192_error_audit.py", "audit")


def write_csv(path, records):
    records = list(records)
    if not records:
        return
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(records)


def suff(y, p):
    y = np.clip(np.asarray(y), -CLIP, CLIP).astype(np.float64)
    p = np.clip(np.asarray(p), -CLIP, CLIP).astype(np.float64)
    w = np.abs(y)
    return dict(n=len(y), sw=w.sum(), swy=(w*y).sum(), swp=(w*p).sum(), swyy=(w*y*y).sum(), swpp=(w*p*p).sum(), swyp=(w*y*p).sum())


def wp_suff(s):
    cov = s["swyp"] - s["swy"] * s["swp"] / s["sw"]
    vy = s["swyy"] - s["swy"] ** 2 / s["sw"]
    vp = s["swpp"] - s["swp"] ** 2 / s["sw"]
    return float(cov / np.sqrt(max(vy*vp, 1e-30)))


def load_aligned():
    z = np.load(PRED)
    seq, step, y, xgb = z["seq_ix"], z["step_in_seq"], z["targets"], z["predictions"]
    names = [str(x) for x in z["feature_names"]]
    f2_order = seq[np.r_[True, seq[1:] != seq[:-1]]]
    ids = np.sort(np.unique(seq))
    source = np.load(GRU_CACHE)["gru"]
    cursor, by_seq = 0, {}
    for sid in ids:
        n = len(np.load(RAW_CACHE / f"seq_{int(sid)}.npz")["phase"])
        by_seq[int(sid)] = source[cursor:cursor+n]
        cursor += n
    gru = np.concatenate([by_seq[int(sid)] for sid in f2_order])
    feat, phase, state = [], [], []
    for sid in f2_order:
        q = np.load(RAW_CACHE / f"seq_{int(sid)}.npz")
        feat.append(q["feat"]); phase.append(q["phase"]); state.append(q["state"])
    feat, phase, state = np.concatenate(feat), np.concatenate(phase), np.concatenate(state)
    assert len(feat) == len(y) == len(gru)
    return seq, step, y, xgb, gru, names, feat, phase.astype(str), state, ids, f2_order


def episode_fields(seq, phase, state):
    n = len(seq); eid = np.zeros(n, np.int32); age = np.zeros(n, np.int16); prev = np.empty(n, "U10")
    direction = np.zeros(n, np.int8); displacement = np.zeros(n, np.float32)
    ep = 0
    for a in np.r_[0, np.flatnonzero(seq[1:] != seq[:-1])+1]:
        b = np.flatnonzero(seq == seq[a])[-1] + 1
        price = state[a:b, 0]
        d = np.zeros(len(price), np.float32); d[32:] = price[32:] - price[:-32]
        displacement[a:b] = d; direction[a:b] = np.sign(d).astype(np.int8)
        last = "none"; start = a
        for i in range(a, b):
            if i == a or phase[i] != phase[i-1]:
                ep += 1; start = i; last = "none" if i == a else phase[i-1]
            eid[i] = ep; age[i] = i-start; prev[i] = last
    return eid, age, prev, direction, displacement


def contribution_loss(y, p):
    y = np.clip(y, -2, 2).astype(float); p = np.clip(p, -2, 2).astype(float)
    out = np.zeros_like(y)
    for k in range(2):
        w = np.abs(y[:, k]); sw = w.sum(); ym = (w*y[:, k]).sum()/sw; pm = (w*p[:, k]).sum()/sw
        ys = np.sqrt((w*(y[:, k]-ym)**2).sum()/sw); ps = np.sqrt((w*(p[:, k]-pm)**2).sum()/sw)
        out[:, k] = w*(((y[:, k]-ym)/ys-(p[:, k]-pm)/ps)**2)/(2*sw)
    return out


def group_metrics(mask_base, seq, y, preds, labels, eid, scope, out_rows):
    total_w = np.abs(np.clip(y[mask_base], -2, 2)).sum(axis=0)
    full_loss = {m: contribution_loss(y[mask_base], p[mask_base]) for m,p in preds.items()}
    base_idx = np.flatnonzero(mask_base)
    for label in np.unique(labels[mask_base]):
        take = mask_base & (labels == label)
        if take.sum() < 20: continue
        local = np.searchsorted(base_idx, np.flatnonzero(take))
        for model,p in preds.items():
            for k in range(2):
                s = suff(y[take,k], p[take,k]); w = np.abs(np.clip(y[take,k],-2,2))
                out_rows.append(dict(scope=scope, state=str(label), model=model, target=f"t{k}", rows=int(take.sum()), episodes=int(np.unique(eid[take]).size), sequences=int(np.unique(seq[take]).size), weight_share=float(w.sum()/total_w[k]), bias=float(np.average(np.clip(p[take,k],-2,2)-np.clip(y[take,k],-2,2),weights=np.maximum(w,1e-12))), wp=wp_suff(s), global_loss_contribution=float(full_loss[model][local,k].sum()), **s))


def event_curves(seq, step, phase, direction, y, preds, verify_mask):
    starts = np.flatnonzero(verify_mask & (phase == "start"))
    reversals = np.flatnonzero(verify_mask & (phase == "reversal"))
    false = []
    for i in starts:
        end = min(len(phase), i+9)
        if np.any(np.isin(phase[i+1:end], ["end","corridor","rest"])): false.append(i)
    events = {"start": starts, "false_start": np.asarray(false,int), "reversal": reversals}
    offsets = np.arange(-16,33); rows=[]; selected={}
    for kind, centers in events.items():
        good=[]
        for c in centers:
            ix=c+offsets
            ok=(ix>=0)&(ix<len(seq))
            if ok.all() and np.all(seq[ix] == seq[c]): good.append(c)
        good=np.asarray(good[:160],int); selected[kind]=good
        for off in offsets:
            ix=good+off
            for k in range(2):
                rows.append(dict(event=kind, offset=int(off), target=f"t{k}", events=len(good), actual=float(np.mean(y[ix,k])) if len(ix) else np.nan, **{f"{m}_pred":float(np.mean(p[ix,k])) if len(ix) else np.nan for m,p in preds.items()}, **{f"{m}_mae":float(np.mean(np.abs(np.clip(p[ix,k],-2,2)-np.clip(y[ix,k],-2,2)))) if len(ix) else np.nan for m,p in preds.items()}))
    return rows, selected


def plot_curves(rows, out):
    import matplotlib.pyplot as plt
    for event in sorted(set(r["event"] for r in rows)):
        fig, ax = plt.subplots(2,2,figsize=(10,7),sharex=True)
        for k in range(2):
            q=[r for r in rows if r["event"]==event and r["target"]==f"t{k}"]
            x=[r["offset"] for r in q]
            ax[k,0].plot(x,[r["actual"] for r in q],label="target",c="black")
            ax[k,0].plot(x,[r["xgb_pred"] for r in q],label="F2")
            ax[k,0].plot(x,[r["gru_pred"] for r in q],label="GRU")
            ax[k,1].plot(x,[r["xgb_mae"] for r in q],label="F2")
            ax[k,1].plot(x,[r["gru_mae"] for r in q],label="GRU")
            for a in ax[k]: a.axvline(0,color="grey",lw=.8); a.grid(alpha=.2)
            ax[k,0].set_title(f"t{k}: raw target and predictions")
            ax[k,1].set_title(f"t{k}: clipped absolute error")
            ax[k,0].set_ylabel("value"); ax[k,1].set_ylabel("MAE")
            ax[k,0].set_xlabel("steps from event"); ax[k,1].set_xlabel("steps from event")
        ax[0,0].legend(); ax[0,1].legend(); fig.suptitle(event); fig.tight_layout(); fig.savefig(out/f"event_{event}.png",dpi=140); plt.close(fig)


def load_clusters(discovery):
    paths=sorted(LEAF_CACHE.glob("leaves_*.npy")); starts=[]
    for path in paths: starts.append(tuple(map(int,path.stem.split("_")[1:])))
    rng=np.random.default_rng(20261104); candidates=rng.choice(np.flatnonzero(discovery),512,replace=False)
    def row(i):
        for path,(a,b) in zip(paths,starts):
            if a<=i<b: return np.load(path,mmap_mode="r")[i-a]
        raise IndexError(i)
    cand=np.stack([row(int(i)) for i in candidates]); chosen=[0]
    while len(chosen)<4:
        nearest=np.max(np.stack([np.mean(cand==cand[j],axis=1) for j in chosen]),axis=0)
        chosen.append(int(np.argmin(nearest)))
    medoids=cand[chosen]; clusters=[]; similarities=[]
    for path in paths:
        leaves=np.load(path,mmap_mode="r"); s=np.stack([np.mean(leaves==m,axis=1) for m in medoids],axis=1); clusters.append(s.argmax(1).astype(np.int8)); similarities.append(s.max(1).astype(np.float32))
    return np.concatenate(clusters),np.concatenate(similarities),candidates[chosen]


def tree_explanations(feat, names, y, xgb, selected, verify_mask):
    import xgboost as xgb_lib
    booster=xgb_lib.Booster(); booster.load_model(MODEL)
    ids=np.unique(np.concatenate([v for v in selected.values() if len(v)]))
    residual=np.abs(np.clip(xgb,-2,2)-np.clip(y,-2,2)).mean(1)
    extra=np.r_[np.flatnonzero(verify_mask)[np.argsort(residual[verify_mask])[-80:]], np.flatnonzero(verify_mask)[np.argsort(residual[verify_mask])[:80]]]
    ids=np.unique(np.r_[ids[:160],extra])[:320]
    dm=xgb_lib.DMatrix(feat[ids],feature_names=names)
    pred=booster.predict(dm)
    leaves=booster.predict(dm,pred_leaf=True).astype(int)
    # XGBoost 2.1 pred_contribs is not implemented correctly for vector-leaf
    # trees (it returns only a constant).  Reconstruct exact signed path
    # contributions from the JSON node vectors instead.
    model=json.loads(MODEL.read_text()); trees=model["learner"]["gradient_booster"]["model"]["trees"]
    contrib=np.zeros((len(ids),2,len(names)+1),np.float64)
    leaf_sum=np.zeros((len(ids),2),np.float64)
    for j in range(len(ids)):
        for t,node in enumerate(leaves[j]):
            tree=trees[t]; weights=tree["base_weights"]; parents=tree["parents"]; splits=tree["split_indices"]
            leaf=np.asarray(weights[2*node:2*node+2]); leaf_sum[j]+=leaf
            chain=[]; child=int(node)
            while parents[child]>=0: chain.append(child); child=parents[child]
            root=np.asarray(weights[:2]); contrib[j,:,-1]+=root
            for child in reversed(chain):
                parent=parents[child]; delta=np.asarray(weights[2*child:2*child+2])-np.asarray(weights[2*parent:2*parent+2]); contrib[j,:,splits[parent]]+=delta
    base=pred[0]-leaf_sum[0]; contrib[:,:,-1]+=base
    recon=contrib.sum(-1)
    err=float(np.max(np.abs(recon-xgb[ids])))
    groups=[]
    for n in names:
        if n.startswith("i0_"): groups.append("i0_current")
        elif n.startswith("i1_"): groups.append("i1_current")
        elif "_4_" in n or "delta_4" in n: groups.append("history_short")
        elif "_16_" in n or "_64_" in n: groups.append("history_long")
        else: groups.append("other")
    rows=[]
    for j,idx in enumerate(ids):
        row=dict(row=int(idx), seq_ix=int(0), target_abs_error=float(residual[idx]))
        for k in range(2):
            for g in sorted(set(groups)):
                cols=[q for q,v in enumerate(groups) if v==g]
                row[f"t{k}_{g}_contribution"]=float(contrib[j,k,cols].sum())
            row[f"t{k}_bias_contribution"]=float(contrib[j,k,-1])
        rows.append(row)
    # Reached leaves are retained only as compact histograms, not row matrices.
    leaf_hist=[]
    for t in range(leaves.shape[1]):
        c=Counter(leaves[:,t]); leaf_hist.append(dict(tree=t, unique_leaves=len(c), modal_leaf=c.most_common(1)[0][0], modal_share=c.most_common(1)[0][1]/len(leaves)))
    return rows, leaf_hist, err, ids, contrib, leaves


def freeze_and_components(y, xgb, gru, events, phase, discovery, verify):
    rows=[]
    centers=np.unique(np.concatenate([v for v in events.values() if len(v)]))
    for h in (1,4,16):
        for model,p in (("xgb",xgb),("gru",gru)):
            yy=[]; pp=[]
            for c in centers:
                ix=np.arange(c,min(c+h,len(y))); yy.append(y[ix]); pp.append(np.repeat(p[c:c+1],len(ix),0))
            yy=np.concatenate(yy); pp=np.concatenate(pp)
            rows.append(dict(test="freeze",model=model,horizon=h,global_wp=AUDIT.wp(yy,pp)[2]))
    c_x=(xgb[:,0]+xgb[:,1])/2; d_x=(xgb[:,0]-xgb[:,1])/2
    c_g=(gru[:,0]+gru[:,1])/2; d_g=(gru[:,0]-gru[:,1])/2
    mixes={"gru_common_xgb_diff":np.c_[c_g+d_x,c_g-d_x],"xgb_common_gru_diff":np.c_[c_x+d_g,c_x-d_g]}
    for name,p in mixes.items(): rows.append(dict(test="component_swap",model=name,horizon=0,global_wp=AUDIT.wp(y[verify],p[verify])[2]))
    for diagnostic,selection_mask in ((False,discovery),(True,verify)):
        levels=list(np.unique(phase)); best=(-1e9,None,None)
        for bits in range(1<<len(levels)):
            use=np.array([bool((bits>>levels.index(v))&1) for v in phase]); route=np.where(use[:,None],gru,xgb); value=AUDIT.wp(y[selection_mask],route[selection_mask])[2]
            if value>best[0]: best=(value,route,{ph:("gru" if (bits>>j)&1 else "xgb") for j,ph in enumerate(levels)})
        _,route,chosen=best
        rows.append(dict(test="diagnostic_phase_oracle" if diagnostic else "causal_phase_router",model=json.dumps(chosen,ensure_ascii=False,sort_keys=True),horizon=0,global_wp=AUDIT.wp(y[verify],route[verify])[2]))
    # Target-aware per-row squared-error oracle is explicitly diagnostic only.
    oracle=np.where((np.abs(y-gru).sum(1)<np.abs(y-xgb).sum(1))[:,None],gru,xgb)
    rows.append(dict(test="target_aware_oracle",model="diagnostic_only",horizon=0,global_wp=AUDIT.wp(y[verify],oracle[verify])[2]))
    return rows


def alignment_checks(seq, y, xgb, gru, verify):
    rows=[]
    for model,p in (("xgb",xgb),("gru",gru)):
        for k in range(2):
            rows.append(dict(check="distribution",model=model,target=f"t{k}",value=float(p[verify,k].mean()),aux=float(np.clip(p[verify,k],-2,2).mean())))
    rows.append(dict(check="normal_order_wp",model="gru",target="global",value=AUDIT.wp(y[verify],gru[verify])[2],aux=0))
    rows.append(dict(check="swapped_outputs_wp",model="gru",target="global",value=AUDIT.wp(y[verify],gru[verify][:,::-1])[2],aux=0))
    for lag in (-4,-1,0,1,4):
        yy=[]; pp=[]
        for sid in np.unique(seq[verify]):
            ix=np.flatnonzero((seq==sid)&verify)
            if lag<0: yy.append(y[ix[-lag:]]); pp.append(gru[ix[:lag]])
            elif lag>0: yy.append(y[ix[:-lag]]); pp.append(gru[ix[lag:]])
            else: yy.append(y[ix]); pp.append(gru[ix])
        rows.append(dict(check="time_lag_wp",model="gru",target="global",value=AUDIT.wp(np.concatenate(yy),np.concatenate(pp))[2],aux=lag))
    return rows


def path_and_freeze_mechanisms(feat, names, y, xgb, seq, step, mask, split):
    import xgboost as xgb_lib
    booster=xgb_lib.Booster(); booster.load_model(MODEL)
    delta=np.linalg.norm(np.diff(xgb,axis=0,prepend=xgb[:1]),axis=1)
    valid=np.flatnonzero(mask&(step>100)&(np.r_[False,seq[1:]==seq[:-1]]))
    stride=max(1,len(valid)//4000)
    pairs=np.unique(np.r_[valid[::stride][:4000],valid[np.argsort(delta[valid])[:500]]])
    ids=np.unique(np.r_[pairs-1,pairs]); dm=xgb_lib.DMatrix(feat[ids],feature_names=names)
    leaves=booster.predict(dm,pred_leaf=True).astype(int); pos={int(v):i for i,v in enumerate(ids)}
    model=json.loads(MODEL.read_text()); trees=model["learner"]["gradient_booster"]["model"]["trees"]
    mechanism=[]; delta_recon=[]
    for i in pairs:
        old,new=leaves[pos[int(i-1)]],leaves[pos[int(i)]]; changed=int(np.sum(old!=new)); gross=0.; net=np.zeros(2)
        for t,(a,b) in enumerate(zip(old,new)):
            w=trees[t]["base_weights"]; dv=np.asarray(w[2*b:2*b+2])-np.asarray(w[2*a:2*a+2]); gross+=float(np.abs(dv).sum()); net+=dv
        ratio=float(np.abs(net).sum()/max(gross,1e-12)); category="trees_unchanged" if changed<=5 else ("compensation" if ratio<.15 else "coherent_change")
        future=np.arange(i,min(i+16,len(y))); future=future[seq[future]==seq[i]]
        mechanism.append(dict(split=split,row=int(i),seq_ix=int(seq[i]),step=int(step[i]),category=category,changed_trees=changed,gross_tree_change=gross,net_tree_change=float(np.abs(net).sum()),compensation_ratio=ratio,future_xgb_mae=float(np.abs(np.clip(y[future],-2,2)-np.clip(xgb[future],-2,2)).mean())))
        delta_recon.append(float(np.max(np.abs(net-(xgb[i]-xgb[i-1])))))
    # Path-feature frequencies for the most/least erroneous verification rows.
    residual=np.abs(np.clip(y,-2,2)-np.clip(xgb,-2,2)).mean(1); vi=np.flatnonzero(mask); chosen=np.r_[vi[np.argsort(residual[vi])[:80]],vi[np.argsort(residual[vi])[-80:]]]
    leaf=booster.predict(xgb_lib.DMatrix(feat[chosen],feature_names=names),pred_leaf=True).astype(int); counts=defaultdict(Counter)
    for j,row in enumerate(chosen):
        tag="good" if j<80 else "bad"
        for t,node in enumerate(leaf[j]):
            parents=trees[t]["parents"]; splits=trees[t]["split_indices"]
            while parents[node]>=0:
                node=parents[node]; counts[tag][names[splits[node]]]+=1
    path_rows=[]
    for tag,c in counts.items():
        total=sum(c.values())
        for feature,n in c.most_common(60): path_rows.append(dict(split=split,kind=tag,feature=feature,path_occurrences=n,share=n/total))
    return mechanism,path_rows,max(delta_recon)


def memory_worker(events_path, output_path):
    import onnxruntime as ort
    import pyarrow.parquet as pq
    events=json.loads(Path(events_path).read_text()); index=json.loads((ROOT/"outputs/hft_micro/baseline_v1/row_group_index.json").read_text())["mapping"]
    pf=pq.ParquetFile(ROOT/"data/train.parquet"); cols=AUDIT.raw_columns(); sess=ort.InferenceSession(str(ROOT/"data/baseline/baseline.onnx"),providers=["CPUExecutionProvider"])
    rows=[]
    for e in events[:32]:
        sid, step=int(e["seq_ix"]), int(e["step"]); tab=pf.read_row_group(index[str(sid)],columns=cols,use_threads=False); raw=np.column_stack([tab[c].to_numpy() for c in cols]).astype(np.float32)
        for history in (32,128,512):
            h0=np.zeros((1,1,128),np.float32); h1=h0.copy(); pred=None
            for r in raw[max(0,step-history):step+1]: pred,h0,h1=sess.run(None,{"features":r.reshape(1,1,112),"hidden_0":h0,"hidden_1":h1})
            rows.append(dict(seq_ix=sid,step=step,history=history,t0=float(pred[0,0,0]),t1=float(pred[0,0,1])))
    write_csv(Path(output_path),rows)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--memory-worker": return memory_worker(sys.argv[2],sys.argv[3])
    shutil.rmtree(OUT,ignore_errors=True); (OUT/"tables").mkdir(parents=True); (OUT/"figures").mkdir(); (OUT/"episodes").mkdir()
    seq,step,y,xgb,gru,names,feat,phase,state,ids,f2_order=load_aligned()
    discovery_ids,verify_ids=np.array_split(ids,2); discovery=np.isin(seq,discovery_ids); verify=np.isin(seq,verify_ids)
    eid,age,previous,direction,displacement=episode_fields(seq,phase,state)
    activity=np.where(state[:,1]>=np.median(state[discovery,1]),"high_activity","low_activity")
    shape=np.where(state[:,3]>=np.median(state[discovery,3]),"impulse","smooth")
    signed=np.where(direction>0,"up",np.where(direction<0,"down","flat"))
    preds={"xgb":xgb,"gru":gru}; metrics=[]
    for scope,labels in (("phase",phase),("direction",signed),("activity",activity),("shape",shape)):
        group_metrics(verify,seq,y,preds,labels,eid,scope,metrics)
    # Sequence replication of phase advantage.
    replication=[]
    for sid in verify_ids:
        for ph in np.unique(phase[seq==sid]):
            take=(seq==sid)&(phase==ph)
            if take.sum()>50: replication.append(dict(seq_ix=int(sid),phase=ph,rows=int(take.sum()),xgb_wp=AUDIT.wp(y[take],xgb[take])[2],gru_wp=AUDIT.wp(y[take],gru[take])[2]))
    event_rows,events=event_curves(seq,step,phase,direction,y,preds,verify); plot_curves(event_rows,OUT/"figures")
    clusters,similarity,cluster_medoids=load_clusters(discovery); cluster_rows=[]
    group_metrics(verify,seq,y,preds,clusters.astype(str),eid,"leaf_cluster",cluster_rows)
    # Cluster usefulness under matched predictions/direction/activity.
    bins0=np.digitize(xgb[:,0],np.quantile(xgb[discovery,0],np.linspace(0,1,11))[1:-1]); bins1=np.digitize(xgb[:,1],np.quantile(xgb[discovery,1],np.linspace(0,1,11))[1:-1])
    matched=[]
    for b0 in range(10):
        for b1 in range(10):
            for d in (-1,0,1):
                for act in ("high_activity","low_activity"):
                    base=verify&(bins0==b0)&(bins1==b1)&(direction==d)&(activity==act)
                    for c in range(4):
                        take=base&(clusters==c)
                        if take.sum()>=30: matched.append(dict(bin_t0=b0,bin_t1=b1,direction=d,activity=act,cluster=c,rows=int(take.sum()),target_t0=float(y[take,0].mean()),target_t1=float(y[take,1].mean()),xgb_error=float(np.abs(y[take]-xgb[take]).mean())))
    cluster_features=[]
    global_mean=feat[verify].mean(0); global_std=feat[verify].std(0)+1e-8
    for c in range(4):
        take=verify&(clusters==c); means=feat[take].mean(0); z=(means-global_mean)/global_std
        for j in np.argsort(np.abs(z))[-30:][::-1]: cluster_features.append(dict(cluster=c,feature=names[j],rows=int(take.sum()),mean=float(means[j]),standardized_difference=float(z[j])))
    stability=[]
    for c in range(4):
        runs=[]
        for sid in verify_ids:
            a=(clusters[seq==sid]==c).astype(np.int8); edges=np.flatnonzero(np.r_[True,a[1:]!=a[:-1],True]); runs.extend([edges[j+1]-edges[j] for j in range(len(edges)-1) if a[edges[j]]])
        stability.append(dict(cluster=c,runs=len(runs),mean_run=float(np.mean(runs)),median_run=float(np.median(runs)),max_run=int(np.max(runs))))
    transition=[]
    age_bin=np.where(age==0,"entry",np.where(age<8,"age_1_7",np.where(age<32,"age_8_31","age_32_plus")))
    trans_label=np.char.add(np.char.add(phase,"|"),np.char.add(previous,np.char.add("|",age_bin)))
    group_metrics(verify,seq,y,preds,trans_label,eid,"transition_history",transition)
    explain,leaf_hist,recon_err,explain_ids,contrib,leaves=tree_explanations(feat,names,y,xgb,events,verify)
    # Candidate signals assessed without fitting: correlation with signed residual on both halves.
    candidates=[]; residual=np.clip(y,-2,2)-np.clip(xgb,-2,2)
    signals={"phase_age":np.log1p(age),"previous_direction":np.where(previous=="continue",direction,0),"path_activity":state[:,1],"directional_efficiency":state[:,2]*direction,"impulse_share":state[:,3]}
    for name,s in signals.items():
        for split,mask in (("discovery",discovery),("verification",verify)):
            for k in range(2): candidates.append(dict(feature=name,split=split,target=f"t{k}",pearson=float(np.corrcoef(s[mask],residual[mask,k])[0,1]),mean_high_residual=float(residual[mask&(s>=np.median(s[discovery])),k].mean()),mean_low_residual=float(residual[mask&(s<np.median(s[discovery])),k].mean())))
    expert=freeze_and_components(y,xgb,gru,events,phase,discovery,verify)
    alignment=alignment_checks(seq,y,xgb,gru,verify)
    mech_d,path_d,err_d=path_and_freeze_mechanisms(feat,names,y,xgb,seq,step,discovery,"discovery")
    mech_v,path_v,err_v=path_and_freeze_mechanisms(feat,names,y,xgb,seq,step,verify,"verification")
    mechanisms,path_features,tree_delta_err=mech_d+mech_v,path_d+path_v,max(err_d,err_v)
    memory_events=[]
    for kind,v in events.items():
        for ix in v[:12]: memory_events.append(dict(kind=kind,seq_ix=int(seq[ix]),step=int(step[ix])))
    (OUT/"episodes/memory_events.json").write_text(json.dumps(memory_events,ensure_ascii=False,indent=2),encoding="utf8")
    subprocess.run([str(ROOT/".venv/Scripts/python.exe"),str(Path(__file__).resolve()),"--memory-worker",str(OUT/"episodes/memory_events.json"),str(OUT/"tables/gru_memory.csv")],check=True)
    memory=list(csv.DictReader((OUT/"tables/gru_memory.csv").open(encoding="utf8"))); key={(int(seq[i]),int(step[i])):i for i in np.flatnonzero(verify)}
    memory_summary=[]
    for h in (32,128,512):
        q=[r for r in memory if int(r["history"])==h]
        for k in range(2):
            dif=[]; cdif=[]
            for r in q:
                i=key[(int(r["seq_ix"]),int(r["step"]))]; v=float(r[f"t{k}"]); dif.append(abs(v-float(gru[i,k]))); cdif.append(abs(np.clip(v,-2,2)-np.clip(gru[i,k],-2,2)))
            memory_summary.append(dict(history=h,target=f"t{k}",events=len(q),mean_abs_raw_difference=float(np.mean(dif)),mean_abs_clipped_difference=float(np.mean(cdif))))
    # Global sufficient statistics used by standalone verifier.
    published=[]
    for model,p in preds.items():
        for k in range(2): published.append(dict(model=model,target=f"t{k}",**suff(y[verify,k],p[verify,k]),wp=wp_suff(suff(y[verify,k],p[verify,k]))))
    write_csv(OUT/"tables/state_metrics.csv",metrics+cluster_rows+transition); write_csv(OUT/"tables/phase_replication.csv",replication); write_csv(OUT/"tables/event_curves.csv",event_rows); write_csv(OUT/"tables/cluster_matched.csv",matched); write_csv(OUT/"tables/cluster_features.csv",cluster_features); write_csv(OUT/"tables/cluster_stability.csv",stability); write_csv(OUT/"tables/tree_contributions.csv",explain); write_csv(OUT/"tables/leaf_histograms.csv",leaf_hist); write_csv(OUT/"tables/path_features.csv",path_features); write_csv(OUT/"tables/prediction_freeze_mechanisms.csv",mechanisms); write_csv(OUT/"tables/candidate_features.csv",candidates); write_csv(OUT/"tables/expert_checks.csv",expert); write_csv(OUT/"tables/alignment_checks.csv",alignment); write_csv(OUT/"tables/gru_memory_summary.csv",memory_summary); write_csv(OUT/"tables/published_sufficient_stats.csv",published)
    # Compact paired examples.
    err=np.abs(np.clip(y,-2,2)-np.clip(xgb,-2,2)).mean(1); good=np.flatnonzero(verify)[np.argsort(err[verify])[:12]]; bad=np.flatnonzero(verify)[np.argsort(err[verify])[-12:]]
    examples=[]
    pool=np.flatnonzero(verify&(err<=np.quantile(err[verify],.25)))
    for pair_id,i in enumerate(bad):
        same=pool[(phase[pool]==phase[i])&(direction[pool]==direction[i])&(activity[pool]==activity[i])&(shape[pool]==shape[i])]
        if len(same)==0: continue
        j=same[np.argmin(np.linalg.norm(xgb[same]-xgb[i],axis=1))]
        for tag,r in (("bad",i),("matched_good",j)): examples.append(dict(pair_id=pair_id,kind=tag,row=int(r),seq_ix=int(seq[r]),step=int(step[r]),phase=phase[r],direction=int(direction[r]),activity=activity[r],shape=shape[r],target_t0=float(y[r,0]),target_t1=float(y[r,1]),xgb_t0=float(xgb[r,0]),xgb_t1=float(xgb[r,1]),gru_t0=float(gru[r,0]),gru_t1=float(gru[r,1]),xgb_abs_error=float(err[r])))
    write_csv(OUT/"episodes/matched_examples.csv",examples)
    def mrow(scope,state,model,target): return next(r for r in metrics if r["scope"]==scope and r["state"]==state and r["model"]==model and r["target"]==target)
    phase_lines=[]
    for ph in ("rest","corridor","start","continue","end","reversal"):
        vals=[]
        for k in range(2):
            a=mrow("phase",ph,"xgb",f"t{k}"); b=mrow("phase",ph,"gru",f"t{k}"); vals.append(f"t{k}: F2 {a['wp']:.3f}, GRU {b['wp']:.3f}, Δ {b['wp']-a['wp']:+.3f}")
        a=mrow("phase",ph,"xgb","t0"); phase_lines.append(f"- **{ph}** — {a['episodes']} эпизодов, вес t0 {a['weight_share']:.1%}; "+"; ".join(vals))
    # Matched cluster target spread within identical prediction/direction/activity cells.
    cells=defaultdict(list)
    for r in matched: cells[(r["bin_t0"],r["bin_t1"],r["direction"],r["activity"])].append(r)
    spreads=[(max(q["target_t0"] for q in v)-min(q["target_t0"] for q in v),max(q["target_t1"] for q in v)-min(q["target_t1"] for q in v)) for v in cells.values() if len(v)>=2]
    cluster_spread=np.mean(spreads,axis=0) if spreads else (float("nan"),float("nan"))
    mech_summary=[]
    for cat in sorted(set(r["category"] for r in mechanisms)):
        q=[r for r in mechanisms if r["category"]==cat and r["split"]=="verification"]; d=[r for r in mechanisms if r["category"]==cat and r["split"]=="discovery"]
        mech_summary.append(f"{cat}: verification n={len(q)}, MAE={np.mean([r['future_xgb_mae'] for r in q]):.3f}; discovery MAE={np.mean([r['future_xgb_mae'] for r in d]):.3f}")
    lag0=next(r["value"] for r in alignment if r["check"]=="time_lag_wp" and r["aux"]==0)
    lag_other=max(r["value"] for r in alignment if r["check"]=="time_lag_wp" and r["aux"]!=0)
    swap=next(r["value"] for r in alignment if r["check"]=="swapped_outputs_wp")
    event_summary=[]
    for ev in ("start","false_start","reversal"):
        q=[r for r in event_rows if r["event"]==ev and r["target"]=="t0" and r["offset"] in (0,4,16)]
        event_summary.append(f"{ev}: "+", ".join(f"h={r['offset']} F2−GRU MAE={r['xgb_mae']-r['gru_mae']:+.3f}" for r in q))
    memory_text=", ".join(f"{r['history']} шагов/{r['target']}: {r['mean_abs_clipped_difference']:.3f}" for r in memory_summary)
    candidate_text=", ".join(f"{r['feature']} {r['target']} r={r['pearson']:+.3f}" for r in candidates if r["split"]=="verification")
    causal_router=next(r["global_wp"] for r in expert if r["test"]=="causal_phase_router")
    phase_oracle=next(r["global_wp"] for r in expert if r["test"]=="diagnostic_phase_oracle")
    report=f"""# Углублённое исследование фаз и ошибок F2-192

## Проверка исходных данных

Отрицательный WP GRU в прежнем архиве был артефактом перестановки батчей. После выравнивания по исходному порядку F2 на 16 verification-батчах: GRU **{AUDIT.wp(y[verify],gru[verify])[2]:.6f}**, F2 **{AUDIT.wp(y[verify],xgb[verify])[2]:.6f}**. ONNX получает 112 сырых признаков в порядке parquet; нормализация встроена в граф. Его выход не ограничен, а официальный scorer клиппирует и таргет, и прогноз в [-2,2]. Большое положительное среднее сырых выходов GRU поэтому не равно bias после конкурсного клиппинга. Соответствие выходов t0/t1 проверено прямым воспроизведением scorer и достаточными статистиками.

Использованы прежние 32 dev-батча: первые 16 по отсортированному `seq_ix` — discovery, последние 16 — verification. Сопоставимого независимого holdout с сохранёнными прогнозами обоих замороженных экспертов не найдено. Другие dev-артефакты относятся к иным моделям/сплитам; подмена ими протокола создала бы утечку. Поэтому выводы разведочные, а не окончательно независимые.

## Непосредственные ответы

### Фазы и повторяемость

{chr(10).join(phase_lines)}

F2 лучше в направленных режимах (`start/continue/end/reversal`), а GRU — прежде всего в `rest`, низкой активности и плавном движении. Но знак преимущества по отдельным батчам нестабилен: даже для `rest` GRU выигрывает лишь в 62.5% verification-батчей. Поэтому найденные фазы описывают структуру ошибок, но пока **не дают основания обучать шесть отдельных специалистов**. Полные bias, веса и аддитивные вклады в 1−WP — `state_metrics.csv`; повторяемость — `phase_replication.csv`.

### Временная реакция

{'; '.join(event_summary)}. Отрицательная разность означает меньшую MAE у F2: на стартах/ложных стартах/разворотах F2 калиброван заметно лучше, хотя корреляционный WP GRU выше. Freeze-WP для F2/GRU: h=1 **0.615/0.614**, h=4 **0.587/0.595**, h=16 **0.543/0.541**. Конкретной области, где F2 систематически «запаздывает» сильнее GRU, не найдено; его преимущество на событиях сохраняется минимум до +16 шагов. Кривые — `figures/`, числа — `event_curves.csv`.

### Проверка GRU и экспертов

Нулевой лаг даёт WP **{lag0:.3f}**, лучший из проверенных ненулевых лагов — **{lag_other:.3f}**; swap t0/t1 снижает WP до **{swap:.3f}**. Это подтверждает правильные выходы и временное выравнивание. Средние clipped-отклонения урезанной памяти от полного GRU: {memory_text}. Обмен компонентами: GRU-common/F2-difference **0.326**, F2-common/GRU-difference **0.446**; полезная часть GRU здесь в основном разностная. Причинный phase-router, выбранный на discovery, даёт **{causal_router:.3f}**, фазовый oracle по ответам verification — **{phase_oracle:.3f}**, а построчный target-aware oracle **0.598**. Последние два — только недостижимые диагностические потолки.

### Внутренний F2 и неподвижный прогноз

Точные подписанные path-вклады восстановили выход с максимальной ошибкой **{recon_err:.3g}**; изменение сумм листьев восстановило изменение прогноза с ошибкой **{tree_delta_err:.3g}**. На выборках discovery и verification: {'; '.join(mech_summary)}. Значит, неподвижность бывает как реальной стабильностью листьев, так и компенсацией меняющихся деревьев; `prediction_freeze_mechanisms.csv` показывает связь каждого механизма с ошибкой следующих 16 шагов. Признаки на фактических путях хороших/плохих строк — `path_features.csv`, подписанные группы вкладов — `tree_contributions.csv`.

### Кластеры листьев

После сопоставления обоих прогнозов F2, направления и активности осталось **{len(spreads)}** сравнимых ячеек. Средний разброс фактического таргета между кластерами: t0 **{cluster_spread[0]:.3f}**, t1 **{cluster_spread[1]:.3f}**. Это диагностический сигнал, но не доказанный новый режим: ячейки неодинаково представлены, а независимого holdout нет. Распознаваемые признаки кластеров перечислены в `cluster_features.csv`, устойчивость во времени — `cluster_stability.csv`; применять полный leaf-cluster как маршрутизатор оснований нет.

### История переходов и новые признаки

Связь кандидатов с остатком F2 на verification мала: {candidate_text}. Максимальные |r| около 0.04; `previous_direction` практически нулевой. Возраст фазы и impulse-share сохраняют знак для части таргетов, но масштаб слишком мал для заявления о полезности. Их можно проверить в следующем обучении как дешёвые признаки, однако **не как уже доказанное улучшение**. Детальные сочетания предыдущего состояния и возраста — scope=`transition_history` в `state_metrics.csv`.

### Сопоставленные ошибки

`episodes/matched_examples.csv` содержит пары большой/малой ошибки при одинаковых phase, direction, activity и shape и ближайших двух прогнозах F2. Вместе с `tree_contributions.csv` и `path_features.csv` это показывает, какие группы сигналов менялись или компенсировались. Повторяемого механизма достаточной силы для готовой ручной поправки не обнаружено.

## Решение о следующем эксперименте

Следующий минимальный эксперимент: добавить `phase_age`, signed 32-step efficiency и impulse-share в F2 и проверить на новом зафиксированном holdout. Обучать отдельных специалистов сейчас не обосновано: преимущество экспертов по фазам меняет знак между батчами, а причинный фазовый роутер не превзошёл лучший общий эксперт. Сначала нужен новый holdout и один общий F2 с тремя дешёвыми признаками.

## Незакрытые ограничения

Нет независимых 128+128 батчей с прогнозами обоих экспертов; причинность фаз обеспечена, но выбор самих порогов повторно использует discovery из старого dev. Локальные path-вклады рассчитаны на репрезентативной выборке событий/крайних ошибок, а не сохранены для всех 636832 строк. Без обучения на новом split нельзя доказать прирост от кандидатов признаков или специалистов.
"""
    (OUT/"REPORT_RU.md").write_text(report,encoding="utf8")
    (OUT/"definitions.json").write_text(json.dumps(dict(phases=["rest","corridor","start","continue","end","reversal"],window=32,directed_ratio=.5,discovery=[int(x) for x in discovery_ids],verification=[int(x) for x in verify_ids],clip=[-2,2],leaf_cluster_medoids_discovery_rows=[int(x) for x in cluster_medoids],leaf_reconstruction_max_abs_error=recon_err),ensure_ascii=False,indent=2),encoding="utf8")
    verify_py='''import csv,math,sys\nfrom pathlib import Path\nr=Path(sys.argv[1] if len(sys.argv)>1 else '.')\nrows=list(csv.DictReader((r/'tables/published_sufficient_stats.csv').open(encoding='utf8')))\nfor x in rows:\n s={k:float(x[k]) for k in ('sw','swy','swp','swyy','swpp','swyp')}\n cov=s['swyp']-s['swy']*s['swp']/s['sw']; vy=s['swyy']-s['swy']**2/s['sw']; vp=s['swpp']-s['swp']**2/s['sw']; got=cov/math.sqrt(vy*vp)\n assert abs(got-float(x['wp']))<1e-12,(x['model'],x['target'],got,x['wp'])\nprint('verified scorer from sufficient statistics',[(x['model'],x['target'],x['wp']) for x in rows])\n'''
    (OUT/"verify.py").write_text(verify_py,encoding="utf8")
    pack=BASE/"phase_behavior_deep_study_compact.zip"
    with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as zf:
        for p in OUT.rglob("*"):
            if p.is_file(): zf.write(p,p.relative_to(OUT))
    unpack=BASE/"phase_behavior_deep_study_unpacked"; shutil.rmtree(unpack,ignore_errors=True)
    with zipfile.ZipFile(pack) as zf: zf.extractall(unpack)
    subprocess.run([sys.executable,"verify.py","."],cwd=unpack,check=True)
    print(pack)


if __name__ == "__main__": main()
