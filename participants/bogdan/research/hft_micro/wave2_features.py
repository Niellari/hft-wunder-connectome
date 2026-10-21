"""Approved Wave 2 causal statistical-geometry and event-dynamics features."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from participants.bogdan.research.hft_micro.run_feature_matrix import FEATURE_COLUMNS, PRICE_GROUPS, VOLUME_GROUPS

TRADE = tuple(np.asarray([FEATURE_COLUMNS.index(f"{i}_{k}{j}") for j in range(4)])
              for i in ("i0", "i1") for k in ("dp", "dv"))
GROUPS = tuple(PRICE_GROUPS) + tuple(VOLUME_GROUPS) + TRADE
NAMES = ("i0_bid_p","i0_ask_p","i1_bid_p","i1_ask_p",
         "i0_bid_v","i0_ask_v","i1_bid_v","i1_ask_v",
         "i0_dp","i0_dv","i1_dp","i1_dv")
WAVE2 = ("S03", "S03_CONTROL", "S05", "S05_CONTROL", "E03", "E04",
         "E04_CONTROL", "E06")
PRICE_VOLUME_PAIRS = ((0,4),(1,5),(2,6),(3,7))

def _delta(x):
    return np.vstack((np.zeros((1, x.shape[1]), np.float32), np.diff(x, axis=0)))

def _safe_scale(x):
    q = np.quantile(x, [.25, .75], axis=0)
    return np.where(q[1] - q[0] > 1e-6, q[1] - q[0], 1.).astype(np.float32)

def _ema_previous(value, span):
    alpha = np.float32(2 / (span + 1)); out = np.zeros_like(value, np.float32)
    state = np.zeros(value.shape[1:], np.float32)
    for t in range(len(value)):
        out[t] = state
        state = (1-alpha)*state + alpha*value[t]
    return out

def _corr(a, b):
    aa = a.astype(np.float64) - a.mean(0); bb = b.astype(np.float64) - b.mean(0)
    denom = np.sqrt((aa*aa).sum(0)[:,None] * (bb*bb).sum(0)[None,:])
    return np.divide(aa.T @ bb, denom, out=np.zeros((a.shape[1], b.shape[1])), where=denom>1e-12)

def _canonical_eigenvectors(laplacian):
    value, vector = np.linalg.eigh(laplacian)
    order = np.argsort(value, kind="stable")
    value, vector = value[order], vector[:,order]
    # Sign is deterministic unless an eigenspace is degenerate; such a graph is
    # reported and its projection features are disabled rather than arbitrary.
    if np.any(np.diff(value[1:4]) < 1e-7):
        return value.astype(np.float32), np.zeros((laplacian.shape[0], 3), np.float32), True
    vector = vector[:,1:4]
    for col in range(vector.shape[1]):
        pivot = np.flatnonzero(np.abs(vector[:,col]) > 1e-8)[0]
        if vector[pivot,col] < 0: vector[:,col] *= -1
    return value.astype(np.float32), vector.astype(np.float32), False

@dataclass
class Wave2Params:
    median: np.ndarray
    delta_scale: np.ndarray
    delta_q75: np.ndarray
    e03_q99: np.ndarray
    activity_mean: np.ndarray
    activity_scale: np.ndarray
    e04_q90a: np.ndarray
    e04_q30p: np.ndarray
    e06_q95: np.ndarray
    s03_pairs: list[list[list[int]]]
    s03_stability: list[list[float]]
    s03_corr: list[list[float]]
    s03_control_maps: list[list[int]]
    s05_graphs: list[np.ndarray]
    s05_eigenvectors: list[np.ndarray]
    s05_degenerate: list[bool]
    s05_permutations: list[list[int]]
    diagnostics: dict

    def serializable(self):
        return {"median":self.median.tolist(),"delta_scale":self.delta_scale.tolist(),
        "delta_q75":self.delta_q75.tolist(),"e03_q99":self.e03_q99.tolist(),
        "activity_mean":self.activity_mean.tolist(),"activity_scale":self.activity_scale.tolist(),
        "e04_q90a":self.e04_q90a.tolist(),"e04_q30p":self.e04_q30p.tolist(),
        "e06_q95":self.e06_q95.tolist(),"s03_pairs":self.s03_pairs,
        "s03_stability":self.s03_stability,"s03_abs_corr":self.s03_corr,
        "s03_control_maps":self.s03_control_maps,
        "s05_graphs":[x.tolist() for x in self.s05_graphs],
        "s05_eigenvectors":[x.tolist() for x in self.s05_eigenvectors],
        "s05_degenerate_eigenspaces":self.s05_degenerate,
        "s05_control_permutations":self.s05_permutations,
        "diagnostics":self.diagnostics,
        "fixed_parameters":{"S03":{"stability_min":.70,"abs_corr_min":.30,"blocks":8},
        "S05":{"ridge":.2,"top_neighbors":2},"E03":{"age_cap":256,"shock_q":.99},
        "E04":{"ema_span":64,"event_qA":.90,"event_qP":.30,"run_cap":64},
        "E06":{"event_q":.95,"periods":[8,64,256]}}}

def fit(rows: list[np.ndarray]) -> Wave2Params:
    # Rows are the fixed B training sample, partitioned by sequence before all
    # learned statistics; neither targets nor dev rows enter this function.
    x = np.concatenate(rows).astype(np.float32)
    dparts = [_delta(r) for r in rows]
    d = np.concatenate(dparts)
    med = np.median(x,0).astype(np.float32); scale = _safe_scale(d)
    q75 = np.quantile(np.abs(d), .75, axis=0).astype(np.float32)

    # S03 matching and stability over eight disjoint sequence blocks.
    pairs=[]; stability=[]; correlations=[]; pair_diag=[]; control_maps=[]
    for pg,vg in PRICE_VOLUME_PAIRS:
        pi,vi=GROUPS[pg],GROUPS[vg]
        pbin=[(np.abs(_delta(r)[:,pi]) > q75[pi]).astype(np.float32) for r in rows]
        vbin=[(np.abs(_delta(r)[:,vi]) > q75[vi]).astype(np.float32) for r in rows]
        full=np.abs(_corr(np.concatenate(pbin),np.concatenate(vbin)))
        rr,cc=linear_sum_assignment(-full)
        counts=np.zeros(11,np.int32)
        for block in np.array_split(np.arange(len(rows)),8):
            br,bc=linear_sum_assignment(-np.abs(_corr(np.concatenate([pbin[i] for i in block]),np.concatenate([vbin[i] for i in block]))))
            for r0,c0 in zip(br,bc):
                where=np.flatnonzero(rr==r0)
                if len(where) and cc[where[0]]==c0: counts[where[0]]+=1
        stable=counts/8
        accepted=[[int(r),int(c)] for r,c,s in zip(rr,cc,stable) if s>=.70 and full[r,c]>=.30]
        pairs.append(accepted); stability.append([float(v) for v in stable]); correlations.append([float(full[r,c]) for r,c in zip(rr,cc)])
        control_maps.append(np.random.default_rng(42 + pg).permutation(11).tolist())
        pair_diag.append({"full_abs_correlation":full.tolist(),"assignment":list(map(lambda z:[int(z[0]),int(z[1])],zip(rr,cc)))})
    # E03 q median robust volumes.
    volume_q=[]; qseries=[]
    for g in VOLUME_GROUPS:
        q_group = [np.median((r[:,g] - med[g]) / np.maximum(_safe_scale(r[:,g]), 1.), axis=1) for r in rows]
        qseries.extend(q_group)
        volume_q.append(np.quantile(np.abs(np.concatenate([np.r_[0., np.diff(v)] for v in q_group])), .99))
    # E04 intensity distribution and E06 event thresholds.
    activity=[]; e06=[]
    for r in rows:
        dr=np.abs(_delta(r)/scale)
        a=[]; p=[]
        for instrument in range(2):
            t=np.concatenate((dr[:,GROUPS[8+2*instrument]],dr[:,GROUPS[9+2*instrument]]),1).mean(1)
            pr=np.concatenate((dr[:,GROUPS[2*instrument]],dr[:,GROUPS[2*instrument+1]]),1).mean(1)
            a.append(t); p.append(pr)
        activity.append(np.column_stack((a,p)))
        e06.append(np.column_stack([dr[:,g].mean(1) for g in GROUPS]))
    act=np.concatenate(activity); am=act.mean(0); asc=np.maximum(act.std(0),1e-6)
    eall=np.concatenate(e06)
    # Graphs are one graph per documented 11-wide price/volume group.
    graphs=[]; eig=[]; deg=[]; perms=[]; gdiag=[]
    rng=np.random.default_rng(42)
    for g in GROUPS[:8]:
        z=np.concatenate([_delta(r)[:,g]/scale[g] for r in rows])
        correlation=np.corrcoef(z,rowvar=False); covariance=correlation + .2*np.eye(11)
        precision=np.linalg.inv(covariance); den=np.sqrt(np.outer(np.diag(precision),np.diag(precision)))
        partial=-precision/den; np.fill_diagonal(partial,0)
        graph=np.zeros((11,11),np.float32)
        for node in range(11):
            for other in np.argsort(np.abs(partial[node]))[-2:]:
                graph[node,other]=graph[other,node]=np.float32(partial[node,other])
        degree=np.sum(np.abs(graph),1)
        lap=np.eye(11)-graph/np.sqrt(np.maximum(np.outer(degree,degree),1e-12))
        _,vec,isdeg=_canonical_eigenvectors(lap)
        perm=rng.permutation(11).tolist()
        graphs.append(graph); eig.append(vec); deg.append(isdeg); perms.append(perm)
        gdiag.append({"partial_correlation":partial.tolist(),"edge_count":int(np.count_nonzero(np.triu(graph,1)))})
    return Wave2Params(med,scale,q75,np.asarray(volume_q,np.float32),am.astype(np.float32),asc.astype(np.float32),
        np.quantile(act[:,[0,2]],.90,0).astype(np.float32),np.quantile(act[:,[1,3]],.30,0).astype(np.float32),
        np.quantile(eall,.95,0).astype(np.float32),pairs,stability,correlations,control_maps,graphs,eig,deg,perms,
        {"s03":pair_diag,"s05":gdiag,"s03_eligible_pairs":int(sum(map(len,pairs)))})

def schema(identifier, p):
    if identifier in ("S03","S03_CONTROL"):
        return [f"{identifier.lower()}_{side}_{s}" for side,pairs in enumerate(p.s03_pairs) for _ in pairs for s in ("product",)] + [f"{identifier.lower()}_{side}_{s}" for side in range(4) for s in ("mean","signed_sum","abs_sum","max_abs")]
    if identifier in ("S05","S05_CONTROL"): return [f"{identifier.lower()}_{n}_{s}" for n in range(8) for s in ("contrast","energy","eig0","eig1","eig2")]
    if identifier=="E03": return [f"e03_{side}_{s}" for side in range(4) for s in ("age","signed_magnitude","return_fraction","distance","max_recovery")]
    if identifier=="E04": return [f"e04_i{i}_{s}" for i in range(2) for s in ("A","P","log_ratio","norm_diff","A_over_ema","P_over_ema","event","run","count64")]
    if identifier=="E04_CONTROL": return [f"e04c_i{i}_{s}" for i in range(2) for s in ("A","P","A_over_ema","P_over_ema")]
    if identifier=="E06": return [f"e06_{n}_{s}" for n in NAMES for s in ("lambda8","lambda64","lambda256","event")] + [f"e06_x{i}" for i in range(18)]
    raise ValueError(identifier)

def transform(raw, identifier, p):
    d=_delta(raw)/p.delta_scale
    n=len(raw)
    if identifier.startswith("S03"):
        out=[]
        for side,(pg,vg) in enumerate(PRICE_VOLUME_PAIRS):
            pairs=p.s03_pairs[side]; values=[]
            for a,b in pairs:
                if identifier.endswith("CONTROL"): b=p.s03_control_maps[side][b]
                values.append(d[:,GROUPS[pg][a]]*d[:,GROUPS[vg][b]])
            if values:
                val=np.column_stack(values); out.extend((val, np.column_stack((val.mean(1),val.sum(1),np.abs(val).sum(1),np.abs(val).max(1)))))
            else: out.append(np.zeros((n,4),np.float32))
        return np.concatenate(out,1).astype(np.float32)
    if identifier.startswith("S05"):
        out=[]
        for k,g in enumerate(GROUPS[:8]):
            x=d[:,g]; graph=p.s05_graphs[k]
            if identifier.endswith("CONTROL"):
                q=np.asarray(p.s05_permutations[k]); graph=graph[q][:,q]
            weights=np.abs(graph); norm=weights.sum(1,keepdims=True)
            neighbor=(x@weights.T)/np.maximum(norm.T,1e-6)
            contrast=np.mean(np.abs(x-neighbor),1); energy=np.mean((x-neighbor)**2,1)
            projection=x@p.s05_eigenvectors[k] if not p.s05_degenerate[k] else np.zeros((n,3),np.float32)
            out.append(np.column_stack((contrast,energy,projection)))
        return np.concatenate(out,1).astype(np.float32)
    if identifier=="E03":
        out=[]
        for k,g in enumerate(VOLUME_GROUPS):
            q=np.median((raw[:,g]-p.median[g])/np.maximum(p.delta_scale[g],1),1)
            dq=np.diff(q,prepend=q[0]); state={1:None,-1:None}; part=np.zeros((n,5),np.float32)
            for t in range(n):
                sign=1 if dq[t]>p.e03_q99[k] else -1 if dq[t]<-p.e03_q99[k] else 0
                if sign: state[sign]=(q[t-1] if t else q[t],q[t],dq[t],t)
                candidates=[v for v in state.values() if v is not None and t-v[3]<=256]
                if candidates:
                    pre,post,amp,step=max(candidates,key=lambda v:v[3]); age=t-step; denom=max(abs(amp),1e-6); recovery=np.clip((q[t]-post)/denom,-2,2)
                    part[t]=(age,amp,recovery,q[t]-pre,max(0.,recovery))
            out.append(part)
        return np.concatenate(out,1)
    dr=np.abs(d)
    if identifier.startswith("E04"):
        out=[]
        for i in range(2):
            a=dr[:,np.r_[GROUPS[8+2*i],GROUPS[9+2*i]]].mean(1); pr=dr[:,np.r_[GROUPS[2*i],GROUPS[2*i+1]]].mean(1)
            ea=_ema_previous(a[:,None],64)[:,0]; ep=_ema_previous(pr[:,None],64)[:,0]
            if identifier=="E04_CONTROL": out.append(np.column_stack((a,pr,a/(ea+1e-6),pr/(ep+1e-6)))); continue
            event=(a>p.e04_q90a[i])&(pr<p.e04_q30p[i]); run=np.zeros(n); count=np.convolve(event.astype(np.float32),np.ones(64),mode="full")[:n]
            for t in range(n): run[t]=min(64,(run[t-1] if t else 0)+1) if event[t] else 0
            nd=(a-p.activity_mean[2*i])/p.activity_scale[2*i]-(pr-p.activity_mean[2*i+1])/p.activity_scale[2*i+1]
            out.append(np.column_stack((a,pr,np.log1p(a)-np.log1p(pr),nd,a/(ea+1e-6),pr/(ep+1e-6),event,run,count)))
        return np.concatenate(out,1).astype(np.float32)
    if identifier=="E06":
        magnitude=np.column_stack([dr[:,g].mean(1) for g in GROUPS]); event=magnitude>p.e06_q95
        pre=np.concatenate([_ema_previous(event.astype(np.float32),s) for s in (8,64,256)],1)
        main=np.empty((n,48),np.float32)
        for k in range(12): main[:,4*k:4*k+4]=np.column_stack((pre[:,k],pre[:,12+k],pre[:,24+k],event[:,k]))
        x=[]
        for i in range(2):
            x.extend((pre[:,2*i]+pre[:,2*i+1],pre[:,4+2*i]+pre[:,5+2*i],pre[:,8+2*i]+pre[:,9+2*i],
                      pre[:,4+2*i]*event[:,2*i],pre[:,5+2*i]*event[:,2*i+1],pre[:,8+2*i]*event[:,2*i],pre[:,9+2*i]*event[:,2*i+1],
                      pre[:,[2*i,2*i+1,4+2*i,5+2*i,8+2*i,9+2*i]].sum(1),event[:,[2*i,2*i+1,4+2*i,5+2*i,8+2*i,9+2*i]].sum(1)))
        return np.column_stack((main,*x)).astype(np.float32)
    raise ValueError(identifier)

