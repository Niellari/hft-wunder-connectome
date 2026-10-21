"""Approved Wave 1 causal feature families; none carries physical LOB semantics."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from participants.bogdan.research.hft_micro.run_feature_matrix import FEATURE_COLUMNS, PRICE_GROUPS, VOLUME_GROUPS

BOOK = tuple(PRICE_GROUPS) + tuple(VOLUME_GROUPS)
TRADE = tuple(np.asarray([FEATURE_COLUMNS.index(f"{instrument}_{kind}{i}") for i in range(4)]) for instrument in ("i0","i1") for kind in ("dp","dv"))
EVENT = BOOK + TRADE
NAMES = ("i0_bid_p","i0_ask_p","i1_bid_p","i1_ask_p","i0_bid_v","i0_ask_v","i1_bid_v","i1_ask_v","i0_dp","i0_dv","i1_dp","i1_dv")
WAVE1 = ("S01","S02","S04","S07","E01","E02","E05")

@dataclass
class Wave1Params:
    median: np.ndarray; scale: np.ndarray; abs_q10: np.ndarray; delta_scale: np.ndarray; delta_q75: np.ndarray; pca_components: list[np.ndarray]; pca_variance: list[np.ndarray]; e05_mean: np.ndarray; e05_var: np.ndarray
    def serializable(self):
        return {"median":self.median.tolist(),"scale":self.scale.tolist(),"abs_q10":self.abs_q10.tolist(),"delta_scale":self.delta_scale.tolist(),"delta_q75":self.delta_q75.tolist(),"pca_components":[x.tolist() for x in self.pca_components],"pca_variance":[x.tolist() for x in self.pca_variance],"e05_mean":self.e05_mean.tolist(),"e05_var":self.e05_var.tolist(),"robust_scale_fallback":"max(abs(train_median), 1.0) when IQR < 1e-6","e05_alpha":2/65}

def fit(rows: list[np.ndarray]) -> Wave1Params:
    x=np.concatenate(rows).astype(np.float32); med=np.median(x,0); q=np.quantile(x,[.25,.75],0); scale=q[1]-q[0]; scale=np.where(scale>=1e-6,scale,np.maximum(np.abs(med),1.)).astype(np.float32); aq=np.quantile(np.abs(x),.1,0).astype(np.float32)
    dx=np.concatenate([np.vstack((np.zeros((1,112),np.float32),np.diff(r,axis=0))) for r in rows]); nz=np.where(dx!=0,np.abs(dx),np.nan); ds=np.nanmedian(nz,0); dq=np.nanquantile(nz,.75,0); ds=np.where(np.isfinite(ds)&(ds>=1e-6),ds,1.); dq=np.where(np.isfinite(dq),dq,np.inf)
    comps=[]; vari=[]
    for group in BOOK:
        z=(x[:,group]-med[group])/scale[group]; _,s,v=np.linalg.svd(z-z.mean(0),full_matrices=False); comps.append(v[:3].astype(np.float32)); vari.append((s[:3]**2/max(len(z)-1,1)).astype(np.float32))
    mag=[]
    for r in rows:
        d=np.vstack((np.zeros((1,112),np.float32),np.diff(r,axis=0))); z=np.clip(d/ds,-20,20); mag.append(np.column_stack([np.abs(z[:,g]).mean(1) for g in EVENT]))
    m=np.concatenate(mag); return Wave1Params(med,scale,aq,ds.astype(np.float32),dq.astype(np.float32),comps,vari,m.mean(0).astype(np.float32),m.var(0).astype(np.float32))

def schema(identifier: str) -> list[str]:
    if identifier=="S01": return [f"s01_{n}_{q}" for n in NAMES[:8] for q in ("q10","q25","q50","q75","q90","range90_10")]
    if identifier=="S02": return [f"s02_{n}_{s}" for n in NAMES[4:8] for s in ("hhi","top3","sign_balance","below_absq10")]+[f"s02_{n}_{s}" for n in NAMES[:4] for s in ("max_gap","median_gap")]
    if identifier=="S04": return [f"s04_{n}_{s}" for n in NAMES[:8] for s in ("pc0","pc1","pc2","residual_sq_norm")]
    if identifier=="S07": return [f"s07_i{i}_{m}_{s}" for i in range(2) for m in ("p","v") for s in ("q10","q50","q90","iqr","tail")]
    if identifier=="E01": return [f"e01_{n}_{s}" for n in NAMES for s in ("pos_share","neg_share","pos_sum","neg_abs_sum")]
    if identifier=="E02": return [f"e02_{n}_{s}" for n in NAMES for s in ("age","count16","count64","count256","fano64")]
    if identifier=="E05": return [f"e05_{n}_{s}" for n in NAMES for s in ("surprise","extreme")]+["e05_extreme_groups"]
    raise ValueError(identifier)

def _z(raw,p): return (raw-p.median)/p.scale
def _delta(raw): return np.vstack((np.zeros((1,raw.shape[1]),np.float32),np.diff(raw,axis=0)))
def _event(raw,p):
    d=np.clip(_delta(raw)/p.delta_scale,-20,20); significant=np.abs(_delta(raw))>p.delta_q75; return d,significant
def transform(raw: np.ndarray, identifier: str, p: Wave1Params) -> np.ndarray:
    z=_z(raw,p); n=len(raw)
    if identifier=="S01": return np.concatenate([np.quantile(z[:,g],[.1,.25,.5,.75,.9],axis=1).T for g in BOOK]+[(np.quantile(z[:,g],.9,axis=1)-np.quantile(z[:,g],.1,axis=1))[:,None] for g in BOOK],1).astype(np.float32)
    if identifier=="S02":
        out=[]
        for g in VOLUME_GROUPS:
            a=np.abs(z[:,g]); share=a/(a.sum(1,keepdims=True)+1e-6); out.append(np.column_stack(((share*share).sum(1),np.sort(share,axis=1)[:,-3:].sum(1),(z[:,g]>0).mean(1)-(z[:,g]<0).mean(1),(a<p.abs_q10[g]).mean(1))))
        for g in PRICE_GROUPS:
            gap=np.diff(np.sort(z[:,g],axis=1),axis=1); out.append(np.column_stack((np.maximum(gap,0).max(1),np.median(np.maximum(gap,0),1))))
        return np.concatenate(out,1).astype(np.float32)
    if identifier=="S04":
        out=[]
        for g,c in zip(BOOK,p.pca_components):
            value=z[:,g]; score=value@c.T; out.append(np.column_stack((score,((value-score@c)**2).sum(1)/len(g))))
        return np.concatenate(out,1).astype(np.float32)
    if identifier=="S07":
        out=[]
        for left,right in ((0,1),(2,3),(4,5),(6,7)):
            a,b=z[:,BOOK[left]],z[:,BOOK[right]]; qa=np.quantile(a,[.1,.25,.5,.75,.9],axis=1); qb=np.quantile(b,[.1,.25,.5,.75,.9],axis=1); out.append(np.column_stack((qa[0]-qb[0],qa[2]-qb[2],qa[4]-qb[4],(qa[3]-qa[1])-(qb[3]-qb[1]),((qa[4]-qa[2])-(qa[2]-qa[0]))-((qb[4]-qb[2])-(qb[2]-qb[0])))))
        return np.concatenate(out,1).astype(np.float32)
    d,s=_event(raw,p); flow=[]; events=[]; mag=[]
    for g in EVENT:
        sg=s[:,g]; dg=d[:,g]; flow.append(np.column_stack(((sg&(dg>0)).mean(1),(sg&(dg<0)).mean(1),np.where(sg&(dg>0),dg,0).sum(1),np.where(sg&(dg<0),-dg,0).sum(1)))); events.append(sg.sum(1)>=max(1,int(np.ceil(.25*len(g))))); mag.append(np.abs(dg).mean(1))
    if identifier=="E01": return np.concatenate(flow,1).astype(np.float32)
    if identifier=="E02":
        out=[]
        for e in events:
            age=np.empty(n,np.float32); last=-1
            for t in range(n): age[t]=min(512,t-last if last>=0 else 512); last=t if e[t] else last
            counts=[np.convolve(e.astype(np.float32),np.ones(w,np.float32),mode="full")[:n] for w in (16,64,256)]; f=np.zeros(n,np.float32)
            # Causal 64-step window, left-padded with no-events so early rows
            # are deterministic.  Eight non-overlapping blocks preserve the
            # specified Fano statistic while avoiding Python's O(T*8) loop.
            padded=np.pad(e.astype(np.float32),(63,0)); windows=np.lib.stride_tricks.sliding_window_view(padded,64)
            blocks=windows.reshape(n,8,8).sum(2); mean=blocks.mean(1); f=np.divide(blocks.var(1),mean,out=np.zeros(n,np.float32),where=mean>0)
            out.append(np.column_stack((age,*counts,f)))
        return np.concatenate(out,1).astype(np.float32)
    state_m=p.e05_mean.copy(); state_v=p.e05_var.copy(); alpha=2/65; out=np.empty((n,25),np.float32)
    for t in range(n):
        m=np.asarray([x[t] for x in mag]); surprise=np.clip((m-state_m)/np.sqrt(state_v+1e-6),-10,10); extreme=np.abs(surprise)>3; out[t,:24]=np.ravel(np.column_stack((surprise,extreme.astype(np.float32)))); out[t,-1]=extreme.sum(); diff=m-state_m; state_m+=alpha*diff; state_v=(1-alpha)*state_v+alpha*diff*diff
    return out
