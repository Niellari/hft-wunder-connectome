"""Wave 3 fixed causal temporal representations over eight anonymous aggregates."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from participants.bogdan.research.hft_micro.run_feature_matrix import PRICE_GROUPS, VOLUME_GROUPS
CHANNELS=tuple(PRICE_GROUPS)+tuple(VOLUME_GROUPS)
WAVE3=("T01_128","T01_512","T01_2048","T01_NEAR","T02_EVENT","T02_ROW","T03_CUSUM","T03_LOCAL","T05_HAAR","T05_STATS","T06_NONLINEAR","T09_RECURRENCE","T09_SHUFFLED_STATE")

def d(x): return np.vstack((np.zeros((1,x.shape[1]),np.float32),np.diff(x,axis=0)))
def rollmean(x,w):
    z=np.cumsum(np.vstack((np.zeros((1,x.shape[1]),np.float64),x)),0); out=np.zeros_like(x,np.float32)
    out[w-1:]=((z[w:]-z[:-w])/w).astype(np.float32); return out
def previous_ema(x,span):
    a=np.float32(2/(span+1)); out=np.zeros_like(x,np.float32); s=np.zeros(x.shape[1],np.float32)
    for t in range(len(x)): out[t]=s;s=(1-a)*s+a*x[t]
    return out
@dataclass
class P:
    med:np.ndarray; scale:np.ndarray; evq:np.ndarray; inovscale:np.ndarray; bins:np.ndarray; statebins:np.ndarray; trans:np.ndarray; shuffle:list[int]
    def serializable(self): return {k:(v.tolist() if hasattr(v,"tolist") else v) for k,v in self.__dict__.items()}
def agg(raw,p):
    return np.column_stack([np.median((raw[:,g]-p.med[g])/p.scale[g],1) for g in CHANNELS]).astype(np.float32)
def fit(rows):
    x=np.concatenate(rows); med=np.median(x,0); q=np.quantile(x,[.25,.75],0); sc=np.where(q[1]-q[0]>1e-6,q[1]-q[0],1).astype(np.float32)
    a=np.concatenate([np.column_stack([np.median((r[:,g]-med[g])/sc[g],1) for g in CHANNELS]) for r in rows]); ch=np.concatenate([d(np.column_stack([np.median((r[:,g]-med[g])/sc[g],1) for g in CHANNELS])) for r in rows])
    evq=np.nanquantile(np.where(np.abs(ch)>0,np.abs(ch),np.nan),.9,0); evq=np.where(np.isfinite(evq)&(evq>1e-6),evq,1.).astype(np.float32); inov=ch-previous_ema(ch,256); iq=np.quantile(inov,[.25,.75],0); iscale=np.maximum(iq[1]-iq[0],1e-6)
    bins=np.quantile(ch,[.2,.4,.6,.8],0)
    trans=np.ones((81,81),np.float64)
    # Train-only smoothed 4-channel transition matrix.
    q4=np.column_stack((ch[:,:2].mean(1),ch[:,2:4].mean(1),ch[:,4:6].mean(1),ch[:,6:8].mean(1)))
    b4=np.quantile(q4,[1/3,2/3],0); s=np.sum(((q4>b4[0])+(q4>b4[1]))*np.array([1,3,9,27]),1)
    for i,j in zip(s[:-1],s[1:]): trans[i,j]+=1
    trans/=trans.sum(1,keepdims=True)
    return P(med.astype(np.float32),sc,evq.astype(np.float32),iscale.astype(np.float32),bins.astype(np.float32),b4.astype(np.float32),trans.astype(np.float32),np.random.default_rng(42).permutation(4).tolist())
def schema(n):
    if n.startswith("T01"): return [f"{n.lower()}_{c}_{s}" for c in range(8) for s in ("mean","absmean","std","available")]
    if n.startswith("T02"): return [f"{n.lower()}_{c}_{s}{i}" for c in range(8) for s in ("mag","age","interval") for i in range(4)]+[f"{n.lower()}_{c}_insufficient" for c in range(8)]
    if n.startswith("T03"): return [f"{n.lower()}_{c}_{s}" for c in range(8) for s in (("pos","neg","event","age") if n=="T03_CUSUM" else ("innovation","ema_abs"))]
    if n.startswith("T05"): return [f"{n.lower()}_{c}_{h}_{s}" for c in range(8) for h in (8,32,128,256) for s in ("contrast","energy")]
    if n=="T06_NONLINEAR": return [f"t06_{c}_{w}_{s}" for c in range(8) for w in (64,256) for s in ("perm_entropy","sign_change","max_run","bin_entropy")]
    if n.startswith("T09"): return [f"{n.lower()}_{s}" for s in ("count64","count256","last_age","neglog_transition","ordinal_count")]
    raise ValueError(n)
def transform(raw,n,p):
    a=agg(raw,p); x=d(a); N=len(x)
    if n.startswith("T01"):
        if n=="T01_NEAR": lo,hi=0,64
        else: lo,hi=65,int(n.split("_")[1])
        out=[]
        for t in range(N):
            z=x[max(0,t-hi+1):max(0,t-lo+1)]
            out.append(np.r_[z.mean(0) if len(z) else np.zeros(8),np.abs(z).mean(0) if len(z) else np.zeros(8),z.std(0) if len(z) else np.zeros(8),np.full(8,len(z)/(hi-lo+1))])
        return np.asarray(out,np.float32)
    if n.startswith("T02"):
        out=np.zeros((N,8*13),np.float32)
        for c in range(8):
            events=[]; q=p.evq[c]
            for t in range(N):
                if n=="T02_EVENT" and abs(x[t,c])>q: events.append((t,x[t,c]/max(q,1e-6)))
                if n=="T02_ROW": events=[(max(0,t-k),x[max(0,t-k),c]/max(q,1e-6)) for k in (1,2,4,8)]
                ev=events[-4:]; base=13*c
                for i,(at,v) in enumerate(reversed(ev)): out[t,base+3*i:base+3*i+3]=(v,min(512,t-at),min(512,at-(ev[-2-i][0] if len(ev)>i+1 else at)))
                out[t,base+12]=float(len(ev)<4)
        return out
    if n.startswith("T03"):
        ema=previous_ema(x,256); inn=(x-ema)/p.inovscale
        if n=="T03_LOCAL": return np.column_stack((inn,previous_ema(abs(inn),256))).astype(np.float32)
        out=np.zeros((N,32),np.float32); pos=np.zeros(8);neg=np.zeros(8);age=np.full(8,512)
        for t in range(N):
            pos=np.maximum(0,pos+inn[t]-.5);neg=np.minimum(0,neg+inn[t]+.5); event=(pos>=5)|(neg<=-5);age=np.minimum(512,age+1);age[event]=0
            out[t]=np.r_[pos,neg,event,age];pos[event]=0;neg[event]=0
        return out
    if n.startswith("T05"):
        out=[]
        for h in (8,32,128,256):
            recent=rollmean(x,h); prior=np.vstack((np.zeros((h,8)),recent[:-h])); contrast=recent-prior
            if n=="T05_HAAR": out.extend((contrast,contrast*contrast))
            else:
                mean=rollmean(x,2*h); mean2=rollmean(x*x,2*h); out.extend((mean,np.sqrt(np.maximum(mean2-mean*mean,0))))
        return np.column_stack(out).astype(np.float32)
    if n=="T06_NONLINEAR":
        out=np.zeros((N,64),np.float32)
        for t in range(N):
            for wi,w in enumerate((64,256)):
                z=x[max(0,t-w+1):t+1]
                for c in range(8):
                    s=np.sign(z[:,c]); tri=np.diff(s); base=(wi*8+c)*4; out[t,base+1]=(tri!=0).mean() if len(tri) else 0
                    run=1;best=1
                    for v in tri: run=run+1 if v==0 else 1;best=max(best,run)
                    b=np.digitize(z[:,c],p.bins[:,c]); hist=np.bincount(b,minlength=5)/max(1,len(b)); out[t,base+2]=best;out[t,base+3]=-np.sum(hist[hist>0]*np.log(hist[hist>0]))
                    if len(z)>=3:
                        pat=(z[2:,c]>z[1:-1,c]).astype(int)+2*(z[1:-1,c]>z[:-2,c]); h=np.bincount(pat,minlength=4)/len(pat);out[t,base]=-np.sum(h[h>0]*np.log(h[h>0]))
        return out
    q4=np.column_stack((x[:,:2].mean(1),x[:,2:4].mean(1),x[:,4:6].mean(1),x[:,6:8].mean(1)))
    if n=="T09_SHUFFLED_STATE": q4=q4[:,p.shuffle]
    b=p.statebins; state=np.sum(((q4>b[0])+(q4>b[1]))*np.array([1,3,9,27]),1); out=np.zeros((N,5),np.float32); last={}
    patterns=[]
    for t,s in enumerate(state):
        hist=state[max(0,t-256):t]; out[t,0]=(hist[-64:]==s).sum();out[t,1]=(hist==s).sum();out[t,2]=min(512,t-last[s]) if s in last else 512
        out[t,3]=-np.log(p.trans[state[t-1],s]) if t else 0; pat=tuple(state[max(0,t-2):t+1]);out[t,4]=sum(v==pat for v in patterns[-64:]);patterns.append(pat);last[s]=t
    return out

