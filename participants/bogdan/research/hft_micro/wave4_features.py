"""Streaming-friendly combined T06 completion and Wave 4 features."""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import numpy as np
from scipy.cluster.vq import kmeans2
from participants.bogdan.research.hft_micro.run_feature_matrix import PRICE_GROUPS,VOLUME_GROUPS
GROUPS=tuple(PRICE_GROUPS)+tuple(VOLUME_GROUPS)
NAMES=("T06","T04_SIGNATURE","T04_LEADLAG","T04_CONTROL","T07_KERNELS","T07_CONTROL","T08_MOTIFS","T08_SHUFFLED")
def delta(x): return np.vstack((np.zeros((1,x.shape[1]),np.float32),np.diff(x,axis=0)))
def rollsum(v,w):
 c=np.cumsum(np.vstack((np.zeros((1,v.shape[1]),np.int64),v)),0);start=np.maximum(0,np.arange(len(v))-w+1);return c[1:]-c[start]
def causal_mean(v,w):
 c=np.cumsum(np.vstack((np.zeros((1,v.shape[1]),np.float64),v)),0);n=np.minimum(np.arange(1,len(v)+1),w)[:,None];start=np.maximum(0,np.arange(len(v))-w+1);return ((c[1:]-c[start])/n).astype(np.float32)
@dataclass
class P:
 med:np.ndarray;scale:np.ndarray;bins:np.ndarray;kernels:np.ndarray;channels:np.ndarray;threshold:np.ndarray;control_weights:np.ndarray;control_threshold:np.ndarray;motifs16:np.ndarray;motifs32:np.ndarray;shuffle:np.ndarray
 def serializable(self): return {k:v.tolist() for k,v in self.__dict__.items()}
def channels(raw,p):
 return np.column_stack([np.median((raw[:,g]-p.med[g])/p.scale[g],1) for g in GROUPS]).astype(np.float32)
def dchannels(raw,p): return delta(channels(raw,p))
def four(raw,p):
 x=dchannels(raw,p);return np.column_stack((x[:,:2].mean(1),x[:,2:4].mean(1),x[:,4:6].mean(1),x[:,6:8].mean(1))).astype(np.float32)
def _windows(v,L):
 # Only train candidate collection; causal feature calculations never call this.
 return np.stack([v[i-L+1:i+1] for i in range(L-1,len(v))])
def fit(rows):
 x=np.concatenate(rows);med=np.median(x,0);q=np.quantile(x,[.25,.75],0);scale=np.where(q[1]-q[0]>1e-6,q[1]-q[0],1).astype(np.float32)
 tmp=type("Q",(),{"med":med,"scale":scale})(); changes=np.concatenate([dchannels(r,tmp) for r in rows]);bins=np.quantile(changes,[.2,.4,.6,.8],0).astype(np.float32)
 rng=np.random.default_rng(42); kernels=np.zeros((64,9),np.float32);chs=np.zeros((64,3),np.int8)
 for k in range(64):
  w=rng.choice(np.array([-1.,0.,1.]),9);w[np.flatnonzero(w)[:3]]=np.where(w[np.flatnonzero(w)[:3]]==0,1,w[np.flatnonzero(w)[:3]]);kernels[k]=w/max(np.linalg.norm(w[w!=0]),1);chs[k]=rng.choice(8,3,replace=False)
 # Candidate pool is deterministic and label-free, bounded per source sequence.
 cand16=[];cand32=[]
 for r in rows[:min(128,len(rows))]:
  z=four(r,tmp);cand16.extend(_windows(z[:min(len(z),2048)],16)[::32]);cand32.extend(_windows(z[:min(len(z),2048)],32)[::32])
 def medoids(c,L):
  a=np.asarray(c[:2048],np.float32); flat=a.reshape(len(a),-1); mean=flat.mean(0);std=np.maximum(flat.std(0),1e-6)
  center,_=kmeans2((flat-mean)/std,8,minit="points",seed=42+L); idx=[np.argmin(np.sum((((flat-mean)/std)-q)**2,1)) for q in center];return a[np.asarray(idx)]
 m16=medoids(cand16,16);m32=medoids(cand32,32)
 # train-only PPV thresholds sampled on the fixed train transform
 response=[]
 for r in rows[:64]:
  response.append(_kernel_response(dchannels(r,tmp),kernels,chs))
 threshold=np.quantile(np.concatenate(response),.75,axis=0).astype(np.float32)
 control_weights=rng.choice(np.array([-1.,0.,1.],np.float32),(4,64)).astype(np.float32)
 control_weights/=np.maximum(np.linalg.norm(control_weights,axis=0,keepdims=True),1.)
 control=np.concatenate([four(r,tmp)@control_weights for r in rows[:64]])
 control_threshold=np.quantile(control,.75,axis=0).astype(np.float32)
 return P(med.astype(np.float32),scale,bins,kernels,chs,threshold,control_weights,control_threshold,m16,m32,rng.permutation(4).astype(np.int8))
def _kernel_response(x,kernels,chs):
 n=len(x);out=np.zeros((n,64),np.float32)
 for k,(w,cs) in enumerate(zip(kernels,chs)):
  for pos,weight in enumerate(w):
   if weight:
    lag=pos*(1<<((k//16)%4));channel=cs[pos % 3];out[lag:,k]+=weight*x[:n-lag,channel] if lag else weight*x[:,channel]
 return out
def _minage(v,w):
 n=len(v);minimum=np.zeros(n,np.float32);age=np.zeros(n,np.float32);q=deque()
 for t,z in enumerate(v):
  while q and q[-1][1]>=z:q.pop()
  q.append((t,float(z)))
  while q[0][0]<t-w+1:q.popleft()
  minimum[t]=q[0][1];age[t]=t-q[0][0]
 return minimum,age
def _signature(x,w):
 n,d=x.shape;s=np.zeros(d);q=np.zeros((d,d));out=np.zeros((n,d+d*d));hist=deque()
 for t,dx in enumerate(x):
  q+=np.outer(s,dx)+.5*np.outer(dx,dx);s+=dx;hist.append(dx)
  if len(hist)>w:
   old=hist.popleft();q=.5*np.outer(old,old)-np.outer(old,s)+q;s-=old
  out[t]=np.r_[s,q.ravel()]
 return out
def schema(name):
 if name=="T06":return [f"t06_{c}_{w}_{z}" for w in (64,256) for c in range(8) for z in ("perm","sign","run","bin")]
 if name=="T04_SIGNATURE":return [f"t04_first_{w}_{i}" for w in (64,256) for i in range(4)]+[f"t04_s_{w}_{i}_{j}" for w in (64,256) for i in range(4) for j in range(4)]+[f"t04_area_{w}_{i}" for w in (64,256) for i in range(6)]
 if name=="T04_LEADLAG":return [f"t04_ll_{w}_{i}_{j}" for w in (64,256) for i in range(8) for j in range(8) if i<j]
 if name=="T04_CONTROL":return [f"t04_c_{w}_{i}_{z}" for w in (64,256) for i in range(4) for z in ("sum","sq","prod")]
 if name.startswith("T07"):return [f"{name.lower()}_{i}_{z}" for i in range(64) for z in ("ppv","mean")]
 return [f"{name.lower()}_{i}_{z}" for i in range(16) for z in ("min","age")]
def t06(x,p):
 n=len(x);out=[]
 for w in (64,256):
  # Pattern / histogram / sign-transition indicators and their causal rolling
  # counts use prefix sums: O(T) at fixed feature count.
  for c in range(8):
   z=x[:,c]; pat=np.zeros((n,6),np.int8)
   for t in range(2,n):
    order=tuple(np.argsort(z[t-2:t+1],kind="stable"));pat[t,(0,1,2,3,4,5).index({(0,1,2):0,(0,2,1):1,(1,0,2):2,(1,2,0):3,(2,0,1):4,(2,1,0):5}[order])]=1
   pc=rollsum(pat,w);den=np.maximum(1,np.minimum(np.arange(1,n+1),w)-2);ent=-np.sum(np.where(pc>0,(pc/den[:,None])*np.log(np.maximum(pc/den[:,None],1e-12)),0),1)/np.log(6)
   s=np.sign(z);change=((s[1:]*s[:-1])<0).astype(np.int8);valid=((s[1:]!=0)&(s[:-1]!=0)).astype(np.int8);sc=rollsum(np.r_[0,change][:,None],w)[:,0];sv=rollsum(np.r_[0,valid][:,None],w)[:,0]
   b=np.sum((z[:,None]>p.bins[:,c]),1);one=np.eye(5,dtype=np.int8)[b];hc=rollsum(one,w);h=hc/np.maximum(1,hc.sum(1,keepdims=True));be=-np.sum(np.where(h>0,h*np.log(np.maximum(h,1e-12)),0),1)/np.log(5)
   # Completed same-sign intervals enter a monotone queue once.  A separate
   # pointer supplies the single interval crossing the left window boundary;
   # this makes clipping exact while remaining amortized O(1) per step.
   runs=[];best=deque();left_ix=0;lr=np.zeros(n);st=0;cur=0;prev=0.
   for t,v in enumerate(s):
    if t and (v==0 or v!=prev):
     if cur:runs.append((st,t-1,cur))
     st=t;cur=0
    if v==0:st=t+1;cur=0
    else:
     if not cur:st=t
     cur+=1
    if t and (v==0 or v!=prev) and runs:
     rs,re,rl=runs[-1]
     while best and best[-1][2]<=rl:best.pop()
     best.append((rs,re,rl))
    left=max(0,t-w+1)
    while left_ix<len(runs) and runs[left_ix][1]<left:left_ix+=1
    while best and best[0][0]<left:best.popleft()
    crossing=0 if left_ix>=len(runs) or runs[left_ix][0]>=left else runs[left_ix][1]-left+1
    active=min(cur,w) if cur else 0
    closed=best[0][2] if best else 0
    lr[t]=max(crossing,active,closed)/min(w,t+1)
    prev=v
   out.extend((ent,sc/np.maximum(sv,1),lr,be))
 return np.column_stack(out).astype(np.float32)
def transform(raw,name,p):
 x=dchannels(raw,p);f=four(raw,p)
 if name=="T06":return t06(x,p)
 if name=="T04_SIGNATURE":
  out=[]
  for w in (64,256):
   sig=_signature(f,w);q=sig[:,4:].reshape(len(f),4,4);out.append(sig[:,:4]);out.append(sig[:,4:]);out.append(np.column_stack([q[:,i,j]-q[:,j,i] for i in range(4) for j in range(i+1,4)]))
  return np.column_stack(out).astype(np.float32)
 if name=="T04_LEADLAG":
  y=np.column_stack((f,np.vstack((np.zeros((1,4)),f[:-1]))));out=[]
  for w in (64,256):
   q=_signature(y,w)[:,8:].reshape(len(y),8,8);out.append(np.column_stack([q[:,i,j]-q[:,j,i] for i in range(8) for j in range(i+1,8)]))
  return np.column_stack(out).astype(np.float32)
 if name=="T04_CONTROL":
  return np.column_stack([v for w in (64,256) for v in (causal_mean(f,w),causal_mean(f*f,w),causal_mean(f,w)*causal_mean(f,w))]).astype(np.float32)
 if name.startswith("T07"):
  if name=="T07_KERNELS":r=_kernel_response(x,p.kernels,p.channels);threshold=p.threshold
  else:r=f@p.control_weights;threshold=p.control_threshold
  return np.column_stack(((causal_mean((r>threshold).astype(np.float32),64)),causal_mean(r,64))).reshape(len(r),128).astype(np.float32)
 motifs=list(p.motifs16)+list(p.motifs32)
 if name=="T08_SHUFFLED":motifs=[m[np.random.default_rng(42+i).permutation(len(m))] for i,m in enumerate(motifs)]
 vals=[]
 for motif in motifs:
  L=len(motif);dist=np.zeros(len(f),np.float32)
  for t in range(L-1,len(f)):dist[t]=np.sqrt(np.mean((f[t-L+1:t+1]-motif)**2))
  vals.extend(_minage(dist,128))
 return np.column_stack(vals).astype(np.float32)
