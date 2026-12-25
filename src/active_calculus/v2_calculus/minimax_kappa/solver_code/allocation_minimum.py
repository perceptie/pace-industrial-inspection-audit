"""Objective optimisation over exact class quotas with integer seed-matching screening."""
import ctypes
from fractions import Fraction as Q
import numpy as np
from recertify_f1 import I,L,SCALE,gap

def optimize(lib,y,A,B,s,maxnodes=250000):
    ids=np.flatnonzero(s);P=int(y[ids].sum());N=len(ids)-P
    P=min(P,int(y.sum())-1);N=min(N,int((1-y).sum())-1);cap=P+N
    codes=(4*y+2*A+B).astype('i4')
    types,inv,cnt=np.unique(codes[:,ids].T,axis=0,return_inverse=True,return_counts=True)
    types=np.ascontiguousarray(types);cnt=cnt.astype('i4');total=np.stack([np.bincount(c,minlength=8) for c in codes]).astype('i4')
    lib.exact_grid.argtypes=[I,I,ctypes.c_int,ctypes.c_int,ctypes.c_int,L];lib.exact_grid.restype=None
    fn=lib.thresholdcell;fn.argtypes=[ctypes.c_int,I,I,I,ctypes.c_int,ctypes.c_int,ctypes.c_int,I,I,L,I];fn.restype=ctypes.c_int
    levels={0:0}
    for a in A:
        nxt={}
        for j,b in enumerate(B):
            code=4*y+2*a+b;g=np.empty((P+1,N+1),'i8')
            lib.exact_grid(np.bincount(code,minlength=8).astype('i4'),np.bincount(code[s],minlength=8).astype('i4'),P,N,cap,g.ravel())
            for mask,v in levels.items():
                if mask>>j&1:continue
                k=mask|(1<<j);q=v+g
                if k in nxt:np.maximum(nxt[k],q,out=nxt[k])
                else:nxt[k]=q
        levels=nxt
    bound=levels[31];H=np.r_[A,B];w=[]
    while True:
        keep=np.ones(len(y),bool);keep[w]=False;T=H[:,keep]@y[keep];D=H[:,keep].sum(1)+y[keep].sum()
        delta=np.where(keep[ids],-1,1);hc=H[:,ids];yc=y[ids]
        v=np.repeat([1,-1],5)@(2*(T[:,None]+delta*hc*yc)/(D[:,None]+delta*(hc+yc)))
        i=int(ids[np.argmin(v)]);ww=sorted(set(w)^{i})
        if gap(y,A,B,ww)>=gap(y,A,B,w):break
        w=ww
    best=gap(y,A,B,w);nodes=0
    order=np.argsort(bound.ravel())
    for linear in order:
        i,j=np.unravel_index(linear,bound.shape)
        if Q(int(bound[i,j]),5*SCALE)>=best:break
        while True:
            keep=np.ones(len(y),bool);keep[w]=False
            ref=np.stack([np.bincount(c[keep],minlength=8) for c in codes]).astype('i4')
            seen=np.zeros(1,'i4');choice=np.zeros(len(cnt),'i4');margin=np.zeros(1,'i8')
            result=fn(len(cnt),types.ravel(),cnt,total.ravel(),int(i),int(j),maxnodes,seen,choice,margin,ref.ravel());nodes+=int(seen[0])
            if result==1:break
            if result==-1:return None,w,nodes
            assert result==0
            ww=sorted(int(idx) for a,n in enumerate(choice) for idx in ids[inv==a][:n])
            val=gap(y,A,B,ww);assert val<best;best,w=val,ww
    return best,w,nodes

