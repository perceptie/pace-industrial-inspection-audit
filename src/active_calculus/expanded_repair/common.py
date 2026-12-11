import ctypes
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numpy.ctypeslib import ndpointer

import os
import sys
import gzip
ROOT=Path(__file__).resolve().parent
ARTIFACT=Path(os.getenv('PACE_V2_ROOT', ROOT.parents[2]))
CALCULUS=ARTIFACT/'v2_calculus'
P2=CALCULUS/'minimax_kappa'
P1=CALCULUS/'forensics_distortion'
RELEASE=ARTIFACT/'inputs/release'
sys.path.insert(0, str(P2/'solver_code'))
DATA=np.load(ARTIFACT.parent/'results/suite_b_vision/panels/expanded/inspec.npz')
units=DATA['units'].tolist()
y=DATA['y'].astype('i')
models=DATA['models'].tolist()
pred=DATA['p']
hard=pred>=.5
masks={k:DATA[k] for k in ('S1','S2','S3')}
sus=masks['S3']
ids=np.flatnonzero(sus)
raw=json.loads((P1/'exp_a_visual_forensics.json').read_text())
proximity=raw['datasets']['inspec']['cross_split']['per_test_unit_proximity']['all_train']
cos=np.array([proximity[u]['max_cos'] for u in units])
assert np.array_equal(cos>=.97,sus) and [sum(masks[k]) for k in masks]==[84,149,383]
prior=1/(1+np.exp(-((cos-.98)/.008)))
rgb=[i for i,name in enumerate(models) if not name.startswith('Leaked')]
pairs=[(i,j) for i,j in itertools.combinations(rgb,2) ]
assert len(pairs)==105
allpairs=list(itertools.combinations(rgb,2))
library=ctypes.CDLL(str(ROOT/'engine.so'))
I=ndpointer(np.int32,flags='C_CONTIGUOUS')
D=ndpointer(np.float64,flags='C_CONTIGUOUS')
library.fsolve.argtypes=[ctypes.c_int,I,I,ctypes.c_int,D,I]
library.fsolve.restype=ctypes.c_longlong
library.exact_means.argtypes=[ctypes.c_int,I,I,I,ctypes.c_int,ctypes.c_int,D,I]
library.exact_means.restype=None
library.msolve.argtypes=[ctypes.c_int,I,D,I,ctypes.c_int,ctypes.c_int,D,I]
library.msolve.restype=None
METRICS=('BA','Brier','F1')
def key(ob):return '%s/%s/%s'%ob
def parse(k):
    i,j,m=k.split('/');return int(i),int(j),m
def save(name,obj):
    p=ROOT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));t.replace(p)
def init():return (~sus).astype('i')
from functools import lru_cache
from integer_gate import integer_brier
@lru_cache(None)
def losses(i):
    return integer_brier(pred[i],y)
def encode(values,den):
    # Frozen dyadic denominators divide 2^192; retain every binary input bit.
    scale=1<<192
    assert scale%den==0
    encoded=[]
    for v in values:
        n=int(v)*(scale//den);digits=[]
        for _ in range(7):
            n,r=divmod(n,1<<28);digits.append(r)
        assert -(1<<27)<=n<(1<<27)
        encoded.append(digits+[n])
    return np.asarray(encoded,dtype='i')
class Engine:
    def __init__(self,i,j,m):
        self.m=m; self.i=i;self.j=j
        a,b=hard[i],hard[j]
        if m=='F1':
            self.code=(y<<10).copy()
            for k,h in enumerate(np.concatenate([a,b])):self.code|=h.astype('i')<<k
        elif m=='BA':
            self.v=(a==y).mean(0)-(b==y).mean(0)
            self.digits=encode((a==y).sum(0)-(b==y).sum(0),1)
        else:
            x,dx=losses(i);z,dz=losses(j);den=max(dx,dz)
            self.v=((pred[j]-y)**2).mean(0)-((pred[i]-y)**2).mean(0)
            self.digits=encode([q*(den//dz)-p*(den//dx) for p,q in zip(x,z)],den)
    def solve(self,state,children=False):
        n=len(state);v=np.zeros(2+4*n if children else 2);w=np.zeros((2,n),'i')
        if self.m=='F1':library.fsolve(n,self.code,state,children,v,w)
        else:library.exact_means(n,y,self.digits,state,self.m=='BA',children,v,w)
        return v[:2],w,v[2:].reshape(2,2,n) if children else None
    def truth(self,keep):
        vals=[]
        for i in (self.i,self.j):
            yy=y[keep];h=hard[i][:,keep]
            if self.m=='F1':v=(2*(h*yy).sum(1)/(h.sum(1)+yy.sum())).mean()
            elif self.m=='BA':v=.5*(h[:,yy==1].mean()+1-h[:,yy==0].mean())
            else:v=-np.mean((pred[i][:,keep]-yy)**2)
            vals.append(v)
        return vals[0]-vals[1]
eng={(i,j,m):Engine(i,j,m) for i,j in allpairs for m in METRICS if m=='BA' or (i,j) in pairs}
def sign(z):return 1 if z[0]>1e-12 else (-1 if z[1]<-1e-12 else 0)

