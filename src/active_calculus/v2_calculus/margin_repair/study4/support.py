from common import *
from fractions import Fraction
from functools import lru_cache
from collections import Counter
import os
from integer_gate import integer_brier
EPS=[0.,.005,.01,.02]
allobs=[(a,b,'BA') for a,b in allpairs]+[(a,b,m) for m in METRICS[1:] for a,b in pairs]
def world(reg,seed):
    rng=np.random.default_rng(616100+seed);dup=np.zeros(len(y),bool)
    if reg in ('G1','G2'):return masks['S1' if reg=='G1' else 'S2'].copy()
    if reg=='G3':dup[ids]=rng.random(len(ids))<prior[ids]
    else:dup[rng.choice(ids,size=(len(ids)+1)//2,replace=False)]=True
    return dup
def stats(x):
    a=np.array([i for i in x if i is not None],float)
    if not len(a):return dict(n=0,mean=None,sd=None,median=None,q25=None,q75=None)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else 0.,median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)))
@lru_cache(None)
def br(i):return integer_brier(pred[i],y)
@lru_cache(None)
def linear(o):
    i,j,m=o
    if m=='BA':return ((hard[i]==y).sum(0)-(hard[j]==y).sum(0)).astype(int),5
    a,da=br(i);b,db=br(j);d=max(da,db)
    return np.array([v*(d//db)-u*(d//da) for u,v in zip(a,b)],dtype=object),5*d
def rat_mean(v,st):
    a=int(v[st==1].sum());n=int((st==1).sum())
    for w in sorted(v[st==0]):
        w=int(w)
        if w*n>=a:break
        a+=w;n+=1
    return Fraction(a,n)
@lru_cache(14000)
def exact(o,sg,packed):
    st=np.frombuffer(packed,np.int8).astype('i');i,j,m=o
    if m!='F1':
        v,d=linear(o);v=v*sg
        if m=='BA':return sum(rat_mean(v[y==c],st[y==c]) for c in (0,1))/(2*d)
        return rat_mean(v,st)/d
    from r1_global import minimum
    active=st>=0
    if sg<0:i,j=j,i
    value,_,_=minimum(y[active],hard[i][:,active].astype(int),hard[j][:,active].astype(int),st[active]==1)
    return value
def pack(st):return st.astype(np.int8).tobytes()
def frac(e):return Fraction(str(e))
def chk(o,v,e,s):
    if v in (-1,1):assert exact(o,int(v),s)>0
    elif v==2:assert exact(o,1,s)>=-frac(e) and exact(o,-1,s)>=-frac(e)
    else:raise ValueError(v)
def arrays(obs):
    a=[];v=[]
    for o in obs:
        ee=eng[o];m=o[2]
        a.append(np.asarray(linear(o)[0]+5,'i') if m=='BA' else ee.code if m=='F1' else np.zeros(len(y),'i'))
        v.append(ee.v if m!='F1' else np.zeros(len(y)))
    return np.ascontiguousarray(a,'i'),np.ascontiguousarray(v,float)
def perc(x):return float(x*100)
