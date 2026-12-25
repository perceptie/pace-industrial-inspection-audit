"""Pinned binary workload shared by all scaled backends. Unit scores are explicitly repeated over views in the scale suite."""
from pathlib import Path
import json, struct
import hashlib
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'runs'/'data'
DATA.mkdir(parents=True,exist_ok=True)
U=np.dtype([('m','<i4'),('group','<i4'),('y','u1'),('split','u1')],align=False)
AXES={'A':[100,1000,10000,50000,100000,250000,500000],'B':[1,2,4,8,16,32,64],'C':[0,.25,.5,1,1.5,2,2.5],'D':[4,16,64,128,256,512]}
@lru_cache(maxsize=None)
def file_hash(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build_hash(backend):
    if backend=='cpp':return file_hash(ROOT/'pace_cpp')
    names={'sql':['pace_sql.py','pace_core.py','metrics.py'],'python':['pace_core.py','pace_incremental.py','metrics.py'],'shacl':['baseline_shacl.py']}[backend]
    return hashlib.sha256(''.join(file_hash(ROOT/'src'/f) for f in names).encode()).hexdigest()
def config(axis,x):
    return (int(x) if axis=='A' else 10000,int(x) if axis=='B' else 4,int(x) if axis=='D' else 8,float(x) if axis=='C' else 0.)
def create(n,cv):
    path=DATA/f'n{n}_cv{cv:.2f}.bin'
    if path.exists(): return path
    rng=np.random.default_rng(20261130+n)
    i=np.arange(n)
    if cv:
        # Deterministic quantile coupling uses a Pareto(1.5) variate and integer quantization.
        base=np.minimum(rng.pareto(1.5,n),128)
        lo,hi=0.,64.
        for _ in range(48):
            t=(lo+hi)/2
            m=1+np.rint(t*base).astype(np.int32)
            if m.std()/m.mean()<cv: lo=t
            else: hi=t
        m=1+np.rint(hi*base).astype(np.int32)
    else: m=np.full(n,2,np.int32)
    u=np.empty(n,U); u['m']=m
    u['y']=rng.integers(0,2,n); u['split']=rng.integers(0,2,n)
    u['group']=np.where(i%4==0,-1,i)
    # Correlate multiplicity with the fixed scorer's class-conditional correctness.
    p=(rng.integers(0,8,n)+np.where(m>np.median(m),u['y'].astype(int)*2-1,0)).clip(0,7)
    scores=np.repeat(p.astype('u1'),m)
    with path.open('wb') as f:
        f.write(struct.pack('<QQ',n,len(scores))); u.tofile(f);scores.tofile(f)
    return path
def read(path):
    with open(path,'rb') as f:
        n,v=struct.unpack('<QQ',f.read(16));u=np.fromfile(f,U,n);s=np.fromfile(f,'u1',v)
    return u,s
def lineage(d,k):
    parents={f'f{i}':f'f{i-1}' if i else 'rgb' for i in range(d)}
    return parents,{f'claim{i}':f'f{d-1}' for i in range(k)}
if __name__=='__main__':
    import hashlib
    for axis,values in AXES.items():
        for x in values:
            n,d,k,cv=config(axis,x); create(n,cv)
    print(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.bin')},indent=2))

