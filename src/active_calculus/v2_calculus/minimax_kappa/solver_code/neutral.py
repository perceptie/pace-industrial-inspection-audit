import copy,itertools,json,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from fworld import FWorld
from prepare import read
from analyze import status
def neutral_search(f):
    common=(np.ptp(f.t,axis=0)<1e-12)&(np.ptp(f.d,axis=0)<1e-12)
    states={(F(0),F(0)):0}
    for t,d,n in zip(f.t[0,common],f.d[0,common],f.n[common]):
        t=F(float(t)).limit_denominator(1000);d=F(float(d)).limit_denominator(1000)
        if not d:continue
        nxt=states.copy()
        for (a,b),c in states.items():
            for j in range(1,n+1):
                key=(a+j*t,b+j*d);nxt[key]=min(nxt.get(key,99999),c+j)
        states=nxt
    z=copy.copy(f)
    z.t=np.ascontiguousarray(f.t[:,~common]);z.d=np.ascontiguousarray(f.d[:,~common]);z.n=f.n[~common];z.c=f.c[~common]
    # Split states by numerical conditional lower bound; test the loosest first.
    rows=np.array([(float(a),float(b),c) for (a,b),c in states.items()])
    def decide(B,sg,cap=10000):
        feasible=rows[rows[:,2]<=B];uncert=[]
        for a,d,c in feasible:
            z.T=f.T-a;z.D=f.D-d;val=sg*z.w@(2*z.T/z.D)
            lo,hi,_=z.search(B-int(c),sg,val,1,-1e-12)
            if hi< -1e-12:return -1
            if lo< -1e-12:uncert.append((lo,a,d,int(c)))
        for _,a,d,c in sorted(uncert):
            z.T=f.T-a;z.D=f.D-d;val=sg*z.w@(2*z.T/z.D)
            lo,hi,_=z.search(B-c,sg,val,cap,-1e-12)
            if hi< -1e-12:return -1
            if lo< -1e-12:return 0
        return 1
    return decide,len(states)
if __name__=='__main__':
    d=json.load(open('inspec_screened.json'));u,y,m,s=read('inspec');res=[]
    for p in d['pairs']:
        k='cos97';o=p['merge'][k]['F1']
        if o['status']!='bounded':continue
        a,b=p['a'],p['b'];world=FWorld(y,(m[a]>=.5).astype(int),(m[b]>=.5).astype(int),d['graph_components'][k],True);sg=np.sign(world.base)
        evaluate,n=neutral_search(world);l,h=o['kappa'];t0=time.monotonic()
        while l!=(h or world.B+1):
            mid=(l+(h or world.B+1)-1)//2
            v=evaluate(mid,sg)
            if v==0:v=evaluate(mid,sg,200000)
            if v==0:break
            if v<0:h=mid
            else:l=mid+1
        if l>world.B:l=None
        res.append(dict(a=a,b=b,kappa=[l,h],states=n,seconds=time.monotonic()-t0));print(res[-1],flush=True)
    Path('neutral_merge.json').write_text(json.dumps(res))

