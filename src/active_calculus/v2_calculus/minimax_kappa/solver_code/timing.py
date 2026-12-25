import time,json,platform,sys,os
from pathlib import Path
import numpy as np
from prepare import read
from solvers import linear,fast_ba,EPS
def fast(y,d,metric):
    d=d*np.sign(d.mean() if metric=='Brier' else (d[y==1].mean()+d[y==0].mean()))
    n=len(y);rows=[]
    for c in (0,1):
        vals=d[y==c];u=np.sort(vals)[::-1][:-1]
        if metric=='BA':rows.append((vals.sum()-np.r_[0,u.cumsum()])/(len(vals)-np.arange(len(u)+1)))
        else:rows.append(u)
    if metric=='Brier':
        pre=np.r_[0,np.sort(np.concatenate(rows))[::-1].cumsum()]
        vals=(d.sum()-pre)/(n-np.arange(len(pre)));hits=np.flatnonzero(vals<-EPS)
        return int(hits[0]) if len(hits) else None
    a,b=rows;mb=np.minimum.accumulate(b)
    def f(k):
        x=np.arange(min(k+1,len(a)))
        return .5*np.min(a[x]+mb[np.minimum(k-x,len(b)-1)])
    if f(n-2)>=-EPS:return None
    l=0;r=n-2
    while l<r:
        mid=(l+r)//2
        if f(mid)<-EPS:r=mid
        else:l=mid+1
    return l
def main():
    out={};u,y,models,ss=read('inspec')
    from itertools import combinations
    rng=np.random.default_rng(20261201)
    for n in (810,10000,100000):
        if n==810:
            m=list(models);pairs=[(models[a],models[b]) for a,b in combinations(m,2) if a.split(' / ')[0]!=b.split(' / ')[0]]
        else:
            y=rng.binomial(1,.31,n);l=rng.normal(size=(1,n));pairs=[(1/(1+np.exp(-(l+z*(2*y-1)+rng.normal(size=(5,n))))),1/(1+np.exp(-(l+.55*(2*y-1)+rng.normal(size=(5,n)))))) for z in [.7]]
        out[n]={}
        for met in ('BA','Brier'):
            vals=[(((a>=.5)==y).mean(0)-((b>=.5)==y).mean(0) if met=='BA' else ((a-y)**2).mean(0)-((b-y)**2).mean(0)) for a,b in pairs]
            times=[]
            for rep in range(7):
                t=time.perf_counter();ans=[fast(y,v,met) for v in vals];times.append(time.perf_counter()-t)
            if n==810:
                ref=json.load(open('integer_linear_gate.json'))
                assert ans==[r['exact'] for r in ref if r['dataset']=='inspec' and r['scope']=='all' and r['metric']==met]
            out[n][met]=dict(pairs=len(vals),times_seconds=times,median_seconds=float(np.median(times)),kappa=ans)
    out['host']='anonymous-cpu-host';out['runtime']=sys.version;out['numpy']=np.__version__;out['affinity']=(sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None);out['load']=os.getloadavg()
    Path('runtime.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()

