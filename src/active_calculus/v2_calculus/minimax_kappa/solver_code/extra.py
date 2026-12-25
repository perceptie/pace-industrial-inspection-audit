import json,itertools,sys,time
from pathlib import Path
import numpy as np
from prepare import read
from auc import kernel
from milp import kappa_auc
from fworld import FWorld
from grid import grid

def swap(w,B,sg):
    # Optimize the same bounded world under the continuous gradient; finish with discrete swaps.
    n=w.n;cls=w.c
    def f(x):return sg*w.w@(2*(w.T-w.t@x)/(w.D-w.d@x))
    def assign(cost,budget,force=False):
        z=np.zeros(len(n),int);p=w.P;ng=w.N
        for i in np.argsort(cost):
            if not force and cost[i]>=0:break
            q=min(n[i],budget,p if cls[i] else ng);z[i]=q;budget-=q
            if cls[i]:p-=q
            else:ng-=q
            if budget==0:break
        return z
    def grad(x):
        t=w.T-w.t@x;d=w.D-w.d@x
        return np.sum((2*sg*w.w/d)[:,None]*((t/d)[:,None]*w.d-w.t),axis=0)
    best=sg*w.base;rng=np.random.default_rng(113)
    for rep in range(5):
        x=np.zeros(len(n),int) if rep==0 else assign(grad(np.zeros(len(n)))+rng.normal(0,.003,len(n)),B,True)
        for it in range(80):
            cost=grad(x);z=assign(cost,B);val=f(x)
            if f(z)<val-1e-14:x=z;continue
            # Best feasible single exchange, insertion or deletion.
            ip=np.flatnonzero(x<n);im=np.flatnonzero(x>0)
            ids=np.r_[ip,len(x)];rm=np.r_[im,len(x)];d=np.c_[w.d,np.zeros(len(w.w))];t=np.c_[w.t,np.zeros(len(w.w))]
            vals=np.einsum('k,kij->ij',sg*w.w,2*((w.T-w.t@x)[:,None,None]-t[:,ids,None]+t[:,None,rm])/np.maximum(1,(w.D-w.d@x)[:,None,None]-d[:,ids,None]+d[:,None,rm]))
            plus=np.r_[cls,0];minus=np.r_[1-cls,0]
            ok=(x.sum()+(ids[:,None]<len(x))-(rm[None,:]<len(x))<=B)&(x@cls+plus[ids,None]-plus[rm][None,:]<=w.P)&(x@(1-cls)+minus[ids,None]-minus[rm][None,:]<=w.N)
            vals=np.where(ok,vals,np.inf);i,j=np.unravel_index(np.argmin(vals),vals.shape)
            if vals[i,j]>=val-1e-14:break
            if ids[i]<len(x):x[ids[i]]+=1
            if rm[j]<len(x):x[rm[j]]-=1
        best=min(best,f(x))
    return best

def extra(ds):
    df='inspec_complete.json' if ds=='inspec' else ds+'_refined.json'
    data=json.load(open(df));u,y,models,sets=read(ds);audits=[]
    for p in data['pairs']:
        a,b=p['a'],p['b'];aa,bb=[models[m] for m in (a,b)];ha=(aa>=.5).astype(int);hb=(bb>=.5).astype(int)
        for section in ['exclusion','merge']:
            for s,metrics in p[section].items():
                if metrics['F1']['status']!='bounded':continue
                world=FWorld(y,ha,hb,sets[s] if section=='exclusion' else data['graph_components'][s],section=='merge')
                r=metrics['F1'];l,h=r['kappa'];B=world.B;sg=1 if r['baseline']>0 else -1
                if l is None:continue
                right=h or B+1
                i=l
                while i<right:
                    mid=(i+right)//2;v=swap(world,mid,sg)
                    if v<-1e-12:right=mid
                    else:i=mid+1
                h=right if right<=B else None
                # Run banded denominator MILP at the last budget below the feasible reversal.
                k=(h or B+1)-1
                if k>=l:
                    lower,best=grid(world,k,sg,1.,width=12,sec=3.)
                    audits.append([a,b,section,s,k,lower,best])
                    if lower>=0:l=k+1 if k<B else None
                    if best<-1e-12:h=k
                r['kappa']=[l,h];r['status']='certified_no_strict_reversal' if l is None else 'exact_finite' if l==h else 'bounded'
                print(ds,section,s,a,b,r['kappa'],flush=True)
    data['grid_refinements']=audits
    Path(ds+'_final.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
if __name__=='__main__':extra(sys.argv[1])

