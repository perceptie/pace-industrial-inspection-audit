import ctypes,itertools
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
lib=ctypes.CDLL(str(Path(__file__).with_name('f1.so')))
lib.f1min.argtypes=[ndpointer(np.int32,flags='C_CONTIGUOUS')]*2+[ctypes.c_int,ndpointer(np.float64,flags='C_CONTIGUOUS')]
lib.f1min.restype=None
EPS=1e-12

def linear(y,d,s,metric,B=None):
    """d = single-unit correctness/loss or paired difference, averaged across fitted seeds."""
    B=int(s.sum()) if B is None else B
    result=[]
    for sign in (1,-1):
        rows=[];rem=[]
        for cls in (0,1):
            v=sign*d[y==cls]; vS=np.sort(sign*d[(y==cls)&s])[::-1][:min(len(v)-1,B)]
            rows.append((v.sum()-np.r_[0,np.cumsum(vS)])/(len(v)-np.arange(len(vS)+1)))
            rem.append(vS)
        if metric=='Brier':
            eligible=np.sort(np.concatenate(rem))[::-1][:B]
            n=np.arange(len(eligible)+1); a=(sign*d.sum()-np.r_[0,np.cumsum(eligible)])/(len(y)-n)
            out=np.pad(a,(0,B-len(eligible)),mode='edge')
        else:
            a,b=rows;out=np.full(B+1,np.inf)
            for j,v in enumerate(a):
                n=min(len(b),B+1-j)
                if n:np.minimum(out[j:j+n],.5*(v+b[:n]),out=out[j:j+n])
        result.append(sign*np.minimum.accumulate(out))
    return np.array(result)

def fast_ba(y,d,s,B):
    """One at-most budget query, O(N log N+B); used by scalable kappa bisection."""
    rows=[]
    for cls in (0,1):
        vals=d[y==cls]; rem=np.sort(d[(y==cls)&s])[::-1][:min(B,len(vals)-1)]
        rows.append((vals.sum()-np.r_[0,np.cumsum(rem)])/(len(vals)-np.arange(len(rem)+1)))
    a,b=rows
    return .5*np.min(a+np.minimum.accumulate(b)[np.minimum(B-np.arange(len(a)),len(b)-1)])

def f1curve(y,a,b,s,B=None):
    B=int(s.sum()) if B is None else B
    result=[]
    for x,z,sg in [(a,b,1),(b,a,-1)]:
        code=(4*y+2*x+z).astype(int)
        allc=np.bincount(code,minlength=8).astype('i4');sc=np.bincount(code[s],minlength=8).astype('i4')
        out=np.empty(B+1);lib.f1min(allc,sc,B,out);result.append(sg*out)
    return np.array(result)

def zero_cross(lo,hi,eps=EPS):
    """Bounds for first STRICT sign reversal in favored orientation. None = infinity."""
    a=np.flatnonzero(lo < -eps); b=np.flatnonzero(hi < -eps)
    return [int(a[0]) if len(a) else None,int(b[0]) if len(b) else None]

def points(outer,inner):
    B=outer.shape[1]-1
    assert np.all(outer[0]<=inner[0]+2e-10) and np.all(outer[1]>=inner[1]-2e-10)
    return {str(k):{'outer':outer[:,k].tolist(),'attained':inner[:,k].tolist()} for k in sorted({0,min(B,1),min(B,5),min(B,10),B})}
def result(outer,inner,single=False):
    raw=outer[0,0]; assert abs(raw-outer[1,0])<1e-10
    r={'baseline':float(raw),'budgets':points(outer,inner)}
    if single:return r
    if abs(raw)<EPS:r.update(status='baseline_tie',kappa=None);return r
    low,feas=(outer[0],inner[0]) if raw>0 else (-outer[1],-inner[1])
    k=zero_cross(low,feas)
    r.update(kappa=k,status='certified_no_strict_reversal' if k[0] is None else 'exact_finite' if k[0]==k[1] else 'bounded')
    return r

def f1greedy(y,aa,bb,s):
    # All equal signatures have identical updates; choose a single common world.
    sig=np.vstack([y,aa,bb]).T
    sig,counts=np.unique(sig[s],axis=0,return_counts=True);sig=sig.T
    seeds=len(aa);yp=sig[0];ap=sig[1:1+seeds];bp=sig[1+seeds:]
    T=np.stack([aa@ y,bb@ y]); D=np.stack([aa.sum(1),bb.sum(1)])+sum(y)
    stepT=np.stack([ap*yp,bp*yp]);stepD=np.stack([yp+ap,yp+bp])
    baseline=(2*T/D);base=np.mean(baseline[0]-baseline[1]); paths=[]
    for sign in (1,-1):
        n=counts.copy();pr=sum(y);ng=len(y)-pr
        t=T.copy();d=D.copy();path=[base]
        for j in range(int(s.sum())):
            ok=(n>0)&np.where(yp,pr>1,ng>1)
            if not ok.any():path.extend([path[-1]]*(int(s.sum())-j));break
            tt=t[:,:,None]-stepT;dd=d[:,:,None]-stepD
            vals=2*tt/np.maximum(dd,1)
            delta=(vals[0]-vals[1]).mean(0)
            i=np.argmin(np.where(ok,sign*delta,np.inf))
            path.append(delta[i]);t-=stepT[:,:,i];d-=stepD[:,:,i];n[i]-=1;pr-=yp[i];ng-=1-yp[i]
        paths.append(sign*np.minimum.accumulate(sign*np.array(path)))
    return np.array(paths)

