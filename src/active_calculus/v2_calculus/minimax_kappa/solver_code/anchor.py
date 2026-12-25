import numpy as np
from extra import swap
def make_candidates(w,B,sg):
    count=w.n;world=np.zeros(len(count),int);n=len(count)
    def minx(coeff):
        z=world.copy();k=B;p=w.P;g=w.N
        for i in np.argsort(coeff):
            if coeff[i]>0:break
            take=min(count[i],k,p if w.c[i] else g);z[i]=take;k-=take
            if w.c[i]:p-=take
            else:g-=take
            if not k:break
        return z
    def val(z):
        return 2*(w.T-w.t@z)/(w.D-w.d@z)
    x=world.copy()
    for j in range(40):
        f=val(x);d=w.D-w.d@x
        coeff=(sg*w.w/d)@(f[:,None]*w.d-2*w.t)
        z=minx(coeff)
        if np.array_equal(z,x):break
        if sg*w.w@val(z)>=sg*w.w@f:break
        x=z
    return x

def bound(w,B,sg,base=None,counts=None,capP=None,capN=None):
    n=w.n if counts is None else counts
    x0=np.zeros(len(n),int) if base is None else base
    P=w.P if capP is None else capP;N=w.N if capN is None else capN
    T=w.T-w.t@x0;D=w.D-w.d@x0
    # We expose the class caps in the linear subproblem and its denominator endpoints.
    anchor=make_candidates(w,B+x0.sum(),sg)
    ref=2*(w.T-w.t@anchor)/(w.D-w.d@anchor)
    m=len(w.w)
    def minimize(co):
        ix=np.argsort(co,axis=1);ordered=n[ix];cp=w.c[ix]
        prevP=np.cumsum(ordered*cp,axis=1)-ordered*cp
        prevN=np.cumsum(ordered*(1-cp),axis=1)-ordered*(1-cp)
        cap=np.where(cp,P-prevP,N-prevN)
        ordered=np.minimum(ordered,np.maximum(0,cap))
        cnt=np.minimum(ordered,np.maximum(0,B-(np.cumsum(ordered,axis=1)-ordered)))
        sortedco=np.take_along_axis(co,ix,axis=1)
        cnt*=sortedco<0
        return (cnt*sortedco).sum(1),ix,cnt
    dl=np.maximum(1,D+minimize(-w.d)[0])
    mask=(np.arange(1<<m)[:,None]&(1<<np.arange(m)))>0
    q=(sg*w.w)/np.where(mask,dl,D)
    cf=q@(ref[:,None]*w.d-2*w.t)
    lower,order,qty=minimize(cf)
    l=sg*w.w@ref+q@(2*T-ref*D)+lower;j=np.argmin(l)
    z=np.zeros(len(n),int);z[order[j]]=qty[j]
    actual=sg*w.w@(2*(T-w.t@z)/(D-w.d@z))
    return float(l[j]),actual,z

if __name__=='__main__':
    from prepare import read
    from fworld import FWorld
    u,y,m,s=read('inspec')
    for a in list(m)[:3]:
        w=FWorld(y,(m[a]>=.5).astype(int),(m[list(m)[-1]]>=.5).astype(int),s['all'],False)
        B=[167,211,121][list(m).index(a)];import time;t=time.perf_counter()
        print(a,B,bound(w,B,1)[:2],time.perf_counter()-t,flush=True)

