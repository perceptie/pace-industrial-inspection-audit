import numpy as np
import highspy as hs
from milp import MILP
def tighten_D(f,cap,cat,lo,hi,const,cost,live,dl,du,target):
    """Each potential counterexample belongs to one affine sublevel set. Range each denominator there."""
    if len(live)>64 or not len(live):return dl,du
    n=len(f.n);m=MILP();x=[m.var(0,v) for v in f.n];m.row(0,cap,[(j,1) for j in x])
    for i,(a,b) in enumerate(zip(lo,hi)):m.row(a,b,[(j,1) for j in np.flatnonzero(cat==i)])
    for i,maxv in [(0,f.N),(1,f.P)]:m.row(0,maxv,[(j,1) for j in np.flatnonzero(f.c==i)])
    h=m.solve(1.);ii=np.arange(n,dtype='i4');overall_lo=np.full(len(f.D),np.inf);overall_hi=-overall_lo.copy()
    base=np.array([np.ones(n)]+[(cat==j).astype(float) for j in range(len(lo))]+[(f.c==i).astype(float) for i in (0,1)])
    lower=np.r_[0,lo,0,0];upper=np.r_[cap,hi,f.N,f.P]
    for j in live:
        rhs=target-const[j]+1e-8
        def dual(obj):
            lam=np.array(h.getSolution().row_dual);lam[-1]=min(lam[-1],0)
            rest=obj-lam[:-1]@base-lam[-1]*cost[j]
            return np.maximum(lam[:-1],0)@lower+np.minimum(lam[:-1],0)@upper+lam[-1]*rhs+np.minimum(rest,0)@f.n-1e-7

        row=h.getNumRow();h.addRow(-hs.kHighsInf,target-const[j]+1e-8,n,ii,np.ascontiguousarray(cost[j]))
        safe=True
        for a,delta in enumerate(f.d):
            h.changeColsCost(n,ii,delta);h.run();status=h.getModelStatus()
            if status==hs.HighsModelStatus.kInfeasible:return dl,du
            if status!=hs.HighsModelStatus.kOptimal:safe=False;break
            overall_hi[a]=max(overall_hi[a],f.D[a]-dual(delta)+1e-6)
            h.changeColsCost(n,ii,-delta);h.run()
            if h.getModelStatus()!=hs.HighsModelStatus.kOptimal:safe=False;break
            overall_lo[a]=min(overall_lo[a],f.D[a]+dual(-delta)-1e-6)
        h.deleteRows(1,[row])
        if not safe:return dl,du
    if not np.isfinite(overall_lo).all() or not np.isfinite(overall_hi).all():return dl,du
    return np.maximum(dl,overall_lo),np.minimum(du,overall_hi)

