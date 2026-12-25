import numpy as np
from milp import MILP
from fworld import FWorld
def grid(world,B,sg,inc,width=6,sec=2.):
    # Outer MILP. McCormick envelopes for f*D, exact binary decision types.
    t,d,cnt=world.t,world.d,world.n
    m=MILP();x=[m.var(0,min(B,n),integer=True) for n in cnt]
    m.row(0,B,[(i,1) for i in x])
    for j,cap in ((0,world.N),(1,world.P)):
        m.row(0,cap,[(i,1) for i,c in zip(x,world.c) if c==j])
    for j,w in enumerate(world.w*sg):
        # For each fixed denominator interval, TP is bounded using both TP and FN+FP.
        order=np.argsort(-d[j]);q=np.minimum(cnt[order],np.maximum(0,B-(np.cumsum(cnt[order])-cnt[order])))
        low=max(1.,world.D[j]-q@d[j,order]);high=world.D[j]
        cuts=np.linspace(low,high,max(1,int(np.ceil((high-low)/width)))+1)
        bs=[];fs=[];ds=[];ts=[]
        for l,u in zip(cuts[:-1],cuts[1:]):
            z=m.var(0,1,integer=True);f=m.var(0,1,w);den=m.var(0,u);num=m.var(0,u)
            bs.append(z);fs.append(f);ds.append(den);ts.append(num)
            # Bounds on remaining TP at this denominator include the maximal amount of deleted TP.
            min_t=max(0,world.T[j]-min(B*t[j].max(initial=0),t[j]@cnt,(high-l)/2))
            max_t=world.T[j]
            a=max(0,2*min_t/u);b=min(1,2*max_t/l)
            m.row(-np.inf,0,[(f,1),(z,-b)]);m.row(0,np.inf,[(f,1),(z,-a)])
            m.row(-np.inf,0,[(den,1),(z,-u)]);m.row(0,np.inf,[(den,1),(z,-l)])
            for bound,sl,ff,ll in ((0,l,a,True),(0,u,b,True),(0,u,a,False),(0,l,b,False)):
                m.row(0 if ll else -np.inf,np.inf if ll else 0,[(num,1),(f,-sl),(den,-ff),(z,sl*ff)])
        m.row(1,1,[(z,1) for z in bs])
        m.row(world.D[j],world.D[j],[(v,1) for v in ds]+[(i,v) for i,v in zip(x,d[j]) if v])
        m.row(2*world.T[j],2*world.T[j],[(v,1) for v in ts]+[(i,2*v) for i,v in zip(x,t[j]) if v])
    h=m.solve(sec);inf=h.getInfo();best=inc;dual=-1;sol=h.getSolution()
    if np.isfinite(inf.mip_dual_bound):dual=max(dual,inf.mip_dual_bound-2e-8)
    if sol.value_valid:
        q=np.rint(np.array(sol.col_value)[x]).astype(int)
        if np.all((q>=0)&(q<=cnt)) and q.sum()<=B and q[world.c==1].sum()<=world.P and q[world.c==0].sum()<=world.N:
            best=min(best,sg*world.w@(2*(world.T-t@q)/(world.D-d@q)))
    return dual,best

