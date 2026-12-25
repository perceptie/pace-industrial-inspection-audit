import numpy as np,time
from milp import MILP,hs
def f1opt(y,aa,bb,groups,B,sign,sec,merge=False):
    """Optimize a sum of fractions with a common set of decisions; exact MILP formulation."""
    then=time.perf_counter()
    h=np.r_[aa,bb];v=np.r_[np.ones(len(aa)),-np.ones(len(bb))]*sign/len(aa)
    h,idx,inv=np.unique(h,axis=0,return_index=True,return_inverse=True);v=np.bincount(inv,weights=v)
    h=h[v!=0];v=v[v!=0]
    P=y.sum();N=len(y)-P
    T=h@y;D=h.sum(1)+P
    if merge:
        g=[g for g in groups if len(g)>1]
        t=np.stack([np.mean((h*y)[:,z],1)*(len(z)-1) for z in g],1)
        d=np.stack([np.mean((h+y)[:,z],1)*(len(z)-1) for z in g],1)
        cls=np.array([y[z[0]] for z in g])
        types,idx,inv,count=np.unique(np.r_[cls[None],t,d].T,axis=0,return_index=True,return_inverse=True,return_counts=True)
        t,d,cls=t[:,idx],d[:,idx],cls[idx]
    else:
        sigs,idx,count=np.unique(np.r_[y[None,:],h][:,groups].T,axis=0,return_index=True,return_counts=True)
        cls=sigs[:,0];pred=sigs[:,1:].T;t=pred*cls;d=pred+cls
    m=MILP();x=[m.var(0,min(B,k),integer=True) for k in count]
    m.row(0,B,[(i,1) for i in x])
    if not merge:
        for c,n in [(0,N),(1,P)]:m.row(0,n-1,[(i,1) for i,cc in zip(x,cls) if c==cc])
    def product(f,bit):
        z=m.var(0,1);m.row(-np.inf,0,[(z,1),(bit,-1)]);m.row(-np.inf,0,[(z,1),(f,-1)]);m.row(-1,np.inf,[(z,1),(bit,-1),(f,-1)])
        return z
    # Expand component-type multiplicities once when denominators have fractional decrements.
    xbits=[]
    if merge:
        for i,k in zip(x,count):
            k=min(k,B);block=[(m.var(0,1,integer=True),2**j) for j in range(int(k).bit_length())]
            m.row(0,0,[(i,-1)]+block);xbits.append(block)
    for j,weight in enumerate(v):
        f=m.var(0,1,weight);terms=[(f,D[j])]+[(i,2*val) for i,val in zip(x,t[j]) if val]
        if not merge:
            cap=min(int(d[j]@count),2*B,int(D[j])-1)
            bits=[(m.var(0,1,integer=True),2**k) for k in range(cap.bit_length())]
            m.row(0,0,bits+[(i,-a) for i,a in zip(x,d[j]) if a])
        else:bits=[(bit,mult*a) for block,a in zip(xbits,d[j]) if a for bit,mult in block]
        terms.extend((product(f,bit),-a) for bit,a in bits)
        m.row(2*T[j],2*T[j],terms)
    sol=m.solve(sec);info=sol.getInfo()
    best=float(np.sum(v*2*T/D)); lower=-1.
    if np.isfinite(info.mip_dual_bound):lower=max(-1.,info.mip_dual_bound-2e-8)
    candidate=sol.getSolution()
    if candidate.value_valid:
        z=np.rint(np.array(candidate.col_value)[x]).astype(int)
        if np.all((z>=0)&(z<=count)) and z.sum()<=B and (merge or (z[cls==1].sum()<P and z[cls==0].sum()<N)):
            best=min(best,float(np.dot(v,2*(T-t@z)/(D-d@z))))
    assert lower<=best+1e-8
    return lower,best,dict(status=sol.modelStatusToString(sol.getModelStatus()),seconds=time.perf_counter()-then,nodes=info.mip_node_count)

