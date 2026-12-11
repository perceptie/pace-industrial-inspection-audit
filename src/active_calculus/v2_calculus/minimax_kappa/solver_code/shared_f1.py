import numpy as np,time
def common_bounds(y,aa,bb,s,B,direction=1,maxnodes=1,cutoff=None):
    """Certified minimum over at most B deletions. Bounded DFS with per-node common-world lower bound."""
    h=np.r_[aa,bb];weights=np.r_[np.ones(len(aa)),-np.ones(len(bb))]*direction/len(aa)
    dt=h*y;dd=y+h
    T=dt.sum(1);D=dd.sum(1)
    g,count=np.unique(np.r_[y[None],dt,dd][:,s].T,axis=0,return_counts=True)
    m=len(h);labels=g[:,0];t=g[:,1:1+m].T;d=g[:,1+m:].T
    best=float(np.dot(weights,2*T/D));nodes=0
    def visit(T,D,counts,cap,P,N):
        nonlocal nodes,best
        nodes+=1;v=2*T/D;cur=weights@v;best=min(cur,best)
        if cap==0 or not counts.any():return cur
        c=counts.copy();c[(labels==1)&(P<=1)]=0;c[(labels==0)&(N<=1)]=0
        # Largest possible loss in denominator given available eligible types.
        twos=(d==2)@c;ones=(d==1)@c
        max_drop=2*np.minimum(cap,twos)+np.minimum(np.maximum(cap-twos,0),ones)
        dmin=np.maximum(1,D-max_drop)
        factor=weights[:,None]*(v[:,None]*d-2*t)
        costs=np.where(factor<0,factor/dmin[:,None],factor/D[:,None]).sum(0)
        order=np.argsort(costs);qty=np.minimum(c[order],np.maximum(0,cap-(np.cumsum(c[order])-c[order])))
        lower=cur+np.minimum(costs[order],0)@qty
        if nodes>=maxnodes or lower>=best-1e-14 or (cutoff is not None and lower>=cutoff) or not c.any():return lower
        ix=next((i for i in order if c[i]),None)
        if ix is None:return cur
        maxq=min(cap,c[ix],P-1 if labels[ix] else N-1)
        # All feasible quantities of a single signature; recursive lower bounds stay valid at node cap.
        c[ix]=0;low=np.inf
        for q in range(maxq,-1,-1):
            low=min(low,visit(T-q*t[:,ix],D-q*d[:,ix],c,cap-q,P-q*labels[ix],N-q*(1-labels[ix])))
        return min(best,low)
    lower=visit(T,D,count,B,int(y.sum()),len(y)-int(y.sum()))
    return float(lower),float(best),nodes

def sharpen(y,a,b,s,outer,inner):
    from solvers import EPS,zero_cross
    B=int(s.sum());base=outer[0,0]
    def update(k,sg,nodes,threshold):
        lower,w,vis=common_bounds(y,a,b,s,k,sg,nodes,threshold)
        row=0 if sg==1 else 1
        if sg==1:
            outer[0,:k+1]=np.maximum(outer[0,:k+1],lower);inner[0,k:]=np.minimum(inner[0,k:],w)
        else:
            outer[1,:k+1]=np.minimum(outer[1,:k+1],-lower);inner[1,k:]=np.maximum(inner[1,k:],-w)
    for k in sorted({min(B,5),min(B,10),B}):
        for sg in (1,-1):update(k,sg,1,None)
    if abs(base)<EPS:return
    sg=1 if base>0 else -1
    row=0 if sg==1 else 1
    for _ in range(12):
        lo,hi=zero_cross(sg*outer[row],sg*inner[row])
        if lo is None or lo==hi:break
        k=(lo+(B+1 if hi is None else hi)-1)//2
        previous=(lo,hi)
        update(k,sg,120,-EPS)
        if previous==tuple(zero_cross(sg*outer[row],sg*inner[row])):break

