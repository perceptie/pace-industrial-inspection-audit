import numpy as np
def domain(n,cat,lo,hi,cap,c,x,constant,target,offset):
    """Reduced-cost bounds for possible threshold crossings, union over reciprocal masks."""
    g=len(lo);r=len(c);ix=np.arange(r)
    A=np.full((r,g),-np.inf);B=np.full((r,g),np.inf);used=np.zeros((r,g),int)
    for i in range(g):
        t=cat==i
        if not np.any(t):continue
        A[:,i]=np.where(x[:,t]>0,c[:,t],-np.inf).max(1)
        B[:,i]=np.where(x[:,t]<n[t],c[:,t],np.inf).min(1)
        used[:,i]=x[:,t].sum(1)
    # Exactness of the dual bound holds for any t<=0 and arbitrary group multipliers.
    t=np.minimum(0,np.where(used<hi,B,np.inf).min(1));t=np.where(x.sum(1)<cap,0,t)
    t=np.where(np.isfinite(t),t,0)
    tg=np.minimum(B,np.maximum(A,t[:,None]));mu=tg-t[:,None]
    rc=c-tg[:,cat]
    lower=constant+offset+t*cap+(np.where(mu>=0,lo,hi)*mu).sum(1)+np.minimum(rc,0)@n
    slack=(target-lower+1e-9)[:,None]
    possible=(slack[:,0]>=0)
    if not possible.any():return None,None
    rc=rc[possible];slack=slack[possible]
    distance=np.floor(np.maximum(0,slack)/np.maximum(np.abs(rc),1e-300)+1e-7)
    L=np.where(rc<-1e-12,np.maximum(0,n-distance),0).min(0).astype('i4')
    U=np.where(rc>1e-12,np.minimum(n,distance),n).max(0).astype('i4')
    return L,U

