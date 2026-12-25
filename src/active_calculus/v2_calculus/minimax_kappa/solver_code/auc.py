import numpy as np,itertools,time
def kernel(y,p):
    a=p[:,y==1];b=p[:,y==0]
    h=np.zeros((a.shape[1],b.shape[1]),np.int16)
    for x,z in zip(a,b):
        h+=2*(x[:,None]>z)+ (x[:,None]==z)
    return h

def one_direction(h,r,c):
    """Lower bound for each exact (removed row count, removed column count)."""
    P,N=h.shape
    I=min(r.sum(),P-1); J=min(c.sum(),N-1)
    # Relax columns independently: for each surviving column delete its own worst i rows.
    rowvalues=np.sort(h[r],axis=0)[::-1][:I]
    remaining=h.sum(axis=0)
    out=np.empty((I+1,J+1))
    orig_rows=h.sum(1)
    best_row=np.r_[0,np.cumsum(np.sort(orig_rows[r])[::-1][:I])]
    # Also bound total deleted columns after the row deletion.
    smallest=np.sort(h[r][:,c],axis=0)[:I];upper_cols=h[:,c].sum(axis=0)
    for i in range(I+1):
        if i:
            remaining-=rowvalues[i-1];upper_cols-=smallest[i-1]
        out[i]=np.maximum(remaining.sum()-np.r_[0,np.cumsum(np.sort(remaining[c])[::-1][:J])],
                          h.sum()-best_row[i]-np.r_[0,np.cumsum(np.sort(upper_cols)[::-1][:J])])
    return out

def greedy(h,r,c,B):
    P,N=h.shape;u=h.sum();a=h.sum(1);b=h.sum(0);r=r.copy();c=c.copy()
    vals=[u/(P*N)]
    for k in range(B):
        i=np.argmax(np.where(r,a,-1e20));j=np.argmax(np.where(c,b,-1e20))
        x=(u-a[i])/((P-1)*N) if P>1 and r.any() else np.inf
        z=(u-b[j])/(P*(N-1)) if N>1 and c.any() else np.inf
        if min(x,z)==np.inf:vals.extend([vals[-1]]*(B-k));break
        if x<=z:
            u-=a[i];r[i]=False;b-=h[i];P-=1
        else:
            u-=b[j];c[j]=False;a-=h[:,j];N-=1
        vals.append(min(x,z))
    return np.minimum.accumulate(vals)

def cert(h,r,c,scale):
    B=int(r.sum()+c.sum()); outer=[];inner=[]
    P,N=h.shape
    for sign in (1,-1):
        mat=sign*h
        low=np.maximum(one_direction(mat,r,c),one_direction(mat.T,c,r).T)
        I,J=np.indices(low.shape);low/=((P-I)*(N-J))
        low=np.maximum(low,float(mat.min()))
        t=np.full(B+1,np.inf);np.minimum.at(t,(I+J).ravel(),low.ravel())
        t=np.minimum.accumulate(t);g=greedy(mat,r,c,B)
        # Every class-only deletion optimum is attained, as is the lowest single cell for all-units.
        v=np.full(B+1,np.inf)
        v[:low.shape[0]]=low[:,0];v[:low.shape[1]]=np.minimum(v[:low.shape[1]],low[0])
        if r.all() and c.all():v[P+N-2]=mat.min()
        g=np.minimum(g,np.minimum.accumulate(v))
        outer.append(sign*t/scale);inner.append(sign*g/scale)
    return np.stack(outer),np.stack(inner)

def exact_enum_rows(h,r,c,B):
    # Exact branch over the smaller class, then optimal prefix in the other class.
    if r.sum()>c.sum():return exact_enum_rows(h.T,c,r,B)
    start=time.perf_counter(); P,N=h.shape;idx=np.flatnonzero(r);visits=0
    lo=np.inf;hi=-lo
    for k in range(min(len(idx),P-1,B)+1):
        for sub in itertools.combinations(idx,k):
            visits+=1
            sums=h.sum(0) if not k else h.sum(0)-h[np.array(sub)].sum(0)
            l=min(B-k,int(c.sum()),N-1);v=np.sort(sums[c]);den=(P-k)*(N-np.arange(l+1))
            lo=min(lo,np.min((sums.sum()-np.r_[0,np.cumsum(v[::-1][:l])])/den))
            hi=max(hi,np.max((sums.sum()-np.r_[0,np.cumsum(v[:l])])/den))
    return [float(lo),float(hi)],visits,time.perf_counter()-start

