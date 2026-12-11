import time,json,numpy as np
from prepare import read
from auc import kernel,one_direction
def finish():
    u,y,m,s=read('inspec');a,b=list(m)[-2:];h=kernel(y,m[a])-kernel(y,m[b]);h*=np.sign(h.sum())
    p,n=h.shape;r=np.ones(p,bool);c=np.ones(n,bool);tic=time.perf_counter()
    low=np.maximum(one_direction(h,r,c),one_direction(h.T,c,r).T)
    i,j=np.indices(low.shape);cells=np.argwhere((low<0)&(i+j<=194))
    assert cells.tolist()==[[192,2]]
    rows=h.sum(1);best=np.inf;cnt=0;win=None
    for j in range(n-1):
        v=rows[:,None]-h[:,j,None]-h[:,j+1:];bestcols=np.partition(v,p-192-1,axis=0)[:p-192].sum(0)
        k=bestcols.argmin();val=bestcols[k]
        if val<best:best=int(val);win=[j,j+1+int(k)]
        cnt+=n-1-j
    out=dict(a=a,b=b,prior=[194,195],only_surviving_class_allocation=[192,2],enumerated_column_pairs=cnt,min_signed_integer_numerator=best,scale=10,kappa=194 if best<0 else 195,seconds=time.perf_counter()-tic)
    if best<0:
        pv=np.argsort(rows-h[:,win].sum(1))[p-192:];pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        out['witness']=[u[i] for i in list(pos[pv])+list(neg[win])]
    return out
if __name__=='__main__':json.dump(finish(),open('auc_completion.json','w'))

