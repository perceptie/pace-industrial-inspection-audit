import sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'vendor'))
import highspy as hs
import numpy as np

class MILP:
    def __init__(self):
        self.lo=[];self.hi=[];self.cost=[];self.integer=[];self.rl=[];self.ru=[];self.i=[];self.a=[];self.start=[]
    def var(self,lo,hi,c=0,integer=False):
        j=len(self.lo);self.lo.append(lo);self.hi.append(hi);self.cost.append(c)
        if integer:self.integer.append(j)
        return j
    def row(self,lo,hi,pairs):
        self.rl.append(lo);self.ru.append(hi);self.start.append(len(self.i))
        for i,a in pairs:
            if a:self.i.append(i);self.a.append(float(a))
    def solve(self,sec):
        h=hs.Highs()
        for k,v in [('output_flag',False),('threads',1),('parallel','off'),('time_limit',sec),('mip_rel_gap',0.),('mip_abs_gap',0.),('random_seed',41)]:h.setOptionValue(k,v)
        n=len(self.lo);h.addCols(n,self.cost,self.lo,self.hi,0,[],[],[])
        h.changeColsIntegrality(len(self.integer),self.integer,np.ones(len(self.integer),'u1'))
        h.addRows(len(self.rl),self.rl,self.ru,len(self.a),self.start,self.i,self.a)
        h.run();return h

def kappa_auc(mat,r,c,bracket,sec):
    then=time.perf_counter();P,N=mat.shape;total=int(mat.sum())
    ir=np.flatnonzero(r);ic=np.flatnonzero(c);rows=mat.sum(1);cols=mat.sum(0)
    # Remove non-helpful deletion variables to a fixed point. Restoring such a unit
    # never increases the retained numerator, and restores a class member.
    while True:
        sub=mat[np.ix_(ir,ic)]
        ri=rows[ir]-np.minimum(sub,0).sum(1)>0
        cj=cols[ic]-np.minimum(sub,0).sum(0)>0
        if ri.all() and cj.all():break
        ir=ir[ri];ic=ic[cj]
    def groups(arr,sums):
        x,idx,inv,cnt=np.unique(np.c_[sums,arr],axis=0,return_index=True,return_inverse=True,return_counts=True)
        return idx,inv,cnt
    sub=mat[np.ix_(ir,ic)]
    ri,rgroup,rn=groups(sub,rows[ir]);ci,cgroup,cn=groups(sub.T,cols[ic])
    m=MILP()
    def bits(counts):
        vv=[]
        for cnt in counts:
            vs=[];offset=0
            while offset<cnt:
                weight=min(1<<len(vs),cnt-offset);vs.append((m.var(0,1,weight,True),weight));offset+=weight
            vv.append(vs)
        return vv
    xa=bits(rn);xb=bits(cn);xx=sum(xa,[]);zz=sum(xb,[])
    m.row(0,P-1,xx);m.row(0,N-1,zz);m.row(bracket[0],bracket[1] or P+N-2,xx+zz)
    poly=[]
    for vs,w in zip(xa,rows[ir][ri]):
        poly.extend((i,-v*w) for i,v in vs)
    for vs,w in zip(xb,cols[ic][ci]):
        poly.extend((i,-v*w) for i,v in vs)
    hsmall=sub[np.ix_(ri,ci)]
    for i,j in zip(*np.where(hsmall)):
        w=int(hsmall[i,j])
        for a,k in xa[i]:
            for b,l in xb[j]:
                z=m.var(0,1);poly.append((z,w*k*l))
                if w>0:m.row(-1,np.inf,[(z,1),(a,-1),(b,-1)])
                else:
                    m.row(-np.inf,0,[(z,1),(a,-1)]);m.row(-np.inf,0,[(z,1),(b,-1)])
    m.row(-np.inf,-1-total,poly)
    h=m.solve(sec);status=h.getModelStatus();info=h.getInfo()
    rec=dict(status=h.modelStatusToString(status),seconds=time.perf_counter()-then,rows=len(m.rl),cols=len(m.lo),nodes=info.mip_node_count)
    if status==hs.HighsModelStatus.kInfeasible:
        assert bracket[1] is None
        return [None,None],rec
    if status not in [hs.HighsModelStatus.kOptimal,hs.HighsModelStatus.kTimeLimit]:return bracket,rec
    lb=bracket[0]; hi=bracket[1]
    if np.isfinite(info.mip_dual_bound):lb=max(lb,int(np.ceil(info.mip_dual_bound-1e-7)))
    solution=h.getSolution()
    if solution.value_valid:
        val=np.array(solution.col_value);counts=lambda vs:np.array([round(sum(val[i]*v for i,v in block)) for block in vs],int)
        x,y=counts(xa),counts(xb);k=int(x.sum()+y.sum())
        if total-rows[ir][ri]@x-cols[ic][ci]@y+x@hsmall@y<=-1 and x.sum()<P and y.sum()<N:
            hi=k if hi is None else min(hi,k)
    assert hi is None or lb<=hi,(lb,hi,rec)
    return [lb,hi],rec

