import ctypes
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
I=ctypes.c_int;D=ctypes.c_double;arr=ndpointer(np.float64,flags='C_CONTIGUOUS');ia=ndpointer(np.int32,flags='C_CONTIGUOUS')
fn=ctypes.CDLL(str(Path(__file__).with_name('fraction_search.so'))).fraction_search
fn.argtypes=[I,I,arr,arr,arr,arr,arr,ia,ia,I,I,I,I,I,D,D,arr];fn.restype=None

class FWorld:
    def __init__(self,y,aa,bb,scope,merge):
        self.merge=merge;h=np.r_[aa,bb];ww=np.repeat([1.,-1.],len(aa))/len(aa)
        h,inv=np.unique(h,axis=0,return_inverse=True);w=np.bincount(inv,weights=ww);h=h[w!=0];self.w=w[w!=0]
        self.T=(h@y).astype(float);self.D=(h.sum(1)+y.sum()).astype(float)
        if merge:
            groups=[z for z in scope if len(z)>1];c=np.array([y[z[0]] for z in groups])
            t=np.stack([(len(z)-1)*(h[:,z]*y[z]).mean(1) for z in groups],1)
            d=np.stack([(len(z)-1)*(h[:,z]+y[z]).mean(1) for z in groups],1)
            self.P=self.N=len(groups)
        else:
            c=y[scope];t=(h*y)[:,scope];d=(h+y)[:,scope]
            self.P=int(y.sum())-1;self.N=len(y)-self.P-2
        types,idx,count=np.unique(np.r_[c[None,:],t,d].T,axis=0,return_index=True,return_counts=True)
        self.t=np.ascontiguousarray(t[:,idx],float);self.d=np.ascontiguousarray(d[:,idx],float);self.c=c[idx].astype('i4');self.n=count.astype('i4')
        self.base=float(self.w@(2*self.T/self.D));self.B=int(count.sum())
    def search(self,k,sg,inc,nodes,targ=np.nan):
        out=np.zeros(3);fn(len(self.w),len(self.n),self.T,self.D,self.t,self.d,sg*self.w,self.n,self.c,k,self.P,self.N,nodes,int(not self.merge),inc,targ,out)
        return out
    def greedy(self,sign):
        t=self.T.copy();d=self.D.copy();n=self.n.copy();p=self.P;ng=self.N
        curves=[sign*self.base]
        for i in range(self.B):
            ok=(n>0)&np.where(self.c,p>0,ng>0)
            if not ok.any():curves.extend([curves[-1]]*(self.B-i));break
            v=sign*self.w@(2*(t[:,None]-self.t)/np.maximum(d[:,None]-self.d,1))
            j=np.argmin(np.where(ok,v,np.inf));n[j]-=1;t-=self.t[:,j];d-=self.d[:,j];p-=self.c[j];ng-=1-self.c[j];curves.append(v[j])
        return np.minimum.accumulate(curves)

def tighten(world,kappa,prior,merge=False,node_budget=20000):
    from solvers import result
    from analyze import status
    B=world.B;base=world.base
    outer=[];inner=[];work=0
    for s in (1,-1):
        att=world.greedy(s);lo=np.full(B+1,-1.);lo[0]=s*base
        for key,v in prior.items():
            k=int(key);i=0 if s==1 else 1
            lo[:k+1]=np.maximum(lo[:k+1],s*v['outer'][i]);att[k:]=np.minimum(att[k:],s*v['attained'][i])
        if merge:
            for k in range(1,B+1):
                bound,best,nodes=world.search(k,s,att[k],1)
                work+=nodes;lo[:k+1]=np.maximum(lo[:k+1],bound)
        for k in sorted({min(B,5),min(B,10),B}):
            if att[k]-lo[k]>1e-10:
                bound,best,nodes=world.search(k,s,att[k],min(2000,node_budget))
                work+=nodes;lo[:k+1]=np.maximum(lo[:k+1],bound);att[k:]=np.minimum(att[k:],best)
        outer.append(s*lo);inner.append(s*att)
    oo=np.array(outer);ii=np.array(inner);r=result(oo,ii)
    if abs(base)>1e-12 and kappa!=[None,None]:
        k=r['kappa']
        if kappa and kappa[0] is not None:
            k[0]=max(k[0] or B+1,kappa[0]);k[1]=min(v for v in (k[1],kappa[1],B+1) if v is not None)
            k=[None if x>B else x for x in k]
        sg=1 if base>0 else -1;row=0 if sg==1 else 1
        while k[0] is not None and k[0]!=k[1]:
            mid=(k[0]+(k[1] or B+1)-1)//2
            bound,best,nodes=world.search(mid,sg,sg*ii[row,mid],node_budget,-1e-12)
            work+=nodes
            if best < -1e-12:k[1]=mid
            elif bound>=-1e-12:k[0]=mid+1 if mid<B else None
            else:break
        status(r,k)
    elif kappa==[None,None] and abs(base)>1e-12:status(r,kappa)
    r['nodes']=int(work)
    return r

