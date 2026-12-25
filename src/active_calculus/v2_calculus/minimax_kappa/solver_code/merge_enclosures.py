"""Tighten coarse mass-removal bounds with certified ratio and quadratic search."""
import ctypes, math
from fractions import Fraction as Q
import numpy as np
from recertify_f1 import I,L
S=1<<30
class Bounds:
    def __init__(self,pair,groups,lib):
        self.pair=pair;self.groups=groups;self.lib=lib;self.ids=[i for i,g in enumerate(groups) if len(g)>1]
        items=[groups[i] for i in self.ids];self.n=len(items)
        size=np.array([len(g) for g in items]);rem=size-1;self.size=size;self.rem=rem
        D=math.lcm(*map(int,size));H=np.r_[pair.h,pair.z];yy=pair.y
        tp=H*yy;den=H+yy;self.T=tp.sum(1)*D;self.D=den.sum(1)*D
        self.dt=np.ascontiguousarray([tp[:,g].sum(1)*(D//len(g))*(len(g)-1) for g in items],dtype='i8')
        self.dd=np.ascontiguousarray([den[:,g].sum(1)*(D//len(g))*(len(g)-1) for g in items],dtype='i8')
        cls=np.array([yy[g[0]] for g in items]);self.cls=cls
        # Integer kernel sums for deleted rows/columns and their intersection.
        pos=np.flatnonzero(yy);neg=np.flatnonzero(1-yy);K=pair.K.astype('i8')
        idx=[np.searchsorted(pos if c else neg,g) for c,g in zip(cls,items)]
        row=K.sum(1);col=K.sum(0);self.line=np.array([(row if c else col)[v].sum() for c,v in zip(cls,idx)])
        self.block=np.zeros((self.n,self.n),'i8')
        for i in np.flatnonzero(cls):
            z=K[idx[i]].sum(0)
            for j in np.flatnonzero(1-cls):self.block[i,j]=self.block[j,i]=z[idx[j]].sum()
        self.num=int(K.sum());self.cross=cls[:,None]!=cls
        self.d0=10*pair.p*pair.n;self.dlin=-10*rem*np.where(cls,pair.n,pair.p)
        self.dmat=10*rem[:,None]*rem*self.cross
        lib.merge_f1_bound.argtypes=[ctypes.c_int,L,L,L,L,ctypes.c_int,ctypes.c_int,ctypes.c_int,I];lib.merge_f1_bound.restype=ctypes.c_longlong
        lib.merge_auc_bound.argtypes=[ctypes.c_int,L,L,ctypes.c_longlong,ctypes.c_int,ctypes.c_int,I];lib.merge_auc_bound.restype=ctypes.c_longlong
    def tighten(self,m,k,sides,legacy,limit=180):
        if not k:return
        for j,sg in enumerate((1,-1)):
            old,att,w=sides[j];lb=sg*old;best=sg*att
            choice=np.zeros(self.n,'i4')
            if m=='F1':
                lower=self.lib.merge_f1_bound(self.n,self.T,self.D,self.dt.ravel(),self.dd.ravel(),k,sg,limit,choice)
                lb=max(lb,Q(lower,5*(1<<34)))
            else:
                # A historical estimate only selects an anchor. Negative/positive
                # residuals use the minimum/maximum attainable denominator.
                anchor=math.floor(sg*legacy[j]*S)
                size=self.size;rem=self.rem
                lin=(-sg*S*self.line*rem)//size-anchor*self.dlin
                H=(sg*S*self.block*rem[:,None]*rem)//(size[:,None]*size)-anchor*self.dmat
                c=sg*S*self.num-anchor*self.d0
                lower=self.lib.merge_auc_bound(self.n,lin,H.ravel(),c,k,limit,choice)
                mass=[sum(sorted(rem[self.cls==c0],reverse=True)[:k]) for c0 in (0,1)]
                dmin=10*(self.pair.p-mass[1])*(self.pair.n-mass[0])
                lb=max(lb,Q(anchor,S)+Q(lower,int(S*(dmin if lower<0 else self.d0))))
            witness=[self.ids[i] for i in np.flatnonzero(choice)]
            actual=sg*self.pair.weighted([self.groups[i] for i in witness])[m]
            if actual<best:best,w=actual,witness
            assert lb<=best,(m,k,lb,best)
            sides[j]=sg*lb,sg*best,w

