import ctypes,json,time
from pathlib import Path
import numpy as np
from fworld import I,D,arr,ia
from prepare import read
from auc import kernel
from analyze import status
fn=ctypes.CDLL(str(Path(__file__).with_name('quad.so'))).qsearch
fn.argtypes=[I,arr,arr,D,I,I,D,ia,arr];fn.restype=None

class QWorld:
    def __init__(self,y,h,groups):
        pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        pp=[np.searchsorted(pos,g) for g in groups if len(g)>1 and y[g[0]]]
        nn=[np.searchsorted(neg,g) for g in groups if len(g)>1 and not y[g[0]]]
        v=np.array([len(g)-1 for g in pp]);w=np.array([len(g)-1 for g in nn])
        raw=np.zeros((len(pp),len(pos)));col=np.zeros((len(nn),len(neg)))
        for a,g in zip(raw,pp):a[g]=1-1/len(g)
        for a,g in zip(col,nn):a[g]=1-1/len(g)
        self.n=len(pp)+len(nn)
        self.num=(float(h.sum()),np.r_[-raw@h.sum(1),-col@h.sum(0)],self.block(raw@h@col.T))
        self.den=(float(len(pos)*len(neg)),np.r_[-v*len(neg),-w*len(pos)],self.block(v[:,None]*w))
        self.dmin=(len(pos)-v.sum())*(len(neg)-w.sum());self.base=h.mean();self.nodes=0
    def block(self,c):
        x=np.zeros((self.n,self.n));p=c.shape[0];x[:p,p:]=c;x[p:,:p]=c.T;return x
    def optimize(self,k,sign,r,nodes,stop=np.nan):
        const,lin,mat=[sign*a-r*b for a,b in zip(self.num,self.den)]
        sol=np.zeros(self.n,'i4');out=np.zeros(3);fn(self.n,np.ascontiguousarray(lin,float),np.ascontiguousarray(mat,float),const,k,nodes,stop,sol,out)
        self.nodes+=int(out[2])
        val=lambda spec:spec[0]+spec[1]@sol+.5*sol@spec[2]@sol
        return out[0],sign*val(self.num)/val(self.den)
    def interval(self,k,sg):
        hi=sg*self.base;lo=-1.
        for j in range(14):
            r=hi if j<4 else .5*(lo+hi)
            lb,sc=self.optimize(k,sg,r,1200)
            lo=max(lo,r+lb/(self.dmin if lb<0 else self.den[0]))
            hi=min(hi,sc)
            if hi-lo<1e-11:break
        assert lo<=hi+1e-10
        return min(lo,hi),hi
    def solve(self,single):
        B=self.n;rec={'baseline':self.base,'budgets':{}}
        for k in sorted({0,1,5,10,B}):
            l,a=self.interval(k,1);u,b=self.interval(k,-1)
            rec['budgets'][str(k)]=dict(outer=[l,-u],attained=[a,-b])
        if not single and abs(self.base)>1e-12:
            sg=1 if self.base>0 else -1;lo=1;hi=B+1
            while lo<hi:
                k=(lo+hi)//2
                for lim in (4000,60000):
                    bound,sc=self.optimize(k,sg,0,lim,-1e-10)
                    if sc<-1e-12:hi=k;break
                    if bound>=-1e-10:lo=k+1;break
                else:break
            status(rec,[None if z>B else z for z in (lo,hi)])
        elif not single:rec.update(status='baseline_tie',kappa=None)
        rec['nodes']=self.nodes;return rec
if __name__=='__main__':
    u,y,models,s=read('inspec');d=json.load(open('inspec_refined.json'))
    H={m:kernel(y,p)/10 for m,p in models.items()}
    for j,r in enumerate(list(d['single_models'].values())+d['pairs']):
        h=H[r['a']]-(H[r['b']] if r['b'] else 0)
        for key,groups in d['graph_components'].items():r['merge'][key]['AUROC']=QWorld(y,h,groups).solve(r['b'] is None)
        print(j,flush=True)
    Path('inspec_complete.json').write_text(json.dumps(d,separators=(',',':')))

