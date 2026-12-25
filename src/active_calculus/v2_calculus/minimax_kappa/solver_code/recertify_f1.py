"""Recompute five-seed deletion certificates from prediction bits, with integer outward bounds."""
import argparse, ctypes, gzip, json
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCALE=1<<45
I=ndpointer(np.int32,flags='C_CONTIGUOUS')
L=ndpointer(np.int64,flags='C_CONTIGUOUS')
def library(path):
    lib=ctypes.CDLL(str(path))
    c=ctypes.c_int
    lib.exact_grid.argtypes=[I,I,c,c,c,L];lib.exact_grid.restype=None
    lib.proofcell.argtypes=[c,I,I,I,c,c,c,I,I,L];lib.proofcell.restype=c
    lib.signcell.argtypes=[c,I,I,I,c,c,c,I];lib.signcell.restype=c
    return lib

def gap(y,A,B,deleted=()):
    keep=np.ones(len(y),bool);keep[list(deleted)]=False
    yy=y[keep];assert 0<yy.sum()<len(yy)
    def score(h):
        h=h[:,keep]
        return sum(Q(2*int(t),int(d)) for t,d in zip(h@yy,h.sum(1)+yy.sum()))/len(h)
    return score(A)-score(B)

def regression(lib):
    y=np.r_[np.ones(251,int),np.zeros(559,int)]
    A=np.zeros((5,810),int);B=A.copy()
    A[:,1]=B[:,1]=1;A[4,0]=1
    for i,(a,b) in enumerate(zip((1,2,9,10,5),(0,4,7,11,5))):
        A[i,251:795+a]=1;B[i,251:795+b]=1
    expected=Q(-256473796,292700964079087680025)
    assert gap(y,A,B)>0 and gap(y,A,B,[0])==expected
    codes=(4*y+2*A+B).astype('i4')
    t=np.stack([np.bincount(x,minlength=8) for x in codes]).astype('i4')
    nodes=np.zeros(1,'i4')
    status=lib.signcell(1,codes[:,0].copy(),np.ones(1,'i4'),t.ravel(),1,0,100,nodes)
    assert status==0
    return dict(pre=str(gap(y,A,B)),post=str(expected),kappa=1,signcell=status,nodes=int(nodes[0]))

def candidate(y,A,B,scope,k):
    # Search only for a concrete feasible witness. No sign decisions use these floats.
    ix=np.flatnonzero(scope);h=np.r_[A,B];w=np.repeat([1.,-1.],5)/5
    c,inv,counts=np.unique(np.r_[y[None,:],h][:,ix].T,axis=0,return_inverse=True,return_counts=True)
    cats=c[:,0];tp=(cats[:,None]*c[:,1:]).T;den=(cats[:,None]+c[:,1:]).T
    T=h@y;D=h.sum(1)+y.sum();P=int(y.sum())-1;N=len(y)-P-2
    x=np.zeros(len(c),int)
    def calc(x):return w@(2*(T-tp@x)/(D-den@x))
    for _ in range(k):
        t=T-tp@x;d=D-den@x
        allowed=(x<counts)&np.where(cats,cats@x<P,(1-cats)@x<N)
        if not allowed.any():break
        v=w@(2*(t[:,None]-tp)/np.maximum(1,d[:,None]-den))
        x[np.argmin(np.where(allowed,v,np.inf))]+=1
    for _ in range(100):
        v=calc(x);best=v;move=None
        for i in np.flatnonzero(x):
            x[i]-=1;t=T-tp@x;d=D-den@x
            allowed=(x<counts)&np.where(cats,cats@x<P,(1-cats)@x<N)
            vals=w@(2*(t[:,None]-tp)/np.maximum(1,d[:,None]-den))
            j=np.argmin(np.where(allowed,vals,np.inf))
            if vals[j]<best-1e-15:best=vals[j];move=i,j
            x[i]+=1
        if move is None:break
        x[move[0]]-=1;x[move[1]]+=1
    return sorted(int(i) for j,n in enumerate(x) for i in ix[inv==j][:n])

def certify(lib,y,A,B,scope,old,node_limit=40000):
    nominal=gap(y,A,B)
    if nominal==0:return dict(status='baseline_tie',after=None,exact_nominal='0',minimum_proven_margin=None)
    if nominal<0:A,B=B,A
    K=old[1] if old else None
    cap=int(scope.sum()) if K is None else K
    p=min(cap,int(y[scope].sum()),int(y.sum())-1)
    n=min(cap,int((1-y[scope]).sum()),int((1-y).sum())-1)
    if np.all((A[:,y==1]>=B[:,y==1])) and np.all((A[:,y==0]<=B[:,y==0])):
        return dict(status='certified_no_strict_reversal',after=[None,None],exact_nominal=str(nominal),
                    minimum_proven_margin='0',proof='componentwise TP and FP dominance',nodes=0)
    codes=(4*y+2*A+B).astype('i4');hist=np.stack([np.bincount(a,minlength=8) for a in codes]).astype('i4')
    ix=np.flatnonzero(scope);types,inv,cnt=np.unique(codes[:,ix].T,axis=0,return_inverse=True,return_counts=True)
    types=np.ascontiguousarray(types);cnt=cnt.astype('i4')
    @lru_cache(None)
    def grid(i,j):
        z=4*y+2*A[i]+B[j];t=np.bincount(z,minlength=8).astype('i4');s=np.bincount(z[scope],minlength=8).astype('i4')
        v=np.zeros((p+1,n+1),'i8');lib.exact_grid(t,s,p,n,cap,v.ravel());return v
    g=sum(grid(i,i) for i in range(5));cost=np.arange(p+1)[:,None]+np.arange(n+1)
    if np.any((g<0)&(cost<=cap)):
        levels={0:0}
        for i in range(5):
            nxt={}
            for mask,v in levels.items():
                for j in range(5):
                    if mask>>j&1:continue
                    kk=mask|(1<<j);vv=v+grid(i,j)
                    if kk in nxt:np.maximum(nxt[kk],vv,out=nxt[kk])
                    else:nxt[kk]=vv
            levels=nxt
        g=levels[31]
    grid.cache_clear()
    witness=None
    if K is not None:
        proposal=candidate(y,A,B,scope,K)
        if gap(y,A,B,proposal)<0:witness=proposal
    min_unresolved=None;nodes=0;checked=0
    boundcap=cap if K is None else K-1
    safe=(cost<=boundcap)&(g>=0)
    margin=int(g[safe].min()) if np.any(safe) else 5*SCALE
    unresolved=[]
    coords=np.argwhere((cost<=cap)&(g<0))
    order=sorted(coords,key=lambda v:(int(sum(v)),int(g[tuple(v)])))
    for i,j in order:
        k=int(i+j)
        if witness is not None and k>=len(witness):break
        if min_unresolved is not None and k>min_unresolved and witness is not None:break
        if nodes>node_limit*10:
            min_unresolved=k if min_unresolved is None else min(min_unresolved,k);break
        nn=np.zeros(1,'i4');v=np.zeros(len(cnt),'i4');m=np.zeros(1,'i8')
        res=lib.proofcell(len(cnt),types.ravel(),cnt,hist.ravel(),int(i),int(j),node_limit,nn,v,m)
        nodes+=int(nn[0]);checked+=1
        if res==0:
            witness=sorted(int(a) for t,q in enumerate(v) for a in ix[inv==t][:q])
            assert len(witness)==k and gap(y,A,B,witness)<0
            break
        if res==1:margin=min(margin,int(m[0]))
        else:
            assert res==-1
            if min_unresolved is None:min_unresolved=k
            unresolved.append([int(i),int(j)])
    h=None if witness is None else len(witness)
    low=min_unresolved if min_unresolved is not None else h if h is not None else (None if cap>=int(scope.sum()) else cap+1)
    if h is not None:low=h if low is None else min(h,low)
    return dict(status=('bounded' if low!=h else 'exact_finite' if h is not None else 'certified_no_strict_reversal'),
                after=[low,h],exact_nominal=str(nominal),minimum_proven_margin=str(Q(margin,5*SCALE)) if low in (None,h) and not unresolved else None,
                proof='integer seed matching grid and exact signature search',nodes=nodes,search_allocations=checked,
                unresolved_allocations=unresolved,witness_deleted=witness,
                exact_witness_margin=str(gap(y,A,B,witness)) if witness is not None else None)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--lib',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();lib=library(args.lib)
    rows=[]
    def historical(name):return json.loads(gzip.decompress((ROOT/'legacy_tables'/(name+'.gz')).read_bytes()))['historical_table']
    for ds,d in [('inspec',historical('exp_inspecsafe_kappa_landscape.json')),
                 *historical('exp_mpdd_aebad_kappa.json')['datasets'].items()]:
        data=np.load(ROOT/(ds+'.npz'));y=data['y'].astype(int);pred=dict(zip(data['models'],(data['p']>=.5).astype(int)))
        for pair in d['pairs']:
            a,b=pair['a'],pair['b']
            for s,tab in pair['exclusion'].items():
                old=tab['F1'].get('r1_original_kappa',tab['F1']['kappa'])
                result=certify(lib,y,pred[a],pred[b],data[s],old)
                rows.append(dict(dataset=ds,a=a,b=b,scope=s,before=old,**result))
            print(ds,a,b,'complete',len(rows),flush=True)
    args.output.write_text(json.dumps(dict(regression=regression(lib),rows=rows),separators=(',',':')))
if __name__=='__main__':main()

