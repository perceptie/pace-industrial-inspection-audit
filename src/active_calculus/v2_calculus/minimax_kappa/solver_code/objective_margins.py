"""Compute the attained global minimum on the excluded side of each breakdown budget."""
import argparse,ctypes,json,itertools,sys
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from recertify_f1 import ROOT,candidate,gap,I
from exact_anchor import search
sys.path.insert(0,str(ROOT.parent/'margin_repair/study4'))
from allocation_minimum import optimize

def calculate(r,data,lib,limit,optional):
    y=data['y'].astype(int);p=(data['p']>=.5).astype(int);names=data['models'].tolist()
    A,B=[p[names.index(r[k])] for k in ('a','b')];s=data[r['scope']]
    if Q(r['exact_nominal'])<0:A,B=B,A
    if r['status']=='baseline_tie':
        return dict(status='undefined_for_tied_nominal',exact_minimum=None)
    h=r['after'][1];k=h-1 if h is not None else int(s.sum())
    if k==0:
        return dict(status='exact',budget=k,exact_minimum=str(gap(y,A,B)),deleted=[],nodes=1,proof='single nominal world')
    if h is None and .6<s.mean()<1 and all(len(np.unique(arm,axis=0))==5 for arm in (A,B)):
        v,w,n=optimize(optional,y,A,B,s)
        if v is not None:return dict(status='exact',budget=k,exact_minimum=str(v),deleted=w,nodes=n,proof='all class allocations with exact rational target')
    if h is None and all(np.any((y==c)&~s) for c in (0,1)):
        h=np.r_[A,B];indices=np.flatnonzero(s)
        sig,inv,cnt=np.unique(np.r_[y[None,:],h][:,indices].T,axis=0,return_inverse=True,return_counts=True)
        t=(h[:,~s]*y[~s]).sum(1).astype('i4');e=(h[:,~s]!=y[~s]).sum(1).astype('i4')
        keep=np.zeros(len(cnt),'i4');fn=optional.exact_optional
        fn.argtypes=[ctypes.c_int,I,I,I,I,I];fn.restype=ctypes.c_longlong
        n=fn(len(cnt),np.ascontiguousarray(sig,dtype='i4').ravel(),cnt.astype('i4'),t,e,keep)
        w=sorted(int(i) for j,v in enumerate(keep) for i in indices[inv==j][v:]);v=gap(y,A,B,w)
        return dict(status='exact',budget=k,exact_minimum=str(v),deleted=w,nodes=n,proof='unlimited optional signature box')
    if h is None:
        # For the unrestricted external dominant pairs, either the oriented
        # difference is identically one, or a positive/negative two-unit
        # world attains the universal zero bound.
        if np.all(A==y) and not B.any():
            return dict(status='exact',budget=k,exact_minimum='1',deleted=[],nodes=1,proof='perfect versus all-negative predictions')
        hard=np.r_[A,B]
        pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        ix=[ix[np.unique(hard[:,ix].T,axis=0,return_index=True)[1]] for ix in (pos,neg)]
        for i,j in itertools.product(*ix):
            w=sorted(set(range(len(y)))-{int(i),int(j)})
            if gap(y,A,B,w)==0 and Q(r['minimum_proven_margin'])==0:
                return dict(status='exact',budget=k,exact_minimum='0',deleted=w,nodes=1,proof='matching exact zero world and dominance')
    w=candidate(y,A,B,s,k);v=gap(y,A,B,w);calls=[]
    for _ in range(20):
        result,other,n,_=search(lib,y,A,B,s,k,limit,v);calls.append(n)
        if result is True:return dict(status='exact',budget=k,exact_minimum=str(v),deleted=w,nodes=sum(calls),proof='integer affine exclusion at attained threshold')
        if result is None:break
        v1=gap(y,A,B,other);assert 0<=v1<v;v,w=v1,other
    return dict(status='enclosure',budget=k,lower=r['minimum_proven_margin'],upper=str(v),deleted=w,nodes=sum(calls))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--lib',required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--oracle',required=True);ap.add_argument('--limit',type=int,default=350)
    args=ap.parse_args();data=np.load(ROOT/(args.dataset+'.npz'));lib=ctypes.CDLL(args.oracle);out=[]
    for r in json.loads(args.input.read_bytes())['rows']:
        if r['dataset']!=args.dataset:continue
        cached=args.output.parent/'ae_min_cells'/('%s_%s_%s.json'%(r['a'].replace('/','-'),r['b'].replace('/','-'),r['scope']))
        v=json.loads(cached.read_bytes())['minimum'] if args.dataset=='AeBAD' and cached.exists() else calculate(r,data,lib,args.limit,ctypes.CDLL(args.lib))
        out.append(dict(a=r['a'],b=r['b'],scope=r['scope'],minimum=v))
        args.output.write_text(json.dumps(out,separators=(',',':')))
        if v['status']=='enclosure':print('enclosure',r['a'],r['b'],r['scope'],v['upper'],flush=True)

