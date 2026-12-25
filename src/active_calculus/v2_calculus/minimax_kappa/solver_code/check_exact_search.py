"""Cross-check native rational thresholds, optional boxes and affine bounds by enumeration."""
import ctypes,itertools,sys
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from recertify_f1 import gap,library
from exact_anchor import search
from objective_margins import calculate

def main(so,oracle):
    rng=np.random.default_rng(12291);lib=library(Path(so));linear=ctypes.CDLL(str(oracle))
    evaluated=0
    for trial in range(12):
        y=np.r_[np.ones(5,int),np.zeros(6,int)]
        A,B=rng.integers(0,2,(2,5,len(y)));s=np.ones(len(y),bool);s[[0,5]]=False
        if trial%2==0:s[[1,6,7]]=False
        if gap(y,A,B)<0:A,B=B,A
        indices=np.flatnonzero(s)
        worlds=[(gap(y,A,B,ids),ids) for k in range(len(indices)+1) for ids in itertools.combinations(indices,k)]
        evaluated+=len(worlds)
        true=min(q for q,_ in worlds);row=dict(status='certified_no_strict_reversal',a='A',b='B',exact_nominal=str(gap(y,A,B)),scope='S',after=[None,None])
        data=dict(y=y,models=np.array(['A','B']),p=np.stack([A,B]),S=s)
        result=calculate(row,data,linear,500,lib);assert Q(result['exact_minimum'])==true
        k=2+trial%3;true=min(q for q,w in worlds if len(w)<=k)
        for threshold,expected in [(true,True),(true+Q(1,10**9),False)]:
            v,w,_,_=search(linear,y,A,B,s,k,1000,threshold)
            assert v is expected and (w is None or gap(y,A,B,w)<threshold)
    from r1_intervals import model,Pair
    from merge_enclosures import Bounds
    group_worlds=0
    for trial in range(8):
        y=np.repeat([0,1],6);p=rng.random((2,5,len(y)))
        pair=Pair(y,model(p[0],y),model(p[1],y))
        groups=[[0,1],[2,3],[4,5],[6,7,8],[9,10],[11]];opt=Bounds(pair,groups,lib)
        for k in (1,2,5):
            worlds=[pair.weighted([groups[i] for i in choice]) for count in range(k+1)
                    for choice in itertools.combinations(range(5),count)]
            group_worlds+=len(worlds)
            for metric in ('F1','AUROC'):
                sides=[(Q(-1),pair.nom[metric],[]),(Q(1),pair.nom[metric],[])]
                opt.tighten(metric,k,sides,[.123,-.234],16)
                lo=sides[0][0];hi=sides[1][0]
                assert all(lo<=w[metric]<=hi for w in worlds)
                for _,att,chosen in sides:assert att==pair.weighted([groups[i] for i in chosen])[metric]
    print(f'PASS certified component enclosures against {group_worlds} explicit worlds')
    print(f'PASS exact native and affine search against {evaluated:,} shared worlds and 24 strict-threshold tests')
if __name__=='__main__':main(*sys.argv[1:])

