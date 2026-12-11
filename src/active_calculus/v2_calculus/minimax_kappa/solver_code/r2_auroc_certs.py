"""Prove first strict AUROC reversals on a shared deletion mask using integer arithmetic."""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'r2_auroc_recertification.json'
SCOPES = ('S1', 'S2', 'S3', 'all')


def pair_kernel(y, scores):
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    result = np.zeros((pos.shape[1], neg.shape[1]), dtype=np.int16)
    assert len(scores) == 5
    for a, b in zip(pos, neg):
        result += 2 * (a[:, None] > b) + (a[:, None] == b)
    return result


def prefix(v):
    return np.r_[np.int64(0), np.cumsum(np.sort(v)[::-1], dtype=np.int64)]


def directional(h, r, c, cap):
    # For each surviving column allow its own best i deleted rows. The second
    # bound charges the best original rows and upper bounds each deleted column.
    i_max = min(len(r), len(h)-1, cap)
    j_max = min(len(c), h.shape[1]-1, cap)
    remaining = h.sum(0)
    top_rows = np.sort(h[r], axis=0)[::-1]
    orig = int(remaining.sum())
    big = prefix(h.sum(1)[r])
    small = np.sort(h[np.ix_(r,c)], axis=0)
    upper = remaining[c].copy()
    out = np.empty((i_max+1,j_max+1), dtype=np.int64)
    for i in range(i_max+1):
        if i:
            remaining -= top_rows[i-1]
            upper -= small[i-1]
        out[i] = np.maximum(remaining.sum() - prefix(remaining[c])[:j_max+1],
                            orig-big[i] - prefix(upper)[:j_max+1])
    return out


def outer(h, r, c, cap):
    return np.maximum(directional(h,r,c,cap), directional(h.T,c,r,cap).T)


def best_ids(values, ids, n):
    return ids[np.argsort(-values[ids],kind='stable')[:n]]


def witness(h, r, c, i, j):
    # Alternating exact class best responses propose a world; only its directly
    # recomputed integer numerator can establish attainability.
    for mat, left, right, n, m, flip in [(h,r,c,i,j,False),(h.T,c,r,j,i,True)]:
        a = best_ids(mat.sum(1),left,n)
        total = int(mat.sum())
        while True:
            cols = mat.sum(0)-mat[a].sum(0)
            b = best_ids(cols,right,m)
            rows = mat.sum(1)-mat[:,b].sum(1)
            a = best_ids(rows,left,n)
            value = int(rows.sum()-rows[a].sum())
            if value < 0:
                return (b,a) if flip else (a,b)
            if value >= total:
                break
            total = value
    return None


def tighten(mat, candidates, need, other, other_need, sums):
    # Every optimum selects the highest row sums on the surviving columns.
    # Integer row identifiers give a consistent tie rule. Choose the optimum
    # that, among ties, lexicographically prefers smaller row and column IDs.
    if need == 0:
        return candidates[:0], candidates[:0]
    if need == len(candidates):
        return candidates, candidates[:0]
    cross = np.sort(mat[np.ix_(candidates,other)], axis=1)
    base = sums[candidates]
    low = base - (cross[:,-other_need:].sum(1) if other_need else 0)
    high = base - cross[:,:other_need].sum(1)
    factor = len(mat)+1
    low = low*factor-candidates
    high = high*factor-candidates
    take = low > np.partition(high,-need-1)[-need-1]
    viable = high >= np.partition(low,-need)[-need]
    return candidates[take], candidates[viable & ~take]


def allocation(h, r, c, i, j):
    """Exact search at one unresolved class allocation. Branch on retain/delete."""
    nodes = 0
    def visit(r,c,i,j,dr,dc):
        nonlocal nodes
        nodes += 1
        while True:
            rows = h.sum(1)-h[:,dc].sum(1)
            cols = h.sum(0)-h[dr].sum(0)
            ar, rr = tighten(h,r,i,c,j,rows)
            ac, cc = tighten(h.T,c,j,r,i,cols)
            if len(rr)==len(r) and len(cc)==len(c):
                break
            dr=np.r_[dr,ar]; dc=np.r_[dc,ac]
            i-=len(ar); j-=len(ac); r,c=rr,cc
        if not len(r) and not len(c):
            num = int(rows.sum()-rows[dr].sum())
            return num,dr,dc
        # Branch the smaller side. A one-sided problem is solved by tighten.
        if len(r) and (not len(c) or len(r)<=len(c)):
            q=r[0];v=visit(r[1:],c,i-1,j,np.r_[dr,q],dc)
            if v[0]<0: return v
            w=visit(r[1:],c,i,j,dr,dc)
        else:
            q=c[0];v=visit(r,c[1:],i,j-1,dr,np.r_[dc,q])
            if v[0]<0: return v
            w=visit(r,c[1:],i,j,dr,dc)
        return v if v[0]<=w[0] else w
    result=visit(r,c,i,j,r[:0],c[:0])
    return *result,nodes


def certify(h, mask, y, cap, saved=None):
    r,c=[np.flatnonzero(mask[y==v]) for v in (1,0)]
    bounds=outer(h,r,c,cap)
    ii,jj=np.indices(bounds.shape)
    suspicious=np.argwhere((bounds<0)&(ii+jj<=cap))
    checks=[]; reversal=None
    for i,j in sorted(suspicious.tolist(),key=lambda t:(sum(t),t)):
        if saved is None:
            w=witness(h,r,c,i,j)
            if w is not None:
                reversal=w
                break
        v,a,b,nodes=allocation(h,r,c,i,j)
        if v<0:
            assert saved is None, ('false exclusion',i,j,v)
            reversal=(a,b)
            break
        checks.append([i,j,v,nodes])
    deleted=None
    if reversal is not None:
        a,b=reversal
        deleted=sorted(np.r_[np.flatnonzero(y==1)[a],np.flatnonzero(y==0)[b]].tolist())
    budget=cap if deleted is None else len(deleted)-1
    valid=(ii+jj<=budget)
    # Replace only the negative outer cells at the stated exclusion budget.
    checks=[x for x in checks if x[0]+x[1]<=budget]
    for i,j,value,_ in checks:bounds[i,j]=value
    minimum=int(bounds[valid].min())
    assert minimum>=0
    proof=dict(budget=budget,integer_lower_bound=minimum,
               method='class-quota outer bound' + (' plus exact quota enumeration' if checks else ''),
               enumerated_allocations=checks)
    return deleted,proof


def score_mask(h,y,mask,deleted):
    assert all(type(i) is int and 0<=i<len(y) for i in deleted)
    assert sorted(set(deleted))==deleted and np.all(mask[deleted])
    keep=np.ones(len(y),bool);keep[deleted]=False
    p,n=keep[y==1],keep[y==0]
    assert p.any() and n.any()
    return int(h[np.ix_(p,n)].sum())


def scan(build=False):
    d=np.load(ROOT/'inspec.npz'); y=d['y']; names=d['models'].tolist()
    kernels=[pair_kernel(y,p) for p in d['p']]
    cells=[] if build else json.loads(ARCHIVE.read_bytes())['cells']
    saved={(x['a'],x['b'],x['scope']):x for x in cells}
    assert len(cells)==len(saved)
    rows={}
    for a,b in itertools.combinations(range(len(names)),2):
        if names[a].split(' / ')[0]==names[b].split(' / ')[0]:continue
        base=kernels[a]-kernels[b]; nominal=int(base.sum()); assert nominal
        h=base*int(np.sign(nominal))
        for scope in SCOPES:
            key=names[a],names[b],scope; mask=d[scope];start=perf_counter()
            if build:
                deleted,proof=certify(h,mask,y,int(mask.sum()))
            else:
                record=saved[key];deleted=record['deleted']
                cap=int(mask.sum()) if deleted is None else len(deleted)-1
                _,proof=certify(h,mask,y,cap,record)
                assert proof==record['exclusion'],key
            num=None if deleted is None else score_mask(h,y,mask,deleted)
            assert num is None or num<=-1
            k=None if deleted is None else len(deleted)
            status='certified_no_strict_reversal' if k is None else 'exact_finite'
            record=dict(a=key[0],b=key[1],scope=scope,nominal_numerator=nominal,
                        kappa=[k,k],status=status,deleted=deleted,oriented_witness_numerator=num,
                        exclusion=proof)
            if build:record['seconds']=round(perf_counter()-start,6)
            else:
                assert np.isfinite(saved[key]['seconds']) and saved[key]['seconds']>=0
                assert saved[key]==dict(record,seconds=saved[key]['seconds']),key
            rows[key]=record
    assert len(rows)==172 and (build or len(saved)==len(rows))
    return rows


@lru_cache(maxsize=1)
def verified():
    return scan()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    data=scan(args.build)
    if args.build and args.output:
        args.output.write_text(json.dumps(dict(indexing='Deleted zero-based inspec.npz unit indices. Numerators are oriented by the full-data sign.',cells=list(data.values())),separators=(',',':')))
    if args.build and not args.output:
        check=verified()
        for k,r in data.items():
            assert {a:b for a,b in r.items() if a!='seconds'}==check[k]
    print('PASS AUROC:',len(data),'cells,',sum(r['deleted'] is not None for r in data.values()),'strict reversal witnesses',flush=True)
