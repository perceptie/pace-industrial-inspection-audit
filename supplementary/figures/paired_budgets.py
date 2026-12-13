"""Exact deletion and retention budgets on the released five-seed BA panels.

This reanalysis does not use hidden asset matches. Every non-tied comparison
is oriented towards its nominal winner. Blank kappa denotes infinity.
"""
from fractions import Fraction as F
from itertools import accumulate
from bisect import bisect_right
from pathlib import Path
import csv
import json
import numpy as np
from case_frontier import data_root
from linear_budgets import solve as linear_solve


def profiles(d, eligible):
    """Class mean in units of one correct seed. A retained class is required."""
    values = sorted(map(int, d[eligible]), reverse=True)
    prefix = list(accumulate(values, initial=0))
    n, m, total = len(d), len(values), int(sum(d))
    delete = [F(total - prefix[j], n - j) for j in range(min(n, m+1))]
    locked = []
    for r in range(m+1):
        # For fixed r locks, drop j-r of the largest remaining contributions.
        # Stop at the first next value that does not exceed the current mean.
        lo, hi = r, min(m, n+r-1)
        while lo < hi:
            mid = (lo+hi)//2
            if values[mid]*(n-mid+r) > total - prefix[mid] + prefix[r]:
                lo = mid+1
            else:
                hi = mid
        locked.append(F(total - prefix[lo] + prefix[r], n - lo + r))
    if locked != sorted(locked) or locked[0] != min(delete) or locked[m] != delete[0]:
        raise ArithmeticError("Class profile failed")
    return list(accumulate(delete, min)), locked


def first_negative(a, b, weak=False):
    # Prefix minima permit a linear two-pointer search.
    j, best = len(b), None
    for i, x in enumerate(a):
        while j and (x+b[j-1] <= 0 if weak else x+b[j-1] < 0):
            j -= 1
        if j < len(b):
            best = i+j if best is None else min(best, i+j)
    return best


def solve(y, screen, diff, seeds):
    (a,u),(b,v) = [profiles(diff[y==c], screen[y==c]) for c in (0,1)]
    loss, defeat = first_negative(a,b,True), first_negative(a,b)
    options = []
    for i, gap in enumerate(u):
        j = bisect_right(v,-gap)
        if j < len(v):
            options.append((i+j, -(gap+v[j]), i, j))
    size, neg, n0, n1 = min(options)
    prior = max((x+v[size-1-i] for i,x in enumerate(u) if 0 <= size-1-i < len(v)),default=None)
    if neg >= 0 or (prior is not None and prior > 0):
        raise ArithmeticError("Sign at boundary")
    if loss is not None and size+loss > int(screen.sum())+1:
        raise ArithmeticError("Complement bound")
    return dict(kappa_le=loss, kappa=defeat, confirmations=size, normal=n0, anomalous=n1,
                unrestricted=(u[0]+v[0])/(2*seeds), floor=-neg/(2*seeds),
                previous=None if prior is None else prior/(2*seeds))


def calculate(root):
    pairs=json.loads((root/'suite_cde_calculus/expanded_modern_kappa_landscape.json').read_text())['pairs']
    cache, rows = {}, []
    for item in pairs:
        dataset,scope=item['dataset'],item['scope']
        if dataset not in cache:
            with np.load(root/f'suite_b_vision/panels/expanded/{dataset}.npz') as z:
                y=z['y']
                correct=((z['p']>=.5)==y).sum(axis=1)
                cache[dataset]=(y,dict(zip(z['models'], correct)), {s:z[s] for s in ('S1','S2','S3','all')},z['p'].shape[1])
        y,mat,masks,seeds=cache[dataset]
        a,b=item['a'],item['b']
        d=mat[a]-mat[b]
        nominal=sum(F(int(sum(d[y==c])),int(sum(y==c))) for c in (0,1))/(2*seeds)
        saved=item['metrics']['BA']
        if nominal != F(saved['nominal']):
            raise ArithmeticError((dataset,scope,a,b,nominal,saved))
        if not nominal:
            if saved['kappa']!='tie':
                raise ArithmeticError("Nominal tie")
            continue
        if nominal<0:
            d,a,b=-d,b,a
        result=linear_solve(y,masks[scope],d,seeds)
        reference=solve(y,masks[scope],d,seeds)
        if result!=reference:
            raise ArithmeticError(("Linear scan versus binary search",dataset,scope,a,b,result,reference))
        lower=F(saved['lower']) if nominal>0 else -F(saved['upper'])
        if (result['kappa'],result['kappa_le'],result['unrestricted']) != (
                saved['kappa'],saved['first_loss_of_strict_order'],lower):
            raise ArithmeticError((dataset,scope,a,b,saved,result))
        def separate(v):
            values = []
            for c in (0,1):
                sel=y==c
                n,total=int(sel.sum()),int(v[sel].sum())
                desc=sorted(map(int,v[sel & masks[scope]]),reverse=True)
                values.append(min(F(total-z,n-j) for j,z in enumerate(accumulate(desc,initial=0)) if j<n))
            return sum(values)/(2*seeds)
        independent=separate(mat[a])+separate(-mat[b])
        if independent>lower:
            raise ArithmeticError("Independent masks must give a lower bound")
        rows.append(dict(dataset=dataset,scope=scope,candidates=int(masks[scope].sum()),
                         winner=a,other=b,nominal=abs(nominal),separate=independent,**result))
    keys={(r['dataset'],r['scope'],r['winner'],r['other']) for r in rows}
    if len(pairs)!=780 or len(keys)!=len(rows) or len(rows)!=700:
        raise ArithmeticError("Incomplete expanded panel")
    return rows


if __name__=='__main__':
    results=calculate(data_root())
    with Path(__file__).with_name('paired_budgets.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=results[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print(len(results),'ordered comparisons across 12 release and scope combinations')
