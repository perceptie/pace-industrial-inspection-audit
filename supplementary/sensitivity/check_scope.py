"""Test changing the screen by one unit while holding the supplied favourable list fixed.

Usage from the repository root: python -B supplementary/sensitivity/check_scope.py [--repository PATH]
A unit newly admitted by the screen may be excluded along with any admissible
subset of the original free candidates. No claim is made about actual identity.
"""
from pathlib import Path
from argparse import ArgumentParser
from fractions import Fraction
from collections import Counter
from functools import lru_cache
import json
import numpy as np


def check(ok,note):
    if not ok:
        raise ValueError(note)


def extension(plan, k, y, ids, screen, votes):
    fixed=np.isin(ids,plan["proposals"])
    free=screen & ~fixed
    possible=np.where(~screen)[0]
    check(int(fixed.sum())==plan["minimum"] and np.all(screen[fixed]),"scope")
    violations={int(q):[] for q in possible}
    rows={}
    examples={}
    for i in range(k):
        for j in range(k,len(votes)):
            d=votes[i]-votes[j]
            label=f"{i+1}>{j+1}"
            @lru_cache(None)
            def minimum(cls, extra=None):
                # The adversary can keep any free term. Starting with all mandatory
                # terms, append the least terms while each lowers the retained mean.
                # When present, 'extra' is the contribution of an additionally excluded record.
                mandatory=(y==cls) & ~free
                total=int(d[mandatory].sum()) - (0 if extra is None else extra)
                n=int(mandatory.sum()) - int(extra is not None)
                check(n>0, "fixed class is empty")
                for value in sorted(map(int,d[free & (y==cls)])):
                    if value*n>=total:
                        break
                    total+=value
                    n+=1
                return Fraction(total,n),n
            base=sum(minimum(cls)[0] for cls in (0,1))/10
            check(base>0 and str(base)==str(plan["exact_floors"][label]),(label,base))
            part={}
            for q in possible:
                u=int(y[q]); delta=int(d[q])
                if (u,delta) not in part:
                    means=[minimum(cls,delta if cls==u else None) for cls in (0,1)]
                    part[u,delta]=sum(a for a,b in means)/10,[b for a,b in means]
                gap,counts=part[u,delta]
                if gap<=0:
                    violations[int(q)].append((label,gap))
                    if str(ids[q]).endswith(("-002309","-000004","-002235")):
                        examples.setdefault(str(ids[q]),{})[label]=dict(old=str(base),new=str(gap),retained=counts)
            rows[label]=sum(any(a==label for a,b in cells) for cells in violations.values())
    byclass={}
    failed=[]
    for c in (0,1):
        count=Counter()
        for q,cells in violations.items():
            if y[q]!=c:
                continue
            loss=any(gap<0 for _,gap in cells)
            key="loss" if loss else "tie_only" if cells else "still_strict"
            count[key]+=1
            if cells:
                failed.append(str(ids[q]))
        byclass[str(c)]=dict(count)
    return dict(checked=len(possible),tested_rows=len(rows),failed=len(failed),failed_by_row=rows,
                by_class=byclass,examples=examples,failed_units=sorted(failed))


def main():
    ap=ArgumentParser()
    ap.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    root=ap.parse_args().repository.resolve()
    plans=json.loads((root/"supplementary/figures/shortlist.json").read_bytes())
    with np.load(root/"results/suite_b_vision/panels/expanded/inspec.npz",allow_pickle=False) as panel:
        y=panel["y"].astype(int)
        ids=panel["units"]
        screen=panel["S3"].astype(bool)
        idx=[panel["models"].tolist().index(x) for x in plans["order"]]
        votes=((panel["p"][idx]>=.5)==y).sum(1)
        check(votes.shape==(15,810) and int(screen.sum())==383 and len(set(ids))==810, "inventory")
        result={str(k):extension(plans["top"+str(k)],k,y,ids,screen,votes) for k in (1,3)}
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
