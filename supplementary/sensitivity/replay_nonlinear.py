"""Test nonlinear bounds on the expanded panels, using only a supplied local repository.
Run without Python optimization. --f1 builds the bundled C++ routines in
a temporary directory. Native replays require NumPy, highspy and a C++ compiler.
"""
import argparse
import ctypes
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def require(ok, label):
    if not ok:
        raise ValueError(label)


def inspect_f1(y, a, b, mask, fields):
    def score(bits, keep):
        label = y[keep]
        q = bits[:,keep]
        require(0 < label.sum() < len(label), "empty class")
        return sum(F(2*int(tp), int(dc)) for tp, dc in
                   zip(q @ label, q.sum(1)+label.sum())) / len(bits)
    keep = np.ones_like(y,dtype=bool)
    gap = score(a,keep)-score(b,keep)
    k = fields["kappa"]
    proof = fields["proof"]
    require(gap==F(proof["exact_nominal"]) and (k=="tie")== (gap==0), "F1 sign")
    if k == "tie":
        require(not proof.get("unresolved_allocations"),"tie")
        return 0
    if k is not None:
        deleted=proof["witness_deleted"]
        require(len(set(deleted))==len(deleted)==k and min(deleted)>=0 and mask[deleted].all(),"F1 witness")
        keep[deleted]=False
        require((score(a,keep)-score(b,keep))*gap<0,"F1 strict reversal")
    return 1 if gap>0 else -1


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    cli.add_argument("--auroc",action="store_true",help="Recalculate the four bounds and enumerate remaining quotas")
    cli.add_argument("--f1",choices=("flagged","all"),help="Replay flagged cases by affine proof and optionally the rest by seed matching")
    cli.add_argument("--cxx",default="c++")
    args=cli.parse_args()
    require(__debug__,"Do not disable solver assertions")
    root=args.repository.resolve()
    source=root/"src/active_calculus/v2_calculus/minimax_kappa/solver_code"
    sys.path.insert(0,str(source))
    import r2_auroc_certs as au
    results=root/"results"
    pairs=json.loads((results/"suite_cde_calculus/expanded_modern_kappa_landscape.json").read_bytes())["pairs"]
    @lru_cache(None)
    def panel(ds):
        with np.load(results/"suite_b_vision/panels/expanded"/(ds+".npz"),allow_pickle=False) as z:
            return dict(z)
    @lru_cache(None)
    def kernel(ds,col):
        z=panel(ds)
        return au.pair_kernel(z["y"],z["p"][col])
    counts=Counter()
    evidence=[]
    with tempfile.TemporaryDirectory(prefix="rank-calculus-") as d:
        if args.f1:
            from exact_anchor import search
            from recertify_f1 import library,certify
            lib=Path(d)/"oracle.so"
            subprocess.run([args.cxx,"-O3","-std=c++17","-fPIC","-shared",str(source/"oracle.cpp"),"-o",str(lib)],check=True)
            oracle=ctypes.CDLL(str(lib))
            if args.f1=="all":
                cpp=Path(d)/"signcell.so"
                subprocess.run([args.cxx,"-O3","-std=c++20","-fPIC","-shared",str(source/"signcell.cpp"),"-o",str(cpp)],check=True)
                grid=library(cpp)
        for number,row in enumerate(pairs):
            ds=row["dataset"]
            z=panel(ds)
            y=z["y"].astype(int)
            s=z[row["scope"]].astype(bool)
            i,j=(z["models"].tolist().index(row[k]) for k in ("a","b"))
            a,b=(z["p"][[i,j]]>=.5).astype(int)
            metrics=row["metrics"]
            record={"pair":number,"dataset":ds,"columns":[i,j],"scope":row["scope"]}
            fv=metrics["F1"]
            sign=inspect_f1(y,a,b,s,fv)
            k=fv["kappa"]
            f=fv["proof"]
            if not sign:
                counts["F1_nominal_tie"]+=1
            else:
                budget=int(s.sum()) if k is None else k-1
                counts["F1_finite" if k is not None else "F1_no_loss"]+=1
                pending=f.get("unresolved_allocations",[])
                flag=bool(pending or f.get("nodes",0)>40000)
                extra=f.get("affine_exclusion_replay")
                require(flag==(extra is not None),"audit trigger")
                if flag:
                    require(extra["status"] is True and extra["budget"]==budget and
                            (k is not None)==extra["witness_verified"],"stored affine audit")
                    counts["F1_budget_rechecks"]+=1
                    counts["F1_initial_cases"]+=int(bool(pending))
                    counts["F1_initial_quotas"]+=len(pending)
                    record["initial_quotas"]=len(pending)
                if args.f1 and flag:
                    x,w=(a,b) if sign>0 else (b,a)
                    limit=extra["limit"]
                    for cap in [limit, max(10000,limit*4), 50000]:
                        passed,loss,nodes,_=search(oracle,y,x,w,s,budget,cap)
                        if passed is not None:
                            break
                    require(passed is True and loss is None, (record,budget,nodes,loss))
                    record["affine"]={"budget":budget,"nodes":nodes,"nonnegative":True}
                    counts["F1_replayed"]+=1
                elif args.f1=="all":
                    if not s.any():
                        require(k is None and budget==0,"no eligible exclusions")
                        record["grid"]={"budget":0,"nodes":0,"nonnegative":True}
                    else:
                        # Establish nonnegativity through k-1, or over the whole
                        # range. The reported loss at k was checked independently.
                        native=certify(grid,y,a,b,s,[0,k],node_limit=4000)
                        low,high=native["after"]
                        require(not native.get("unresolved_allocations") and
                                (high is None or high>budget) and (low is None or low>budget),
                                (record,budget,native))
                        record["grid"]={"budget":budget,"nodes":native["nodes"],"nonnegative":True}
                    counts["F1_grid_replayed"]+=1
                    counts["F1_replayed"]+=1
            av=metrics["AUROC"]
            h=kernel(ds,i)-kernel(ds,j)
            if h.sum()==0:
                require(av["kappa"]=="tie","AUROC tie")
                counts["AUROC_tie"]+=1
            else:
                if h.sum()<0:
                    h=-h
                loss=av["witness"]
                if loss is not None:
                    require(len(set(loss))==len(loss)==av["kappa"] and min(loss)>=0 and s[loss].all(),"AUROC witness")
                    keep=np.ones_like(y,dtype=bool)
                    keep[loss]=False
                    require(keep[y==1].any() and keep[y==0].any() and
                            h[keep[y==1]][:,keep[y==0]].sum()==av["witness_numerator"]<0,"AUROC reversal")
                    counts["AUROC_finite"]+=1
                proof=av["exclusion"]
                budget=int(s.sum()) if loss is None else len(loss)-1
                require(proof["integer_lower_bound"]>=0 and proof["budget"]==budget, "AUROC budget")
                quota=proof["enumerated_allocations"]
                counts["AUROC_branch" if quota else "AUROC_outer"]+=1
                counts["AUROC_quotas"]+=len(quota)
                if args.auroc:
                    deleted,actual=au.certify(h,s,y,budget,saved=True)
                    require(deleted is None and actual["integer_lower_bound"]==proof["integer_lower_bound"] and
                            [q[:3] for q in actual["enumerated_allocations"]]==[q[:3] for q in quota], "AUROC exact minima")
                    counts["AUROC_replayed"]+=1
                    record["auroc"]={"budget":budget,"quota_count":len(quota),"floor":actual["integer_lower_bound"]}
            if len(record)>4:
                evidence.append(record)
            if (number+1)%100==0:
                print(number+1,dict(counts),file=sys.stderr,flush=True)
    require(len(pairs)==780 and [counts[key] for key in ("F1_nominal_tie","F1_finite","F1_no_loss","F1_initial_cases",
            "F1_initial_quotas","F1_budget_rechecks","AUROC_finite","AUROC_outer","AUROC_branch","AUROC_quotas")]
            ==[80,159,541,25,82,62,361,647,133,13977],"nonlinear totals")
    print(json.dumps({"counts":dict(counts),"records":evidence},indent=1))

if __name__=="__main__":
    main()
