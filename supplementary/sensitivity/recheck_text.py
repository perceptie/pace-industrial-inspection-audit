"""Recalculate the manuscript's sensitivity checks from a local PACE checkout.

Requires Python 3.10+ and NumPy. No network, model execution or file writes.
From the repository root: python -B supplementary/sensitivity/recheck_text.py --repository PATH
"""
from __future__ import annotations
from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from statistics import mean
from collections import Counter
import json
import gzip
import numpy as np

def require(condition, what):
    if not condition:
        raise ValueError(what)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def minmean(contributions, free):
    """Minimize the retained mean. At least one entry is fixed here."""
    f = sorted(map(int, contributions[free]), reverse=True)
    c, n = int(contributions.sum()), len(contributions)
    require(n > len(f), "class needs a fixed record")
    best, count = c, n
    for v in f:
        c -= v
        n -= 1
        if c*count < best*n:
            best, count = c, n
    return Q(best,count)

def comparisons(votes, y, free, k):
    def lower(d):
        return sum(minmean(d[y==g], free[y==g]) for g in (0,1))/10
    rows = [(i,j) for i in range(k) for j in range(k,15)]
    shared = {f"{i+1}>{j+1}": lower(votes[i]-votes[j]) for i,j in rows}
    marginal = {f"{i+1}>{j+1}": lower(votes[i])+lower(-votes[j]) for i,j in rows}
    require(all(shared[r] >= marginal[r] for r in shared), "relaxed lower bound")
    return dict(comparisons=len(shared),strict_common=sum(x>0 for x in shared.values()),
                strict_separate=sum(x>0 for x in marginal.values()),
                worst=str(min(shared.values())),floors={r:[str(shared[r]),str(marginal[r])] for r in shared})

def rankings(z, plans):
    y = z["y"].astype(int)
    n0,n1 = np.bincount(y).tolist()
    s = z["S3"].astype(bool)
    names = list(z["models"])
    units = z["units"]
    rgb = [j for j,name in enumerate(names) if not name.startswith("Leaked-Meta")]
    v = ((z["p"][rgb]>=.5)==y).sum(axis=1).astype(np.int64)
    sums = [v[:,y==g].sum(axis=1) for g in (0,1)]
    nominal = n1*sums[0]+n0*sums[1]
    order = np.argsort(-nominal)
    require([names[rgb[i]] for i in order]==plans["order"] and len(set(nominal))==15,"strict RGB order")
    v = v[order]
    require((n0,n1,int(s.sum()),v.shape)==(559,251,383,(15,810)), "RGB panel")
    result = {}
    for label,k in (("top1",1),("top3",3)):
        locked = np.isin(units,plans[label]["proposals"])
        require(not (locked & ~s).any() and int(locked.sum())==plans[label]["minimum"],label)
        comp = comparisons(v,y,s & ~locked,k)
        require({i:r[0] for i,r in comp["floors"].items()}==plans[label]["exact_floors"],"joint floors")
        result[label]=comp
    # Take out each unflagged record alone. All other records remain present.
    fail, tie, single = [], [], {}
    for i in np.flatnonzero(~s):
        totals = [v[:,y==g].sum(axis=1) - (v[:,i] if y[i]==g else 0) for g in (0,1)]
        a,b = n0-int(y[i]==0), n1-int(y[i]==1)
        q = b*totals[0]+a*totals[1]
        margin = int(q[:3].min() - q[3:].max())
        if margin<0: fail.append(str(units[i]))
        if margin==0: tie.append(str(units[i]))
        if units[i].endswith("-002235"):
            single = dict(unit=str(units[i]),order=(np.argsort(-q)[:3]+1).tolist(),
                          gap_2_4=str(Q(int(q[1]-q[3]),10*a*b)))
    result["out_of_screen"] = dict(tested=int((~s).sum()),lost=len(fail),tied=len(tie),example=single,
                                    lost_ids=sorted(fail))
    # Each draw is shared by all configurations and fits. No eligibility changes.
    rng=np.random.Generator(np.random.PCG64(2253037506))
    agg = np.zeros((10000,15),dtype=np.int64)
    sorted_index=np.argsort(units)
    for g,n,other in ((0,n0,n1),(1,n1,n0)):
        ids = sorted_index[y[sorted_index]==g]
        counts=rng.multinomial(n,np.full(n,1/n),size=len(agg))
        agg += other*(counts @ v[:,ids].T)
        del counts
    def retained(k):
        d=agg[:,:k].min(axis=1)-agg[:,k:].max(axis=1)
        return dict(strict=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()))
    intervals={}
    for i,j in ((2,6),(3,6),(2,4),(3,4)):
        intervals[f"{i}>{j}"]=np.quantile(10*(agg[:,i-1]-agg[:,j-1])/(n0*n1), [.025,.975]).tolist()
    result["resampling"] = dict(replicates=len(agg),rng="PCG64",seed=2253037506,
                                winner=retained(1),members=retained(3),intervals_pp=intervals)
    # Explicitly compare estimands for the editorial check, keeping the same bin edges.
    p=z["p"][np.array(rgb)[order]]
    differences={}
    for bins in (10,15):
        def ece(scores,labels):
            rows=[]
            for h in range(15):
                values=[]
                for i in range(5):
                    q=scores[h,i]
                    ix=np.minimum((q*bins).astype(int),bins-1)
                    values.append(abs(np.bincount(ix,weights=q-labels[h,i],minlength=bins)).sum()/len(y))
                rows.append(mean(values))
            return np.array(rows)
        anomaly=ece(p,np.broadcast_to(y,p.shape))
        confidence=ece(np.maximum(p,1-p),((p>=.5)==y))
        dif=(anomaly[:,None]-anomaly)*(confidence[:,None]-confidence)
        differences[bins]=dict(reversals=int((np.triu(dif)<0).sum()),
                               anomaly=anomaly[[0,2]].tolist(),confidence=confidence[[0,2]].tolist())
    result["ece_swin_ft_and_mil"]=differences
    return result

def timelines(x):
    pairs={tuple(pair) for pair in x["primary_pairs"]}
    include=[n for n,q in enumerate(x["obligation_index"]) if tuple(map(int,q.split("/")[:2])) in pairs]
    require(len(include)==102,"joint list")
    records={}
    for reg in ("G3","G4"):
        series={}
        for p in x["policies"]:
            rows=sorted((r for r in x["runs"] if r["regime"]==reg and r["policy"]==p and
                         r["objective"]=="joint" and r["eps"]==.01),key=lambda r:r["seed"])
            require([r["seed"] for r in rows]==list(range(20)),(reg,p))
            values=[]
            for r in rows:
                issued={i:t for t,i,value in r["pair_issuance"] if i in include}
                require(sorted(issued)==include and sum(t==0 for t in issued.values())==80,"issuance")
                times=sorted(issued.values())
                require([times[91],times[101]]==[r["events"]["joint90"],r["events"]["joint100"]],"event check")
                values.append((times[91],times[-1],issued[x["obligation_index"].index("1/5/BA")]))
            series[p]=np.array(values)
        m=series["PACE-VoI-Minimax-eps"]
        require((m[:,2]>m[:,0]).all(),reg)
        pairs_diff=m[:,:2]-series["Uncertainty-Sampling"][:,:2]
        records[reg]={"means_92_102_pair":{k:v.mean(axis=0).tolist() for k,v in series.items()},
                      "minimax_additional_wait":float((m[:,2]-m[:,0]).mean()),
                      "minimax_vs_uncertainty_wins":(pairs_diff<0).sum(axis=0).tolist(),
                      "minimax_vs_uncertainty_ties":(pairs_diff==0).sum(axis=0).tolist()}
    return records

def routes(paths):
    styles=("PACE-VoI-ClosedLoop","PACE-Static-Prune","PACE-ClosedLoop-NoRankVoI")
    s={}
    adaptive_gain=[]
    no_rank_gain=[]
    paired={}
    for path in paths:
        p=json.loads(path.read_bytes())
        idx=p["relative"].index(.2)
        require(len(p["rows"])==420,"route count")
        for retry in (0.,.15,.3):
            r={}
            costs=[]
            baseline=None
            for style in styles:
                rr=sorted([x for x in p["rows"] if x["retry"]==retry and x["policy"]==style],key=lambda x:x["seed"])
                require([x["seed"] for x in rr]==list(range(20)),"paired worlds")
                ref=[x["ref_openloop_cost"] for x in rr]
                if baseline is None:
                    baseline=ref
                require(baseline==ref and all(x>0 for x in ref),"same unpruned cost per paired world")
                costs.append([x["cost"] for x in rr])
                early=lambda eps:sum(int(x["epsilon"][eps]["relative"][idx][0]>0) for x in rr)
                r[style]=dict(savings=mean(100*(1-x["cost"]/x["ref_openloop_cost"])for x in rr),
                              early_strict=early("0.0"),early_one_pp=early("0.01"))
            label=path.stem.rsplit("_",1)[-1]+"/"+str(retry)
            adaptive_gain.append(mean(100*(b-a)/c for a,b,c in zip(costs[0],costs[1],baseline)))
            no_rank_gain.append(mean(100*(a-b)/c for a,b,c in zip(costs[0],costs[2],baseline)))
            paired[label]={"adaptive_minus_fixed_pp":adaptive_gain[-1],"without_rank_minus_adaptive_pp":no_rank_gain[-1],
                           "cheaper_without_rank":sum(b<a for a,b in zip(costs[0],costs[2]))}
            s[label]=r
    require(len(s)==9,"all patrol conditions")
    return s,{"adaptive_minus_fixed_range_pp":[min(adaptive_gain),max(adaptive_gain)],
              "without_rank_minus_adaptive_range_pp":[min(no_rank_gain),max(no_rank_gain)],"by_condition":paired}

def main():
    ap=ArgumentParser()
    ap.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    repo=ap.parse_args().repository.resolve()
    panel=repo/"results/suite_b_vision/panels/expanded/inspec.npz"
    plan=repo/"supplementary/figures/shortlist.json"
    e=repo/"results/suite_cde_calculus/E"
    traj=e/"active_trajectories.json.gz"
    paths=[e/f"robot_pareto_rho_{r}.json" for r in (.5,1.,2.)]
    graph=repo/"results/suite_a_engine/a2/datasets/InspecSafe-V1/graph.nt.gz"
    with gzip.open(graph,"rt")as src:
        predicates=Counter(line.split()[1] for line in src if line.strip())
    result={"numpy":np.__version__,"inputs":{str(f.relative_to(repo)):digest(f)for f in [panel,plan,traj,graph,*paths]},
            "predicates":{k:predicates[k] for k in ["<urn:pace:aei:split>","<urn:pace:aei:asset>","<urn:pace:aei:mission>",
                                                     "<http://www.w3.org/ns/prov#hadMember>","<http://www.w3.org/ns/prov#wasGeneratedBy>"]}}
    with np.load(panel,allow_pickle=False) as z:
        result["ranking"]=rankings(z,json.loads(plan.read_bytes()))
    with gzip.open(traj,"rt") as file:
        result["observations"]=timelines(json.load(file))
    result["patrol"],result["patrol_differences"]=routes(paths)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
