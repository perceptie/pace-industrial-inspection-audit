"""Reproduce changes of screening scope and the fixed-prediction response to simulated evidence.
Only local data, Python 3.10+ and NumPy are used. Row comparisons use exact integers
or fractions. The generator of the archived G3 masks uses floating point.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv
import gzip
import json
import numpy as np


def require(ok, note):
    if not ok:
        raise ValueError(note)


def minimum(total, count, free):
    """Minimum mean after excluding any subset of free values in one class."""
    for x in sorted(free,reverse=True):
        if count==1 or x*count<=total:
            break
        count-=1
        total-=x
    return F(int(total),int(count))


def floor(d,y,free):
    return sum(minimum(int(d[y==t].sum()),int((y==t).sum()),d[free&(y==t)].tolist())
               for t in range(2))/10


def floors(v,y,free,rows):
    return {f"{i+1}>{j+1}":floor(v[i]-v[j],y,free) for i,j in rows}


def triples(deltas,y,t,limit):
    """Nondominated free lists, compressed to their worst means by comparison.

    If a free triple is above a fixed one componentwise, swap them. Any new
    deletion of the lower triple was no worse than deleting the higher one.
    Thus some feasible list has every strictly lower triple wholly free before
    any higher triple can be free. Counts within one triple are interchangeable.
    """
    cls=deltas[y==t]
    sizes=Counter(map(tuple,cls.tolist()))
    vec=sorted(sizes,key=lambda d:(sum(d),d))
    n=len(vec)
    blockers=[sum(1<<j for j in range(i+1,n)
                  if all(a<=b for a,b in zip(vec[i],vec[j]))) for i in range(n)]
    answer=defaultdict(set)
    totals=cls.sum(0).tolist()
    other=[F(value,len(y)-len(cls)) for value in deltas[y!=t].sum(0).tolist()]

    def assess(free):
        values=[]
        for j in range(3):
            val=minimum(totals[j],len(cls),[d[j] for d in free])
            if val+other[j]<=0:
                return None
            values.append(val)
        return tuple(values)

    def visit(i,blocked,free,values):
        while i<n and (blocked>>i)&1:
            i+=1
        if i==n or len(free)==limit:
            answer[len(free)].add(values)
            return
        multiplicity=sizes[vec[i]]
        for k in range(min(multiplicity,limit-len(free))+1):
            trial=free+[vec[i]]*k
            bound=assess(trial) if k else values
            if bound is None:
                break
            visit(i+1,blocked if k==multiplicity else blocked|blockers[i],trial,bound)
    visit(0,0,[],assess([]))
    return answer


def unrestricted(v,y,ids,members):
    # Only three of the 36 comparisons are needed for the lower bound.
    p,b,c,r=v[1]-v[3],v[2]-v[5],v[2]-v[4],v[2]-v[3]
    h=np.column_stack((p,b,c))
    a0,a1=[triples(h,y,t,58) for t in (0,1)]
    counts=[sum(map(len,side.values())) for side in (a0,a1)]
    require(counts==[1344,506],"profile counts")
    def combine(total):
        return [j for j in sorted(a0) for u in a0[j] for w in a1.get(total-j,())
                if all(a+b>0 for a,b in zip(u,w))]
    require(not combine(58) and combine(57)==[29,30,31],"relaxed lists")
    # Independent feasible construction. The first records use full-key order.
    free=((y==0)&(p<0)&(b<=0)&(c<5)) | ((y==1)&(b<0)&(p<=0))
    for t,n in enumerate((9,18)):
        available=np.flatnonzero((y==t)&(p==0)&(b==0)&(r<=0)&(c<=0))
        free[available[:n]]=True
    require(np.bincount(y[free]).tolist()==[29,28],"unverified class counts")
    margin=floors(v,y,free,members)
    require(len(margin)==36 and min(margin.values())==F(19,690250),"attainment")
    return dict(obligations=["2>4","3>6","3>5"],distinct_vectors=counts,
                feasible_splits_at_58=combine(58),normal_quotas_at_57=combine(57),
                minimum=int((~free).sum()),free=ids[free].tolist(),floors={k:str(g) for k,g in margin.items()})


def conflict(v,y,screen,order,tolerant):
    p=v[1]-v[2 if order else 3]
    b=v[2]-v[5]
    normals=(y==0)&screen
    anomalies=(y==1)&screen
    c0,c1=np.bincount(y[~screen]).tolist()
    a=int((normals&(p<0)).sum())
    conflict=normals&(p<0)&(b==5)
    require(int(conflict.sum())==3 and (b[anomalies]>=0).all(),"conflicts")
    n0,n1=np.bincount(y).tolist()
    p0,p1,b0,b1=[int(d[y==z].sum()) for d in (p,b) for z in (0,1)]
    def required(loss,positive):
        ratio=-loss/(positive+(F(1,10) if tolerant else 0))
        return -(-ratio//1) if tolerant else ratio//1+1
    h=max(0,required(p0,F(p1,n1))-c0-a)
    return [[h+3-t,max(0,required(b1,F(b0-5*t,n0-t))-c1)] for t in range(4)]


def byte_extension(base,v,y,units,screen,locked,plans,winner,members,ordered):
    with gzip.open(base/"screens/views.csv.gz","rt") as f:
        items=[a for a in csv.DictReader(f) if a["dataset"]=="inspec"]
    train=defaultdict(list)
    for a in items:
        if a["split"]=="train":
            train[a["raw_sha256"]].append(a)
    links={}
    for a in items:
        if a["split"]=="test" and a["raw_sha256"] in train:
            ts=train[a["raw_sha256"]]
            require(all(r["fit"]=="0" for r in ts),"matched training image in fitting pool")
            links[a["unit"]]=[r["unit"] for r in ts]
    require(sorted(links)==sorted(plans["byte_sensitivity"]["removed"]) and len(links)==7,"byte matches")
    extra=np.isin(units,list(links))&~screen
    require(sorted(u[-6:] for u in units[extra])==["002322","002353"] and y[extra].sum()==2,"outside candidates")
    larger=extra|screen
    report={}
    for key,rows,n in [("top1",winner,2),("top3",members,351),("ordered3",ordered,359),("tolerance",ordered,172)]:
        fixed=locked[key] if key=="top1" else locked[key]|extra
        margin=floors(v,y,larger&~fixed,rows)
        if key=="top1":
            # Enlarging S with existing eligible flags kept outside is monotone:
            # a plan on the larger S projects to one on S by ignoring outside flags.
            lower=plans["top1"]["minimum"]
            quotas=None
        else:
            quotas=conflict(v,y,larger,key=="ordered3",key=="tolerance")
            lower=min(map(sum,quotas))
        require(n==lower==int(fixed.sum()),key+" minimum")
        require(min(margin.values())>=F(-1,100) if key=="tolerance" else min(margin.values())>0,key+" margin")
        report[key]={"minimum":lower,"conflict_bounds":quotas,
                     "floors":{k:str(g) for k,g in margin.items()}}
    require(min(map(F,report["top1"]["floors"].values()))==F(39,127840),"winner under wider screen")
    return dict(matched=links,new_candidates=units[extra].tolist(),plans=report)


def one_missed(v,y,units,screen,locked,winner,members):
    # Lower bound. Commit to excluding an outside anomaly, then optimize
    # the allocation of five checks for just the comparison 1 vs 6.
    anchor=next(i for i,u in enumerate(units) if u.endswith("-002309"))
    require(not screen[anchor] and y[anchor]==1,"anchor")
    d=v[0]-v[5]
    kept=np.arange(len(y))!=anchor
    require(d[anchor]==5,"anchor contribution")
    all_splits=[]
    for n0 in range(6):
        free=screen.copy()
        for t,k in enumerate((n0,5-n0)):
            choose=np.flatnonzero((y==t)&screen)
            free[choose[np.argsort(-d[choose],kind="stable")[:k]]]=False
        all_splits.append(floor(d[kept],y[kept],free[kept]))
    require(max(all_splits)==F(-323,776740),"five-check upper bound")
    # Feasible six-check witness over all 427 possible omissions or none.
    fixed=locked["top1"]|np.isin([u[-6:] for u in units],["000016","000034","000106","000110"])
    require(int(fixed.sum())==6 and screen[fixed].all(),"six-check witness")
    losses={}
    rates={}
    free=screen&~fixed
    outside=np.flatnonzero(~screen)
    for i,j in winner:
        delta=v[i]-v[j]
        @lru_cache(None)
        def bound(t,omitted):
            total=int(delta[y==t].sum())
            count=int((y==t).sum())
            if omitted is not None:
                total-=omitted
                count-=1
            return minimum(total,count,delta[(y==t)&free].tolist())
        trials=[(bound(0,None)+bound(1,None))/10]
        for idx in outside:
            trials.append(sum(bound(t,int(delta[idx]) if y[idx]==t else None) for t in (0,1))/10)
        rates[f"{i+1}>{j+1}"]=min(trials)
    require(min(rates.values())==F(41,97270),"six-check minimum floor")
    # All S3 records can be allowed to stay. One outside loss may suffice
    # even then, ruling out an S3-only repair of strict membership.
    n0,n1=np.bincount(y).tolist()
    a,b=[v[:,y==c].sum(1) for c in (0,1)]
    for q in outside:
        if y[q]==0:
            score=n1*(a-v[:,q])+(n0-1)*b
        else:
            score=(n1-1)*a+n0*(b-v[:,q])
        if any(score[i]<score[j] for i,j in members):
            losses[str(units[q])]=(np.argsort(-score)[:3]+1).tolist()
    require(len(losses)==56,"isolated losses")
    return dict(held_out=str(units[anchor]),five_check_bounds=list(map(str,all_splits)),
                checks=units[fixed].tolist(),scenarios=len(winner)*(1+len(outside)),
                winner_floors={k:str(v) for k,v in rates.items()},membership_counterexamples=losses)


def rerank(results,z,v,y,locked,hard):
    base=results/"suite_b_vision"
    with gzip.open(results/"suite_cde_calculus/E/active_trajectories.json.gz","rt") as f:
        data=json.load(f)
    unit=z["units"]
    ids=np.flatnonzero(z["S3"])
    require(unit.tolist()==data["unit_index"] and ids.tolist()==data["S3"],"active order")
    docs=json.loads((base/"forensics/exp_a_visual_forensics.json").read_bytes())
    prox=docs["datasets"]["inspec"]["cross_split"]["per_test_unit_proximity"]["all_train"]
    cos=np.array([prox[u]["max_cos"] for u in unit])
    require(np.array_equal(ids,np.flatnonzero(cos>=.97)),"prior screen")
    prob=1/(1+np.exp(-((cos[ids]-.98)/.008)))
    def scoring(votes,keep):
        n0,n1=np.bincount(y[keep]).tolist()
        q=n1*votes[:,keep&(y==0)].sum(1)+n0*votes[:,keep&(y==1)].sum(1)
        return q,n0*n1*2
    complete=np.ones(len(y),bool)
    require(np.all(np.diff(scoring(v,complete)[0])<0),"ranking")
    perseed=[]
    for s in range(5):
        q,_=scoring(hard[:,s],complete)
        ordered=q[np.argsort(-q)]
        require(np.all(np.diff(ordered[:4])<0),"individual ranking ties")
        perseed.append((np.argsort(-q)[:3]+1).tolist())
    require(perseed==[[1,14,2],[1,4,3],[4,1,14],[2,3,6],[1,4,14]],"single fits")
    summary={"single_fit_top_three":perseed}
    for regime in ("G1","G2","G3","G4"):
        worlds=[]
        for j in range(1 if regime in ("G1","G2") else 20):
            keep=complete.copy()
            rng=np.random.Generator(np.random.PCG64(616100+j))
            if regime=="G3":
                keep[ids]=rng.random(len(ids))>=prob
            elif regime=="G4":
                keep[rng.choice(ids,size=192,replace=False)]=False
            else:
                keep&=~z[{"G1":"S1","G2":"S2"}[regime]]
            q,den=scoring(v,keep)
            lead=F(int(q[0]-max(q[1:])),5*den)
            margin=F(int(min(q[:3])-max(q[3:])),5*den)
            worlds.append(dict(index=j,excluded=int((~keep).sum()),winner=str(lead),boundary=str(margin),
                               first=(np.argsort(-q)[:3]+1).tolist(),both_eligible=bool(keep[locked["top1"]].all())))
        summary[regime]={"winner_strict":sum(F(x["winner"])>0 for x in worlds),
                         "set_lost":sum(F(x["boundary"])<0 for x in worlds),
                         "one_point_met":sum(F(x["boundary"])>=F(-1,100) for x in worlds),
                         "both_eligible":sum(x["both_eligible"] for x in worlds),"worlds":worlds}
    require([summary[r]["worlds"][0]["first"] for r in ("G1","G2")]==[[1,4,2],[1,6,2]],"fixed masks")
    for r,ok,pair in [("G3",15,10),("G4",20,5)]:
        a=summary[r]
        require(a["winner_strict"]==a["set_lost"]==20 and a["one_point_met"]==ok and a["both_eligible"]==pair,
                "mask replay "+r)
    return summary


def main():
    ap=ArgumentParser()
    ap.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    root=ap.parse_args().repository.resolve()
    results=root/"results"
    base=results/"suite_b_vision"
    plans=json.loads((root/"supplementary/figures/shortlist.json").read_bytes())
    with np.load(base/"panels/expanded/inspec.npz",allow_pickle=False) as file:
        z=dict(file)
    units=z["units"]
    y=z["y"].astype(int)
    s=z["S3"].astype(bool)
    require(len(set(units))==810 and sorted(units)==units.tolist() and int(s.sum())==383,"population")
    col=[z["models"].tolist().index(x) for x in plans["order"]]
    hard=((z["p"][col]>=.5)==y).astype(np.int64)
    v=hard.sum(1)
    require(v.shape==(15,810) and hard.shape[1]==5,"panel shape")
    locked={k:np.isin(units,plans[k]["proposals"]) for k in ("top1","top3","ordered3","tolerance")}
    winner=[(0,j) for j in range(1,len(v))]
    members=[(i,j) for i in range(3) for j in range(3,len(v))]
    ordered=members+[(0,1),(0,2),(1,2)]
    result={"byte_extension":byte_extension(base,v,y,units,s,locked,plans,winner,members,ordered),
            "one_missed":one_missed(v,y,units,s,locked,winner,members),
            "no_screen":unrestricted(v,y,units,members),
            "response":rerank(results,z,v,y,locked,hard)}
    print(json.dumps(result,indent=1))


if __name__=="__main__":
    main()
