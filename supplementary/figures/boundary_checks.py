"""Exact panel checks for agreement, tight defeat witnesses and 1 pp tolerance.

Inputs are correct-seed counts, in the strict nominal ordering. No threshold is
applied to a rounded margin. The permitted masks are subsets of S3.
"""
from fractions import Fraction as F
from itertools import accumulate
import numpy as np


def require(ok,message):
    if not ok:
        raise ArithmeticError(message)


def class_sums(d,y):
    return [int(d[y==c].sum()) for c in (0,1)]


def first_loss(a,y,s,units,seeds,worst,kappa):
    """Find the least possible number of zero-contribution anomalies at defeat."""
    d=a[0]-a[5]
    n=class_sums(np.ones_like(d),y)
    totals=class_sums(d,y)
    order=[sorted(np.flatnonzero(s&(y==c)),key=lambda h:(-int(d[h]),str(units[h]))) for c in (0,1)]
    pref=[list(accumulate(map(int,d[idx]),initial=0)) for idx in order]
    def rows(m):
        for i in range(m+1):
            j=m-i
            if i>=len(pref[0]) or j>=len(pref[1]) or i>=n[0] or j>=n[1]:
                continue
            val=(F(totals[0]-pref[0][i],n[0]-i)+F(totals[1]-pref[1][j],n[1]-j))/(2*seeds)
            yield val,i,j
    prior=min(row[0] for m in range(kappa) for row in rows(m))
    negative=[row for row in rows(kappa) if row[0]<0]
    gap,i,j=min(negative)
    witness=order[0][:i]+order[1][:j]
    require(prior>0 and len(witness)==kappa,'Defeat threshold')
    # Could a non-maximizing deletion of anomalies use fewer neutral records?
    # Enumerate counts of positive, neutral and negative anomaly contributions.
    groups=[[int(d[h]) for h in order[1] if np.sign(d[h])==s0] for s0 in (1,0,-1)]
    feasible=[]
    for _,ii,jj in negative:
        for p in range(len(groups[0])+1):
            for q in range(len(groups[2])+1):
                zeros=jj-p-q
                if not 0<=zeros<=len(groups[1]):
                    continue
                removed=sum(groups[0][:p])+sum(groups[2][:q])
                if F(totals[0]-pref[0][ii],n[0]-ii)+F(totals[1]-removed,n[1]-jj)<0:
                    feasible.append([ii,jj,p,zeros,q])
    require(feasible and min(x[3] for x in feasible)==int((d[order[1][:j]]==0).sum()),
            'Fewest neutral anomalies')
    # Best two-record alternative to the two positive anomalies. By exchange
    # it suffices to test the top two of each split with one of the pair barred.
    positives=order[1][:len(groups[0])]
    require(len(positives)==2,'Positive anomaly count')
    alternative=[]
    for out in positives:
        for normal in range(3):
            keep=order[0][:normal]+[h for h in order[1] if h!=out][:2-normal]
            alternative.append(worst(d,y,s&~np.isin(units,units[keep]),seeds))
    require(max(alternative)<=0,'Uniqueness of the two-record list')
    return dict(total=totals,prior=str(prior),gap=str(gap),class_counts=[i,j],
                removed_sums=[pref[0][i],pref[1][j]],removed=list(map(str,units[witness])),
                anomaly_candidates=[len(part) for part in groups],
                feasible_normal_anomaly_positive_zero_negative=feasible,
                best_other_two=str(max(alternative)))


def agreements(a,y,s,units,seeds,result,worst):
    """Any strict list must include this many unanimously correct normals."""
    all_correct=(a==seeds).all(axis=0)
    ns=s&(y==0)
    pivot,=np.flatnonzero(np.char.endswith(units,'-000489'))
    require(ns[pivot] and all_correct[pivot],'Example view must be in the unanimous group')
    ans={'candidates':int((ns&all_correct).sum()),'illustration':str(units[pivot])}
    for task,ordered in [('top3',False),('ordered3',True)]:
        info=result[task]
        minimal=[q['t'] for q in info['bounds'] if q['total']==info['minimum']]
        require(minimal==[0],'Tight split at zero unconfirmed conflicts')
        normal=info['normal']
        neg=ns&(a[1]<a[2 if ordered else 3])
        h=info['nonnegative_normal_minimum']
        require(h+len(info['conflict_ids'])==normal,'Exhausted normal quota')
        # h confirmations of nonnegative terms are required. Every unanimously
        # correct row has zero contribution. Count all other nonnegative terms.
        lower=max(0,h-int((ns&~neg&~all_correct).sum()))
        # Independent bound for ALL plans. Exclude only the unconfirmed
        # unanimously correct normals: every numerator stays unchanged.
        diff=a[1]-a[2 if ordered else 3]
        s0,s1=class_sums(diff,y)
        n0,n1=class_sums(np.ones_like(y),y)
        m=int((ns&all_correct).sum())
        strict_min=min(r for r in range(m+1) if F(s0,n0-m+r)+F(s1,n1)>0)
        require(strict_min==lower,'Denominator bound on unanimous units')
        if not ordered:
            # Move across the zero crossing without changing either numerator.
            omissions=(0,m-strict_min,m-strict_min+1)
            ans['omission_gaps_2_4']={
                str(k):str((F(s0,n0-k)+F(s1,n1))/(2*seeds)) for k in omissions
            }
        locked=np.isin(units,info['proposals'])
        add=ns&~neg&~all_correct&~locked
        count=int(add.sum())
        drop=sorted(np.flatnonzero(ns&all_correct&locked),key=lambda k:(k!=pivot,str(units[k])))[:count]
        require(pivot in drop and len(drop)==count,'Exchangeable example')
        changed=locked|add
        changed[drop]=False
        rows={f'{i+1}>{j+1}':worst(a[i]-a[j],y,s&~changed,seeds)
              for i in range(3) for j in range(i+1 if ordered else 3,len(a))}
        require(int(changed.sum())==info['minimum'] and min(rows.values())>0 and
                int((changed&ns&all_correct).sum())==lower,'Tight agreement bound')
        ans[task]=dict(required=lower,in_exported=int((locked&ns&all_correct).sum()),
                       remove=list(map(str,units[drop])),insert=list(map(str,units[add])),
                       alternative_floors={k:str(v) for k,v in rows.items()})
    return ans


def common_population(a,y,free,units,seeds,pairs,floors):
    """Bound simultaneous membership losses for the exported tolerance plan."""
    normal,anomaly=(y==0),(y==1)
    vulnerable={}
    caps,thresholds=[],[]
    for (i,j),value in zip(pairs,floors):
        if j<3 or value>0:
            continue
        d=a[i]-a[j]
        require(value<0 and np.all(d[anomaly&free]==0),
                "Vulnerable pairs must have fixed anomaly sums")
        lo=int(d[normal].sum()-np.maximum(d[normal&free],0).sum())
        fixed=int(d[anomaly].sum())
        require(lo*fixed<0,"No positive class-ratio threshold")
        boundary=F(-lo,fixed)
        if fixed>0:
            caps.append(boundary)
        else:
            thresholds.append(boundary)
        vulnerable[f"{i+1}>{j+1}"]=dict(normal_lower=lo,anomalous=fixed,
            ratio_test="<=" if fixed>0 else ">=",ratio=str(boundary))
    # A nonpositive BA margin requires lo + (n0 / n1) * fixed <= 0.
    require(caps and thresholds and max(caps)<min(thresholds),"Ratio ranges overlap")
    limit=max(len(caps),len(thresholds))
    # Displacing k original members requires at least k^2 nonpositive
    # cross-boundary differences, even under arbitrary tie breaking.
    require(limit<4,"Cannot certify two surviving members")
    witnesses={}
    for name,deleted in [("unanimous_normals",normal&free&(a==seeds).all(axis=0)),
                         ("remaining_anomalies",anomaly&free)]:
        n0,n1=class_sums((~deleted).astype(int),y)
        scores=[]
        for row in a:
            p,q=class_sums(row*(~deleted),y)
            scores.append((F(p,n0)+F(q,n1))/(2*seeds))
        order=sorted(range(len(a)),key=lambda k:-scores[k])
        require(scores[order[2]]>scores[order[3]],"Tied witness boundary")
        losses={f"{i+1}>{j+1}":str(scores[i]-scores[j]) for i,j in pairs
                if j>=3 and scores[i]<scores[j]}
        witnesses[name]=dict(excluded=list(map(str,units[deleted])),
                            losses=losses,top_three=[k+1 for k in order[:3]])
    require(max(len(w["losses"]) for w in witnesses.values())==limit and
            min(len({1,2,3}.intersection(w["top_three"])) for w in witnesses.values())==2,
            "Witnesses must attain both simultaneous bounds")
    return dict(conditions=vulnerable,maximum_nonpositive=limit,
                minimum_original_members=2,witnesses=witnesses)


def tolerance(a,y,s,units,seeds,worst,eps=F(1,100)):
    """Replace strict positivity by no deficit greater than eps, in score units."""
    from math import ceil
    p,b=a[1]-a[3],a[2]-a[5]
    ns,ps=s&(y==0),s&(y==1)
    n0,n1=class_sums(np.ones_like(p),y)
    fixed0,fixed1=n0-int(ns.sum()),n1-int(ps.sum())
    p0,p1=class_sums(p,y)
    b0,b1=class_sums(b,y)
    neg=ns&(p<0)
    conflict=neg&(b>0)
    u=int(conflict.sum())
    delta=int(b[conflict].min())
    require(fixed0>0 and fixed1>0 and p0<0<p1 and b1<0<b0 and
            b0>delta*u and (b[ps]>=0).all(),'Tolerance mask hypotheses')
    scale=2*seeds*eps
    h=max(0,ceil((-p0)/(F(p1,n1)+scale))-fixed0-int(neg.sum()))
    bounds=[]
    for t in range(u+1):
        r0=h+u-t
        r1=max(0,ceil((-b1)/(F(b0-delta*t,n0-t)+scale))-fixed1)
        bounds.append(dict(t=t,normal=r0,anomalous=r1,total=r0+r1))
    total,n_normal,n_anomalous=min((v['total'],v['normal'],v['anomalous']) for v in bounds)
    pairs=[(i,j) for i in range(3) for j in range(i+1,len(a))]
    all_rows=[a[i]-a[j] for i,j in pairs]
    initial=[worst(row,y,s,seeds) for row in all_rows]
    active=np.array([row for row,val in zip(all_rows,initial) if val<-eps])
    priority=neg&~conflict
    lock=np.zeros_like(s)
    for c,n in enumerate((n_normal,n_anomalous)):
        order=sorted(np.flatnonzero(s&(y==c)),key=lambda k:(
                     int(priority[k]),int(c==0 and (a[:,k]==seeds).all()),-int(active[:,k].max()),-int(active[:,k].sum()),str(units[k])))
        lock[order[:n]]=True
    floors=[worst(row,y,s&~lock,seeds) for row in all_rows]
    leader={f'{i+1}>{j+1}':val for (i,j),val in zip(pairs,initial) if i==0}
    require(min(leader.values())>=-eps and int(lock.sum())==total and min(floors)>=-eps,
            'Tolerance attainment')
    unanimous=ns&(a==seeds).all(axis=0)
    z=int(unanimous.sum())
    minimum_unanimous=min(r for r in range(z+1) if F(p0,n0-z+r)+F(p1,n1)>=-scale)
    count=int((lock&unanimous).sum())
    require(count==minimum_unanimous,'Tolerance lower bound on unanimous units')
    joint=common_population(a,y,s&~lock,units,seeds,pairs,floors)
    return dict(unanimous_lower_bound=minimum_unanimous,unanimous_in_list=count,common=joint,
                strict_losses=sum(v<0 for v in floors),epsilon=str(eps),nonnegative_normal_minimum=h,bounds=bounds,
                minimum=[0,total,total],normal=n_normal,anomalous=n_anomalous,
                leader_unconfirmed={k:str(v) for k,v in leader.items()},
                proposals=list(map(str,units[lock])),
                exact_floors={f'{i+1}>{j+1}':str(v) for (i,j),v in zip(pairs,floors)})
