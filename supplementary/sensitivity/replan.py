"""Fixed predictions, flexible selection and partial answers for the 15-configuration panel.

Read only the supplied replication repository. Integer score counts and rational
comparisons are used throughout the certificates. Floating point is confined to the
original threshold, cosine data and simulation generator.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import gzip
import json
import numpy as np


def require(value, note):
    if not value:
        raise ValueError(note)


def index(ids, suffix):
    only, = np.flatnonzero(np.char.endswith(ids, "-%06d" % suffix))
    return int(only)


def key(t):
    return ",".join(str(i+1) for i in t)


def row_floor(d, y, free):
    """Classwise minimum from the fixed units, adding free terms in ascending order."""
    ans = F()
    for t in range(2):
        sel = y == t
        a = int(d[sel & ~free].sum())
        n = int((sel & ~free).sum())
        require(n > 0, "fixed class")
        for x in sorted(d[sel & free].tolist()):
            if x*n >= a:
                break
            a += x
            n += 1
        ans += F(a, n)
    return ans/10


def sufficient(v, y, screen, checked, eligible, best=False):
    """Find every triple whose 36 lower bounds meet the one-point condition.

    Only checked outcomes are visible. Use histogram-prefix quotients by
    pairwise exact integer cross products, including the intact population.
    """
    present = ~checked | eligible
    free = screen & ~checked
    require(not (checked & ~screen).any() and not (free & ~present).any(), "checked scope")
    size = len(v)
    diffs = (v[:,None,:]-v[None,:,:]).reshape(size*size,-1)
    classes = []
    for t in range(2):
        bank = (y == t) & present
        a = diffs[:,bank].sum(1)
        n = int(bank.sum())
        nums, dens = a.copy(), np.full(len(a), n, dtype=np.int64)
        omit = diffs[:,free & bank]
        for k in range(5,-6,-1):
            c = (omit == k).sum(1)
            a -= k*c
            n -= c
            improved = a*dens < nums*n
            nums[improved] = a[improved]
            dens[improved] = n[improved]
        require(np.all(n > 0), "empty class")
        classes.append((nums,dens))
    (a,m),(b,n) = classes
    num, den = ((a*n+b*m).reshape(size,size), (10*m*n).reshape(size,size))
    bad = (100*num < -den)
    sets = [k for k in combinations(range(size),3)
            if all(not bad[i,j] for i in k for j in range(size) if j not in k)]
    def worst(k):
        return min((F(int(num[i,j]),int(den[i,j])),i+1,j+1)
                   for i in k for j in range(size) if j not in k)
    gap,i,j = worst((0,1,2))
    result = dict(sets=[key(s) for s in sets], original_worst=[str(gap),i,j],
                  leader_strict=bool(np.all(num[0,1:]>0)))
    if best:
        floors={(i,j):F(int(num[i,j]),int(den[i,j])) for i,j in permutations(range(size),2)}
        def certificate(k):
            g,a,b=min((floors[i,j],i+1,j+1) for i in k for j in range(size) if j not in k)
            return g,key(k),a,b
        g,chosen,a,b=max(certificate(k) for k in combinations(range(size),3))
        require((g>=F(-1,100))==bool(sets),"maximin and feasibility disagree")
        result["best"]=[str(g),chosen,a,b]
    return result


def one_match(v,y,s,checked,ids):
    """Exactly one match within the specified batch. All unqueried units stay open."""
    good = np.ones(len(ids), dtype=bool)
    intact = sufficient(v,y,s,checked,good,best=True)
    cases = {}
    for i in np.flatnonzero(checked):
        good[i] = False
        z = sufficient(v,y,s,checked,good,best=True)
        cases[str(ids[i])] = z["best"]
        require(not z["sets"],"a triple was certified after one adverse reply")
        good[i] = True
    require(len(cases)==int(checked.sum()) and len(intact["sets"])==1,"batch cases")
    return dict(all_eligible=intact["sets"], worst_pair_by_match=cases,
                number_without_selection=sum(F(z[0])<F(-1,100) for z in cases.values()))


def scope_changes(v,y,s,ids,panel,removed,plans):
    """Separate a change of file policy from a change of query order."""
    copies = np.isin(ids, removed)
    require(int(copies.sum()) == 7 and int((s & copies).sum()) == 5, "file exclusions")
    transfer = {}
    for name, batch in plans.items():
        shared = copies & batch
        require(int(shared.sum()) == 4 and not (batch & ~s).any(), "overlap with image copies")
        left = batch & ~copies
        # Removing all seven also excludes two outside the screen.
        remaining = ~copies
        ans = sufficient(v[:,remaining], y[remaining], s[remaining], left[remaining],
                         np.ones(int(remaining.sum()), dtype=bool), best=True)
        require(not ans["sets"], "retained checks alone certify a triple")
        transfer[name] = dict(shared=ids[shared].tolist(), eligible=int(left.sum()), best=ans["best"])

    votes = (panel >= .5).sum(axis=(0,1))
    pool = np.flatnonzero(s)
    order = pool[np.argsort(np.abs(2*votes[pool]-75), kind="stable")]
    good = np.ones(len(y), dtype=bool)
    batch = np.zeros_like(s)
    batch[order[:85]] = True
    require("1,3,4" not in sufficient(v,y,s,batch,good)["sets"], "earlier entropy success")
    batch[order[85]] = True
    require("1,3,4" in sufficient(v,y,s,batch,good)["sets"], "entropy prefix")
    viable = {}
    for j in order[:86]:
        good[j] = False
        certified = sufficient(v,y,s,batch,good)["sets"]
        if certified:
            viable[str(ids[j])] = certified
        good[j] = True
    require(len(viable) == 19, "single-match outcomes for entropy prefix")
    return dict(exclude_all_seven=transfer, entropy_86=ids[order[:86]].tolist(),
                single_match_with_selection=viable)


def mixed_example(v,y,s,b,ids):
    """One admissible transcript on the 170 proposed checks. All other answers stay unknown."""
    no = np.zeros(len(ids),bool)
    still = np.zeros(len(ids),bool)
    no[[index(ids,k) for k in (16,17,18,20,22,23,25,32)]] = True
    still[[index(ids,k) for k in (35,73,77,78)]] = True
    require(not np.any((no|still)&~b) and not np.any(no&still), "mixed batch")
    known = b & ~still
    q=sufficient(v,y,s,known,~no,best=True)
    rows = {(i,j):row_floor((v[i]-v[j])[~no],y[~no],(s&~known)[~no])
            for i in range(3) for j in range(i+1,15)}
    require(known.sum()==166 and (known&~no).sum()==158 and q["sets"]==["1,2,3"]
            and len(rows)==39 and min(rows.values())==F(-2119,212686)
            and q["original_worst"][0]==str(min(rows.values())),"mixed certificate")
    return dict(matches=ids[no].tolist(),unresolved_in_batch=ids[still].tolist(),
                confirmed=ids[known&~no].tolist(),check=q,
                original_margins={key(k):str(x) for k,x in rows.items()})


def recall_range(v,y,s,w):
    """Reduction of anomaly recall and false alarm rate when replacing rank 2 by 4."""
    out={}
    for t,name in [(1,"recall"),(0,"false_alarm")]:
        d=(v[1]-v[3])*(2*t-1)
        fixed=(y==t)&((~s)|w)
        free=d[(y==t)&s&~w]
        def extreme(sign):
            a,n=int(d[fixed].sum()),int(fixed.sum())
            best=F(a,n)
            for x in sorted(map(int,free),reverse=sign>0):
                n+=1
                a+=x
                if sign*F(a,n)>sign*best:
                    best=F(a,n)
            return best/5
        out[name]=[str(extreme(-1)),str(extreme(1))]
    require((F(out["false_alarm"][0])-F(out["recall"][1]))/2==F(-11453,1155770),
            "rate extrema inconsistent with BA")
    return out


def optima(d, y, screen, cap):
    """Best class means by number of favourable confirmations (Theorem 7)."""
    out = []
    for t in range(2):
        sel = y == t
        n = int(sel.sum())
        initial = int(d[sel].sum())
        seq = sorted(d[sel & screen].tolist(),reverse=True)
        require(len(seq) < n and cap <= len(seq), "profile support")
        values = []
        for q in range(cap+1):
            num,den = initial,n
            for x in seq[q:]:
                if den*x <= num:
                    break
                num -= x
                den -= 1
            values.append(F(num,den))
        out.append(values)
    return out


def gap(profile, r, a):
    return (profile[0][r]+profile[1][a])/10


def margins(v, y, free, members):
    return {key((i,j)):row_floor(v[i]-v[j], y, free) for i in members
            for j in range(len(v)) if j not in members}


def flexible(v, y, s, ids, different):
    """Exact lower bound for any preselected triple, followed by an attainable list."""
    target, threshold = (0,2,3), F(-1,100)
    nominal = [sum(F(int(row[y==t].sum()),int((y==t).sum())) for t in range(2))/10 for row in v]
    require(all(a>b for a,b in zip(nominal,nominal[1:])), "nominal order")
    valid = [k for k in combinations(range(len(v)),3)
             if min(nominal[i] for i in k)-max(nominal[j] for j in range(len(v)) if j not in k)>=threshold]
    require(valid == [(0,i,j) for i,j in combinations(range(1,7),2)], "nominally admissible")
    bounds, single, profiles = {}, {}, {}
    for k in valid:
        rows = {}
        for i in k:
            for j in range(len(v)):
                if j in k:
                    continue
                if (i,j) not in profiles:
                    p = optima(v[i]-v[j], y, s, 72)
                    profiles[i,j] = p
                    single[i,j] = max(gap(p,r,72-r) for r in range(73))
                rows[i,j] = single[i,j]
        b = min(rows,key=rows.get)
        bounds[k] = (rows[b],b)
    others = max((g,k) for k,(g,row) in bounds.items() if k!=target)
    require(others==(F(-11899,936230),(0,1,3)) and others[0]<threshold, "remaining 14 triples")
    p,q = profiles[2,5],profiles[2,1]
    splits = [(r,72-r) for r in range(73) if gap(p,r,72-r)>=threshold]
    require(splits==[(10,62),(11,61),(12,60)],"normal splits")
    d,e = v[2]-v[5],v[2]-v[1]
    normal = s & (y==0)
    residual = [int(a[y==0].sum()-np.maximum(a[normal],0).sum()) for a in (d,e)]
    require(residual==[210,108],"strictly positive normal sums")
    common = normal & (d>0) & (e>0)
    require(int(common.sum())==3, "overlap")
    limits = []
    for r,a in splits:
        x,z = [min(m for m in range(73) if gap(prof,m,a)>=threshold) for prof in (p,q)]
        low = x+z-int(common.sum())
        require(low>r,"72 not excluded")
        limits.append([r,a,x,z,low])
    w = normal & (d>=4)
    require(int(w.sum())==10, "ten normals")
    w[index(ids,123)] = True
    w[index(ids,2314)] = True
    zeros = np.flatnonzero(s & (y==1) & (v[3]==v[5]))
    require(len(zeros)==102,"eligible ties")
    w[zeros[:61]] = True
    require(np.bincount(y[w]).tolist()==[11,62] and (w<=different).all(), "construction")
    dig = sha256("".join(u+"\n" for u in ids[w]).encode()).hexdigest()
    scores = margins(v,y,s & ~w,target)
    require(min(scores.values())==scores["4,2"]==F(-11453,1155770)>=threshold,"all 36")
    eligible = np.ones(len(y),bool)
    require(key(target) in sufficient(v,y,s,w,eligible)["sets"],"second computation")
    return w,dict(eligible_by_empty_mask=len(valid),
                  best_per_row_relaxation_at_72={key(k):[str(g),key(b)] for k,(g,b) in bounds.items()},
                  always_positive_normal_totals=residual,
                  overlapping=ids[common].tolist(),required=limits,keys=ids[w].tolist(),
                  sha256=dig,all_floors={k:str(a) for k,a in scores.items()})


def robust_batch(v,y,s,ids,w):
    """Selection at one point with at most one observed match along a short path.

    All unqueried records remain free at issuance, regardless of how many
    matches are observed. After a second match the short-path budget no
    longer applies. No fixed choice of model identities is assumed here.
    """
    threshold=F(-1,100)
    target=(0,2,3)
    x=index(ids,2314)
    alt=index(ids,123)
    universe=tuple(range(len(v)))
    require(w[x] and w[alt],"first check and normal")
    def best_reply_profile(d,mode):
        # No match, or a match as helpful as possible in one of the classes.
        keep=np.ones(len(y),bool)
        if mode>=0:
            pool=np.flatnonzero(s&(y==mode))
            keep[pool[np.argmin(d[pool])]]=False
        cap=82-int(mode>=0)
        u=optima(d[keep],y[keep],s[keep],cap)
        return max(gap(u,r,cap-r) for r in range(cap+1))

    possible={}
    for i,j in permutations(universe,2):
        a,b,c=[best_reply_profile(v[i]-v[j],mode) for mode in (-1,0,1)]
        possible[i,j]=(a,max(b,c))
    maxima={}
    for z,label in enumerate(["no_match","one_match"]):
        def relax(k):
            worst=min((possible[i,j][z],key((i,j))) for i in k for j in universe if j not in k)
            return worst[0],key(k),worst[1]
        bound,k,pair=max(relax(k) for k in combinations(universe,3) if k!=target)
        require(bound<threshold, "a different set is possible within the budget")
        maxima[label]=[str(bound),k,pair]

    # If x is excluded, 80 other positive answers cannot certify the set.
    keep=np.arange(len(y))!=x
    u=optima((v[2]-v[5])[keep],y[keep],s[keep],80)
    forced=max(gap(u,r,80-r) for r in range(81))
    require(forced==F(-202,20145)<threshold,"adaptive lower bound")
    # The only possible set cannot qualify by 80 favourable answers if x
    # is open. If neither answer to a last question changes the chosen
    # set, the same set had to qualify before that question.

    def protected(i,j):
        # For each class and quota, lock the largest contributions. Remove
        # zero or one largest locked entry, then a worst free prefix.
        row=v[i]-v[j]
        axes=[]
        for c in (0,1):
            vec=sorted(map(int,row[s&(y==c)]),reverse=True)
            total=int(row[y==c].sum())
            n=int((y==c).sum())
            values=[]
            for lock in range(83):
                f=[]
                for miss in range(min(lock,1)+1):
                    num,den=total-sum(vec[:miss]),n-miss
                    for val in vec[lock:]:
                        if val*den<=num:
                            break
                        num,den=num-val,den-1
                    f.append(F(num,den))
                values.append(f)
            axes.append(values)
        def good(r,a):
            return min(x+y for g,x in enumerate(axes[0][r]) for h,y in enumerate(axes[1][a])
                       if g+h<=1)>=10*threshold
        return good

    primary,second=protected(2,5),protected(2,1)
    retained=[]
    normal=s&(y==0)
    for j in (5,1):
        z=v[2]-v[j]
        retained.append(int(z[y==0].sum()-np.maximum(0,z[normal]).sum()))
    shared=normal&(v[2]>v[5])&(v[2]>v[1])
    require(min(retained)>0 and shared.sum()==3,"positive contributions")
    quotas=[]
    for r in range(83):
        a=82-r
        if not primary(r,a):
            continue
        p,q=[min(t for t in range(83) if good(t,a)) for good in (primary,second)]
        needed=p+q-int(shared.sum())
        require(needed>r,"simultaneous coverage")
        quotas.append([r,a,p,q,needed])
    require([z[0] for z in quotas]==[10,11,12,13],"fixed splits")

    # Share 81 queries. Choose the last one from the first reply.
    ties=np.flatnonzero(s&(y==1)&(v[3]==v[5]))
    fixed=w.copy()
    fixed[ties[61:71]]=True
    ordinary=fixed.copy()
    ordinary[ties[70]]=False
    adverse=fixed.copy()
    adverse[alt]=False
    require(fixed.sum()==83 and np.array_equal(ordinary|adverse,fixed)
            and (fixed<=(s&(np.ptp(v,axis=0)>0))).all(),"witness union")
    def evidence(batch,negatives):
        rows={}
        for h in negatives:
            live=np.arange(len(y))!=h
            f=margins(v[:,live],y[live],(s&~batch)[live],target)
            require(len(f)==36 and min(f.values())>=threshold,"shortlist not certified")
            rows["none" if h==-1 else str(ids[h])]={k:str(u) for k,u in f.items()}
        return dict(checked=ids[batch].tolist(),patterns=len(rows),floors=rows,
                    worst=str(min(F(a) for r in rows.values() for a in r.values())))
    batch=evidence(fixed,[-1,*np.flatnonzero(fixed)])
    yes=evidence(ordinary,[-1,*np.flatnonzero(ordinary&keep)])
    no=evidence(adverse,[x])
    require((batch["patterns"],yes["patterns"],no["patterns"])==(84,82,1),"answer patterns")
    return dict(other_selections=maxima,match_of_2314_with_80=str(forced),
                positive_residuals=retained,conflicts=ids[shared].tolist(),quotas=quotas,
                static=batch,first_eligible=yes,first_ineligible=no)


def cap_bound(v,y,s,different):
    """Universal sufficient query budget for a revisable triple, whatever the replies."""
    fixed = (y==0)&~s
    possible = (y==0)&different
    rest = s&~different
    require(int(fixed.sum())==293 and int(possible.sum())==107 and int(different.sum())==224,"classes")
    require(np.all(y[rest]==0) and np.all(v[:,rest]==5) and int(rest.sum())==159,"consensus")
    peak = []
    for i,j in permutations(range(len(v)),2):
        d = v[i]-v[j]
        prefix = 0
        for k,a in enumerate([0]+sorted(d[possible].tolist(),reverse=True)):
            prefix += a
            peak.append((int(d[fixed].sum())+prefix,293+k,i+1,j+1))
    # Both orientations occur. For each number k of eligible, differing normals,
    # the prefix maximizes the count difference. Known consensus normals may
    # add to n, never to the numerator. This is a sufficient bound only.
    def check(u):
        z,d,n,i,j = max((F(u*d,20*n*(n+u)),d,n,i,j) for d,n,i,j in peak)
        return [str(z),d,n,i,j]
    bound = check(78)
    require(F(bound[0])==F(13,1310)<F(1,100), "midpoint bound")
    # Three fixed dominators of every member outside the first eight.
    dominance = {key((i,j)):str(row_floor(v[i]-v[j],y,s))
                 for i in (0,2,3) for j in range(8,15)}
    require(len(dominance)==21 and min(map(F,dominance.values()))==F(67,3675),"dominance")
    # If the midpoint ordering fails the tolerance, the two endpoints differ
    # by more than 0.2 in count-mean units and straddle [-0.1,0.1].
    u = 83
    bounds = {}
    for a,b in permutations(range(8),2):
        d=v[b]-v[a]
        bag=sorted(d[s & (y==1)].tolist(),reverse=True)
        fixed_sum=int(d[(~s)&(y==1)].sum())
        B=max(F(fixed_sum+sum(bag[:q]),134+q) for q in range(len(bag)+1))
        cases=[(F(u,n)*min(F(x,n+u),B-F(1,10)),n,x) for x,n,i,j in peak if (i,j)==(a+1,b+1)]
        require(len(cases)==108, "normal quotas")
        value,n,x=max(cases)
        bounds[key((a,b))]=[str(value),n,x,str(B)]
    largest,pair = max((F(row[0]),k) for k,row in bounds.items())
    require(largest==F(23489,118340)<F(1,5) and pair=="4,6","joint endpoint test")
    return dict(rows=len(peak), half_range_only=dict(queried=383-78, midpoint_error=bound,
                same_bound_with_79_unknown=check(79)),dominance=dominance,
                both_endpoints=bounds, maximum_pair=pair, queried=383-u)


def midpoint(v,y,s,checked,eligible):
    """Sort anew at this information state. Check the chosen triple at both endpoints."""
    present=(~s)|(checked&eligible)
    free=s&~checked
    require((y[free]==0).all() and (v[:,free]==5).all(),"only correct normal votes may remain")
    n=int((present&(y==0)).sum())
    a=int((present&(y==1)).sum())
    u=int(free.sum())
    nc=v[:,present&(y==0)].sum(axis=1)
    ac=v[:,present&(y==1)].sum(axis=1)
    # The +5u votes at the second endpoint shift every score equally.
    score=(2*n+u)*a*nc+2*n*(n+u)*ac
    chosen=tuple(sorted(map(int,np.argsort(-score,kind="stable")[:3])))
    bad=min((F(int(nc[i]-nc[j]),m)+F(int(ac[i]-ac[j]),a))/10
            for i in chosen for j in range(len(v)) if j not in chosen for m in (n,n+u))
    return dict(ranks=key(chosen),floor=str(bad))


def threshold_example(scores, y, s, ids, x, v):
    changed = (scores>=.501)
    new = (changed==y).sum(1)
    count = int((changed!=(scores>=.5)).sum())
    ordered = lambda u: np.argsort(-(251*u[:,y==0].sum(1)+559*u[:,y==1].sum(1)))+1
    require(count==13 and ordered(new).tolist()==list(range(1,16)), "shifted scores")
    two = optima(new[0]-new[5],y,s,2)
    best = max(gap(two,r,2-r) for r in range(3))
    extra = x.copy()
    extra[index(ids,16)] = True
    three = margins(new,y,s&~extra,(0,))
    require(best==F(-3,70720) and min(three.values())==F(57,70850) and int(extra.sum())==3,"threshold")
    retained = np.ones(len(y),bool)
    retest = []
    for number in (2314,501):
        retained[index(ids,number)] = False
        require(np.all(s[~retained]),"counterexample scope")
        u = v[:,retained]
        yy = y[retained]
        k = (yy==0).sum()
        a = (yy==1).sum()
        val = a*u[:,yy==0].sum(1)+k*u[:,yy==1].sum(1)
        retest.append([number,(np.argsort(-val)[:4]+1).tolist(),str(F(int(val[2]-val[3]),int(10*k*a)))])
    require(retest==[[2314,[1,2,4,3],"-7/349375"],[501,[1,2,3,4],"607/697500"]],"reversal")
    return dict(cutoff=0.501, changed=count, output_count=scores.size, best_two=str(best),
                three={k:str(g) for k,g in three.items()}, exclusion_sequence=retest)


def responses(v,y,s,different,plans,ids,panel,prox):
    """Use published G3/G4 generators. Reuse each mask for every policy and target."""
    all_cos = np.array([prox[u]["max_cos"] for u in ids])
    pool = np.flatnonzero(s)
    require(np.array_equal(pool,np.flatnonzero(all_cos>=.97)), "G3 universe")
    prob = 1/(1+np.exp((.98-all_cos[pool])/.008))
    sim = np.zeros(len(s),bool)
    sim[pool[np.argsort(-all_cos[pool],kind="stable")[:224]]] = True
    unanimous = np.flatnonzero(s & ~different)
    require(np.all((panel>=.5).any(axis=(0,1))[different])
            and np.all((panel<.5).any(axis=(0,1))[different]),"binary vote entropy support")
    require(np.all(panel[:,:,unanimous]<.5),"consensus predictions")
    out = {}
    for reg in ("G3","G4"):
        worlds = []
        for j in range(20):
            rng = np.random.Generator(np.random.PCG64(616100+j))
            keep = np.ones(len(y),bool)
            if reg=="G3":
                keep[pool] = rng.random(len(pool)) >= prob
            else:
                keep[rng.choice(pool,size=192,replace=False)] = False
            control = np.random.Generator(np.random.PCG64(861400+j)).random(len(y))
            rnd = np.zeros(len(y),bool)
            rnd[pool[np.argsort(-control[pool],kind="stable")[:224]]] = True
            masks = {**plans,"different":different,"similarity":sim,"random":rnd,"full":s,
                     "union_235":plans["170"]|different}
            check = {name:sufficient(v,y,s,b,keep) for name,b in masks.items()}
            # Recompute the 36 partial-answer floors by ascending retention.
            for name in ("73","170"):
                sel = masks[name]
                known = (~sel)|keep
                free = (s & ~sel)[known]
                g = margins(v[:,known],y[known],free,(0,1,2))
                require(str(min(g.values()))==check[name]["original_worst"][0],"dual evaluation")
            used = different.copy()
            last = check["different"]
            extra = 0
            while not last["sets"]:
                require(extra<76, "universal bound")
                used[unanimous[extra]] = True
                last = sufficient(v,y,s,used,keep)
                extra += 1
            used = different.copy()
            initial = midpoint(v,y,s,used,keep)
            require((F(initial["floor"])>=F(-1,100))==
                    (initial["ranks"] in check["different"]["sets"]), "endpoint test")
            current = initial
            added = 0
            while F(current["floor"])<F(-1,100):
                require(added<76 and added>=0,"midpoint budget")
                used[unanimous[added]]=True
                added += 1
                current=midpoint(v,y,s,used,keep)
            require(added>=extra,"midpoint before feasibility")
            a = int((keep & (y==1)).sum())
            b = int(keep.sum())-a
            score = a*v[:,keep&(y==0)].sum(1)+b*v[:,keep&(y==1)].sum(1)
            ranking = np.argsort(-score)
            require(score[ranking[2]]>score[ranking[3]], "ambiguous membership at completion")
            item = dict(index=j, failed={k:int((~keep & obs).sum()) for k,obs in plans.items()},
                        exclusion_indices=np.flatnonzero(~keep).tolist(), stages=check,
                        final_top_three=(ranking[:3]+1).tolist(), added_after_224=extra, issued=last["sets"][0],
                        midpoint_at_224=initial, midpoint_additional=added, midpoint_when_certified=current)
            worlds.append(item)
        any_ok = {k:sum(bool(w["stages"][k]["sets"]) for w in worlds) for k in masks}
        own_ok = {k:sum("1,2,3" in w["stages"][k]["sets"] for w in worlds) for k in masks}
        swaps = [w["index"] for w in worlds if "1,2,3" in w["stages"]["full"]["sets"]
                 and len({1,2,3} & set(w["final_top_three"]))==1]
        failures = [w["failed"]["170"] for w in worlds]
        extra = [(w["index"],w["added_after_224"]) for w in worlds if w["added_after_224"]]
        require(not any_ok["73"] and not any_ok["170"],"single batch failure")
        require(extra==([] if reg=="G3" else [(1,4),(10,6)]),"extra responses")
        require(swaps==([9,15] if reg=="G3" else []) and own_ok["full"]==(15 if reg=="G3" else 20),
                "fully observed")
        sets224=[w["stages"]["different"]["sets"] for w in worlds]
        trial=dict(alternative=sum("1,3,4" in picks for picks in sets224),
                   either=sum(bool({"1,2,3","1,3,4"}.intersection(picks)) for picks in sets224),
                   others_required=sum(bool(p) and not {"1,2,3","1,3,4"}.intersection(p) for p in sets224))
        require(trial["either"]+trial["others_required"]==any_ok["different"],"fixed choices")
        out[reg]=dict(any_counts=any_ok, original_counts=own_ok, changes_two_within_one_point=swaps,
                      choice_at_224=trial,
                      midpoint_at_224=sum(w["midpoint_additional"]==0 for w in worlds),
                      midpoint_max_extra=max(w["midpoint_additional"] for w in worlds),
                      extras=extra, negative_range_170=[min(failures),max(failures)], worlds=worlds)
    return out


def times(x):
    need = {tuple(q) for q in x["primary_pairs"]}
    indices = {i for i,s in enumerate(x["obligation_index"]) if tuple(map(int,s.split("/")[:2])) in need}
    require(len(indices)==102,"decision rows")
    out = {}
    for regime in ("G3","G4"):
        result = {}
        for name in ["PACE-VoI-Minimax-eps","Uncertainty-Sampling"]:
            events = {}
            for r in x["runs"]:
                if (r["regime"],r["policy"],r["eps"],r["objective"]) != (regime,name,.01,"joint"):
                    continue
                a = sorted(t for t,i,_ in r["pair_issuance"] if i in indices)
                require(len(a)==102 and a.count(0)==80, "initial conditions")
                b = min(t for t,model in r["top_issuance"])
                require(b==r["events"]["top1"] and a[91]==r["events"]["joint90"], "same path")
                events[r["seed"]] = [a[91], b, a[-1]]
            require(set(events)==set(range(20)), "paired seeds")
            groups = [events[s] for s in sorted(events)]
            result[name]=dict(mean=np.mean(groups,axis=0).tolist(),early=sum(t<=a for a,t,_ in groups),
                              by_seed=groups)
        mm=result["PACE-VoI-Minimax-eps"]
        require(mm["early"]==0 and mm["mean"][1]==(180.3 if regime=="G3" else 213.55), "leader timing")
        out[regime]=result
    return out


def transfer(x,results,v,y,s):
    """Evaluate historical nine-configuration requests on a different, fixed panel.

    All policies had at least 224 requests in the recorded joint runs. The
    eligibility answers are shared. Only the requests come from the smaller
    panel. Do not transplant its stopping times or its model decisions.
    """
    reports = {}
    for reg in results:
        entry = {}
        for name in x["policies"]:
            by_seed = {}
            for r in x["runs"]:
                if (r["regime"],r["policy"],r["eps"],r["objective"]) != (reg,name,.01,"joint"):
                    continue
                j = r["seed"]
                require(j not in by_seed, "duplicate prefix")
                sample = r["audits"][:224]
                require(len(set(sample))==224 and s[sample].all(),"complete prefix")
                checked = np.zeros(len(y),bool)
                checked[sample] = True
                keep = np.ones(len(y),bool)
                w = results[reg]["worlds"][j]
                keep[w["exclusion_indices"]] = False
                f = sufficient(v,y,s,checked,keep)
                by_seed[j] = f["sets"]
                if name in ("Similarity-Greedy","Random"):
                    k = {"Similarity-Greedy":"similarity","Random":"random"}[name]
                    require(f==w["stages"][k],"control mismatch")
            require(sorted(by_seed)==list(range(20)), "all recorded worlds")
            entry[name] = dict(number=sum(bool(a) for a in by_seed.values()),
                               by_world=[by_seed[j] for j in sorted(by_seed)])
        reports[reg]=entry
    return reports


def main():
    parser=ArgumentParser()
    parser.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    repo=parser.parse_args().repository.resolve()
    folder=repo/"results/suite_b_vision"
    files=[folder/"panels/expanded/inspec.npz",repo/"supplementary/figures/shortlist.json",
           folder/"forensics/exp_a_visual_forensics.json",repo/"results/suite_cde_calculus/E/active_trajectories.json.gz"]
    out={"inputs":{str(p.relative_to(repo)):sha256(p.read_bytes()).hexdigest() for p in files}}
    plans=json.loads(files[1].read_bytes())
    with np.load(files[0],allow_pickle=False) as z:
        ids,y,s=z["units"],z["y"].astype(np.int64),z["S3"].astype(bool)
        scores=z["p"][[z["models"].tolist().index(key) for key in plans["order"]]]
    require(scores.shape==(15,5,810) and np.bincount(y).tolist()==[559,251] and
            ids.tolist()==sorted(set(ids)) and int(s.sum())==383,"input panel")
    v=((scores>=.5)==y).sum(1)
    different=s & (np.ptp(v,axis=0)>0)
    w,out["choice_73"]=flexible(v,y,s,ids,different)
    out["one_adverse_budget"]=robust_batch(v,y,s,ids,w)
    out["any_replies"]=cap_bound(v,y,s,different)
    x=np.isin(ids,plans["top1"]["proposals"])
    out["examples"]=threshold_example(scores,y,s,ids,x,v)
    out["full_cost"]=sum({"coal_conveyor":2,"metallurgy":4,"oil_chemical":5,"power":3,"tunnel":4}[u.split("-")[0]]
                         +(2 if "Wheeled" in u else 1)+int(u.split("-")[-1])%3 for u in ids[s])
    require(out["full_cost"]==2151,"design prices")
    prox=json.loads(files[2].read_bytes())["datasets"]["inspec"]["cross_split"]["per_test_unit_proximity"]["all_train"]
    b=np.isin(ids,plans["tolerance"]["proposals"])
    require(int(b.sum())==170 and int((different&~b).sum())==65, "prior plan")
    out["one_match"]={label:one_match(v,y,s,batch,ids) for label,batch in (("73",w),("170",b))}
    out["scope_changes"]=scope_changes(v,y,s,ids,scores,plans["byte_sensitivity"]["removed"],{"73":w,"170":b})
    out["mixed_166"]=mixed_example(v,y,s,b,ids)
    out["rate_reductions_73"]=recall_range(v,y,s,w)
    out["responses"]=responses(v,y,s,different,{"73":w,"170":b},ids,scores,prox)
    with gzip.open(files[3],"rt") as f:
        bundle=json.load(f)
    require(ids.tolist()==bundle["unit_index"] and np.flatnonzero(s).tolist()==bundle["S3"],"replay order")
    out["joint_92_leader_102"]=times(bundle)
    out["joint_prefix_224_on_expanded_panel"]=transfer(bundle,out["responses"],v,y,s)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
