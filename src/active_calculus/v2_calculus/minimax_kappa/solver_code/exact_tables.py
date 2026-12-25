"""Exact nominal scores, budgeted class prefixes and the complete RGB BA order."""
import itertools,math
from fractions import Fraction as Q
import numpy as np
from integer_gate import integer_brier

def outward(x,upper):
    f=float(x)
    if (Q(f)<x if upper else Q(f)>x):f=math.nextafter(f,math.inf if upper else -math.inf)
    return f

def ba(y,d,s,k,sg=1):
    # Fix a positive deletion quota. For the other class take its best
    # prefix over all admissible quotas. A class must retain at least one unit.
    values=[];orders=[];prefix=[]
    for c in (0,1):
        ix=np.flatnonzero(y==c);eligible=sorted(ix[s[ix]].tolist(),key=lambda i:-sg*int(d[i]))[:min(k,len(ix)-1)]
        num=sg*int(d[ix].sum());v=[Q(num,10*len(ix))]
        for j,i in enumerate(eligible,1):num-=sg*int(d[i]);v.append(Q(num,10*(len(ix)-j)))
        values.append(v);orders.append(eligible);best=0;pp=[]
        for i,q in enumerate(v):
            if q<v[best]:best=i
            pp.append(best)
        prefix.append(pp)
    a,b=values;i,j=min(((i,prefix[1][min(len(b)-1,k-i)]) for i in range(len(a))),key=lambda ij:a[ij[0]]+b[ij[1]])
    return sg*(a[i]+b[j]), sorted(orders[0][:i]+orders[1][:j])

def brier(y,d,den,s,k,sg):
    ids=[]
    for c in (0,1):
        ix=np.flatnonzero(y==c)
        ids.extend(sorted(ix[s[ix]].tolist(),key=lambda i:-sg*d[i])[:len(ix)-1])
    ids=sorted(ids,key=lambda i:-sg*d[i])[:k]
    num=sg*sum(d);best=Q(num,den*len(y));jbest=0
    for j,i in enumerate(ids,1):
        num-=sg*d[i];v=Q(num,den*(len(y)-j))
        if v<best:best=v;jbest=j
    return sg*best,sorted(ids[:jbest])

def hasse(npz):
    y=npz['y'];models=npz['models'].tolist();h=(npz['p']>=.5)==y
    nodes=[m for m in models if not m.startswith('Leaked')]
    exact=[];edges=set();cross=[]
    for a,b in itertools.combinations(nodes,2):
        d=h[models.index(a)].sum(0)-h[models.index(b)].sum(0)
        l,u=[ba(y,d,npz['S1'],int(npz['S1'].sum()),sg)[0] for sg in (1,-1)]
        row=dict(a=a,b=b,lower=str(l),upper=str(u));exact.append(row)
        if l>0:edges.add((a,b))
        if u<0:edges.add((b,a))
        if a.split(' / ')[0]!=b.split(' / ')[0]:cross.append(row)
    covers=sorted((a,b) for a,b in edges if not any((a,z) in edges and (z,b) in edges for z in nodes))
    assert len(exact)==36 and len(edges)==35 and len(cross)==34
    lp=next(r for r in exact if 'Frozen-LP' in r['a'] and 'Frozen-LP' in r['b'])
    assert [Q(lp[k]) for k in ('lower','upper')]==[Q(14503,1385520),Q(6347,362940)]
    ft=next(r for r in exact if r['a'].startswith('ResNet-18-FT') and r['b'].startswith('ResNet-18-FT'))
    full_ft=dict(a=ft['b'],b=ft['a'],lower=str(-Q(ft['upper'])),upper=str(-Q(ft['lower'])))
    assert Q(full_ft['lower'])>0 and (lp['a'],lp['b']) in covers
    assert (lp['a'],'ResNet-50-FT / frame') not in covers
    return dict(nodes=nodes,counts=dict(pairs=36,strict=35),intervals=exact,same_backbone=[lp,full_ft],strict_direct=sorted(map(list,edges)),
                hasse_covers=list(map(list,covers)),distinct_model=dict(pairs=34,strict=sum(Q(r['lower'])>0 or Q(r['upper'])<0 for r in cross)))

