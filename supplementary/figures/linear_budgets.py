"""Linear BA budget calculation after aggregating correct-seed counts.

Both ends of the sorted candidate list are scanned only once. The forward
profile concerns at most b exclusions. The reverse profile concerns exactly
r favourable confirmations, with no cap on the remaining exclusions.
"""
from fractions import Fraction as Q


def profiles(d, candidates, seeds):
    if seeds<1 or len(d)!=len(candidates) or not len(d):
        raise ValueError('Invalid class or seed count')
    hist = [0]*(2*seeds+1)
    n, total, optional = len(d), 0, 0
    for x, free in zip(d,candidates):
        val = int(x)
        if val!=x or abs(val)>seeds:
            raise ValueError('Expected a difference in correct seed counts')
        total += val
        if free:
            hist[val+seeds] += 1
            optional += val
    # Lowest contribution first. Index m-1-r is the next record to confirm.
    v = [h-seeds for h,k in enumerate(hist) for _ in range(k)]
    m = len(v)
    forward = [Q(total,n)]
    a = total
    for j in range(1,min(m,n-1)+1):
        a -= v[m-j]
        forward.append(min(forward[-1],Q(a,n-j)))

    # Retain immutable entries and any low optional entries that lower the
    # mean. The minimal number of low entries never decreases until the
    # two ends meet. Nonempty classes are necessary even with no anchors.
    s, count, low = total-optional, n-m, 0
    reverse = []
    for r in range(m+1):
        while low < m-r and (count==0 or v[low]*count<s):
            s += v[low]
            count += 1
            low += 1
        reverse.append(Q(s,count))
        if low == m-r:
            if (s,count)!=(total,n):
                raise ArithmeticError('Class total at meeting point')
            reverse.extend([reverse[-1]]*(m-r))
            break
        s += v[m-1-r]
        count += 1
    if len(reverse)!=m+1 or reverse[0]!=forward[-1] or reverse[-1]!=forward[0]:
        raise ArithmeticError('Profile endpoints')
    return forward,reverse


def crossing(a,b,ok):
    """Find the cheapest feasible split when larger indices preserve ok."""
    j = len(b)
    best = None
    for i,x in enumerate(a):
        while j and ok(x+b[j-1]):
            j -= 1
        if j<len(b):
            # At the minimum size prefer the greatest floor, then fewer normals.
            key = (i+j,-(x+b[j]),i,j)
            if best is None or key<best:
                best = key
    return best


def solve(y,screen,diff,seeds):
    if len(y)!=len(screen) or len(y)!=len(diff) or not ((y==0)|(y==1)).all():
        raise ValueError('Binary population required')
    (a,u),(b,v) = [profiles(diff[y==c],screen[y==c],seeds) for c in (0,1)]
    weak = crossing(a,b,lambda x:x<=0)
    strict = crossing(a,b,lambda x:x<0)
    plan = crossing(u,v,lambda x:x>0)
    if plan is None:
        raise ValueError('Orient a strict nominal lead first')
    size,neg,i,j = plan
    prior = max((x+v[size-1-h] for h,x in enumerate(u) if 0<=size-1-h<len(v)),default=None)
    return dict(kappa_le=None if weak is None else weak[0],kappa=None if strict is None else strict[0],
                confirmations=size,normal=i,anomalous=j,unrestricted=(u[0]+v[0])/(2*seeds),
                floor=-neg/(2*seeds),previous=None if prior is None else prior/(2*seeds))
