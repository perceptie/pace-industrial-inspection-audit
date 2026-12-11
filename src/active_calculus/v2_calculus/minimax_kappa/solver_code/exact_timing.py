import time,json,itertools
from pathlib import Path
import numpy as np
from prepare import read
from integer_gate import exact_brier
def squared_units(p,y):
    # All finite float64 probabilities are dyadic. Work on exact signed residuals
    # relative to the class label, then align powers of two before summation.
    total=[0]*len(y);power=0
    for row in p:
        nd=[v.as_integer_ratio() for v in row];exp=max(d.bit_length()-1 for n,d in nd)
        if exp>power:total=[v<<(2*(exp-power)) for v in total];power=exp
        for j,((n,d),label) in enumerate(zip(nd,y)):
            offset=(n-d*int(label))<<(power-d.bit_length()+1);total[j]+=offset*offset
    return total,2*power
def exact_all_ba(y,d):
    size=[int((y==c).sum()) for c in (0,1)];tot=[d[y==c].sum() for c in (0,1)]
    sg=np.sign(tot[0]*size[1]+tot[1]*size[0])
    if not sg:return 'tie'
    rows=[]
    for c in (0,1):rows.append(sg*tot[c]-np.r_[np.int64(0),np.cumsum(np.sort(sg*d[y==c])[::-1][:-1],dtype=np.int64)])
    m,n=size;A,B=rows
    def reverse(k):
        i=np.arange(min(m,k+1));j=np.minimum(n-1,k-i)
        return np.any(A[i]*(n-j)+B[j]*(m-i)<0)
    if not reverse(m+n-2):return None
    lo=0;hi=m+n-2
    while lo<hi:
        mid=(lo+hi)//2
        if reverse(mid):hi=mid
        else:lo=mid+1
    return lo
def run():
    rng=np.random.default_rng(20261201);out={}
    for n in (810,10000,100000):
        if n==810:
            _,y,models,_=read('inspec');pairs=[(a,b) for a,b in itertools.combinations(models,2) if a.split(' / ')[0]!=b.split(' / ')[0]]
        else:
            y=rng.binomial(1,.31,n);l=rng.normal(size=(1,n));models={k:1/(1+np.exp(-(l+v*(2*y-1)+rng.normal(size=(5,n))))) for k,v in [('A',.7),('B',.55)]};pairs=[('A','B')]
        rr={};ms=np.ones(n,bool)
        for metric in ('BA','Brier'):
            t0=time.perf_counter()
            if metric=='BA':
                scores={k:((p>=.5)==y).sum(0) for k,p in models.items()};gaps=[scores[a]-scores[b] for a,b in pairs]
            else:
                scores={k:squared_units(p,y) for k,p in models.items()};gaps=[]
                for a,b in pairs:
                    x,px=scores[a];z,pz=scores[b];power=max(px,pz)
                    gaps.append([(j<<(power-px))-(k<<(power-pz)) for j,k in zip(x,z)])
            prep=time.perf_counter()-t0;times=[]
            for _ in range(7):
                t0=time.perf_counter();ans=[exact_all_ba(y,v) if metric=='BA' else exact_brier(v,y,ms) for v in gaps];times.append(time.perf_counter()-t0)
            if n==810:
                ref=json.load(open('integer_linear_gate.json'));want=[v['exact'] for v in ref if v['dataset']=='inspec' and v['metric']==metric and v['scope']=='all'];assert ans==want
            rr[metric]=dict(pairs=len(pairs),preparation_seconds=prep,median_seconds=np.median(times),times_seconds=times,kappa=ans)
        out[str(n)]=rr
    Path('exact_runtime.json').write_text(json.dumps(out))
if __name__=='__main__':run()

