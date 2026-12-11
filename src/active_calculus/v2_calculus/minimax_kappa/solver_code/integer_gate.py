from fractions import Fraction
from pathlib import Path
import json,itertools,numpy as np
from prepare import read
def integer_brier(p,y):
    values=[sum((Fraction.from_float(float(z))-int(c))**2 for z in vals) for c,vals in zip(y,p.T)]
    den=max(v.denominator for v in values);return [v.numerator*(den//v.denominator) for v in values],den
def exact_brier(d,y,s):
    total=sum(d);sg=1 if total>=0 else -1
    if total==0:return 'tie'
    allv=[]
    for c in (0,1):
        v=sorted([sg*d[i] for i in np.flatnonzero(s&(y==c))],reverse=True)
        allv+=v[:int((y==c).sum())-1]
    retained=abs(total)
    for k,val in enumerate(sorted(allv,reverse=True),1):
        retained-=val
        if retained<0:return k
    return None
def exact_ba(d,y,s):
    P=int(y.sum());N=len(y)-P;ap=sum(map(int,d[y==1]));an=sum(map(int,d[y==0]))
    b=ap*N+an*P
    if b==0:return 'tie'
    sg=1 if b>0 else -1
    def rows(c,size,base):
        sel=sorted([sg*int(z) for z in d[s&(y==c)]],reverse=True)[:size-1]
        return sg*base-np.r_[np.int64(0),np.cumsum(sel,dtype=np.int64)]
    p=rows(1,P,ap);n=rows(0,N,an);mn=N-np.arange(len(n));best=len(y)+1
    for i,v in enumerate(p):
        neg=np.flatnonzero(v*mn+n*(P-i)<0)
        if len(neg):best=min(best,i+int(neg[0]))
    return None if best>len(y) else best
if __name__=='__main__':
    audits=[]
    for ds in ['inspec','MPDD','AeBAD']:
        u,y,m,ss=read(ds);res=json.load(open(ds+'_anchored.json'));outs={n:integer_brier(p,y) for n,p in m.items()}
        for pair in res['pairs']:
            a,b=pair['a'],pair['b'];v,den=outs[a];w,den2=outs[b];D=max(den,den2)
            dl=[x*(D//den)-z*(D//den2) for x,z in zip(v,w)];da=(((m[a]>=.5)==y).astype(int)-((m[b]>=.5)==y).astype(int)).sum(0)
            for s,mask in ss.items():
                for met,k in [('Brier',exact_brier(dl,y,mask)),('BA',exact_ba(da,y,mask))]:
                    old=pair['exclusion'][s][met];reported='tie' if old['kappa'] is None else old['kappa'][0]
                    audits.append(dict(dataset=ds,a=a,b=b,scope=s,metric=met,exact=k,float64=reported))
    Path('integer_linear_gate.json').write_text(json.dumps(audits));print('differences',sum(v['exact']!=v['float64'] for v in audits),flush=True)

