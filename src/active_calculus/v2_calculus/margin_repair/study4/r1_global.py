"""Global exact adverse F1 minima and one explicit violation per indispensable lock."""
import argparse, json, sys
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'minimax_kappa/solver_code'))
from integer_gate import integer_brier
from recertify_f1 import gap
SD=1<<32

def minimum(y,A,B,fixed):
    # Variables count retained, indistinguishable prediction signatures.
    ix=np.flatnonzero(~fixed);h=np.r_[A,B].astype(int)
    sig,inv,counts=np.unique(np.r_[y[None,:],h][:,ix].T,axis=0,return_inverse=True,return_counts=True)
    yy=sig[:,0];tp=sig[:,1:]*yy[:,None];err=(sig[:,1:]!=yy[:,None]).astype(int)
    base_t=(h[:,fixed]*y[fixed]).sum(1);base_e=(h[:,fixed]!=y[fixed]).sum(1)
    assert y[fixed].min()==0 and y[fixed].max()==1
    sign=np.repeat([1,-1],5);nodes=0;best=None;witness=None
    def objective(T,E):
        return sum(Q(int(s*2*t),int(2*t+e)) for t,e,s in zip(T,E,sign))/5
    def visit(lo,hi):
        nonlocal nodes,best,witness
        nodes+=1
        while True:
            tl=base_t+lo@tp;th=base_t+hi@tp;el=base_e+lo@err;eh=base_e+hi@err
            at=objective(tl,el)
            if best is None or at<best:best,witness=at,lo.copy()
            lower=sum(Q(2*int(tl[k]),int(2*tl[k]+eh[k])) if sign[k]>0 else -Q(2*int(th[k]),int(2*th[k]+el[k])) for k in range(10))/5
            if lower>=best:return
            dl=2*tl+el;dh=2*th+eh
            # Increment for adding a TP is 2E/[D(D+2)], for an error
            # -2T/[D(D+1)]. Directed integer division encloses every term.
            ll=[(-2*th*SD)//(dl*(dl+1)),(2*el*SD)//(dh*(dh+2))]
            uu=[-((2*tl*SD)//(dh*(dh+1))),-((-2*eh*SD)//(dl*(dl+2)))]
            for i in (0,1):
                ll[i],uu[i]=np.where(sign>0,ll[i],-uu[i]),np.where(sign>0,uu[i],-ll[i])
            a=err@ll[0]+tp@ll[1];b=err@uu[0]+tp@uu[1];active=lo<hi
            up=active&(a>=0);down=active&~up&(b<=0)
            if np.any(up|down):
                hi[up]=lo[up];lo[down]=hi[down];continue
            if not active.any():return
            i=np.argmax((hi-lo)*(b-a));mid=(lo[i]+hi[i])//2
            right=lo.copy();right[i]=mid+1;visit(right,hi.copy());hi[i]=mid
    visit(np.zeros_like(counts),counts.copy())
    deleted=sorted(int(i) for j,keep in enumerate(witness) for i in ix[inv==j][keep:])
    assert gap(y,A,B,deleted)==best
    return best,deleted,nodes

def compute():
    d=json.loads((ROOT/'margin_repair/part_b_margin_repair.json').read_bytes())
    npz=np.load(ROOT/'minimax_kappa/inspec.npz');y=npz['y'].astype(int);pred=npz['p'];hard=(pred>=.5).astype(int)
    ids=np.flatnonzero(npz['S3']);assert ids.tolist()==d['suspect_indices']
    loss=[integer_brier(p,y) for p in pred]
    @lru_cache(None)
    def linear(o):
        i,j,m=o.split('/');i=int(i);j=int(j);s=d['winner_direction'][o]
        if m=='BA':
            raw=s*((hard[i]==y).sum(0)-(hard[j]==y).sum(0));den=5;cls=y
        else:
            a,da=loss[i];b,db=loss[j];D=max(da,db)
            raw=np.array([s*(v*(D//db)-u*(D//da)) for u,v in zip(a,b)],dtype=object);den=5*D;cls=np.zeros_like(y)
        return [(np.flatnonzero(cls==c),np.array(sorted(np.flatnonzero(cls==c),key=raw.__getitem__)),raw,den) for c in np.unique(cls)]
    def adverse(o,fixed,need_world=True):
        if not o.endswith('/F1'):
            total=Q(0);dele=[];groups=linear(o)
            for ix,ordered,raw,den in groups:
                optional=ordered[~fixed[ordered]];locked=ix[fixed[ix]]
                num=int(raw[locked].sum());count=len(locked)
                for j,k in enumerate(optional):
                    v=int(raw[k])
                    if v*count>=num:
                        if need_world:dele.extend(optional[j:].tolist())
                        break
                    num+=v;count+=1
                total+=Q(num,den*count)
            return total/len(groups),sorted(dele),0
        i,j=map(int,o.split('/')[:2])
        if d['winner_direction'][o]<0:i,j=j,i
        return minimum(y,hard[i],hard[j],fixed)
    cert=[];minimal=[]
    for row in d['cases']:
        if row['bundle']!='BA+Brier+F1':continue
        tau=Q(1,10**9)-Q(str(row['eps']))
        for method,item in row['methods'].items():
            v=item['verification'];fixed=~npz['S3'];fixed[ids[v['x']]]=True
            common=dict(cost_model=row['cost_model'],eps=row['eps'],method=method)
            for o in d['obligations']:
                if not o.endswith('/F1'):continue
                m,w,n=adverse(o,fixed)
                assert m==Q(v['rational_margins'][o]),(common,o,m,v['rational_margins'][o])
                cert.append(dict(**common,obligation=o,threshold=str(tau),satisfied=m>=tau,
                                 global_lower=str(m),attained_upper=str(m),deleted=w,nodes=n))
            if method!='PACE-MarginRepair-Greedy':continue
            order=sorted(d['obligations'],key=lambda o:(o.endswith('/F1'),Q(v['rational_margins'][o])))
            tests=[]
            for i in v['x']:
                fixed[ids[i]]=False
                for o in order:
                    m,w,n=adverse(o,fixed)
                    if m<tau:
                        assert ids[i] in w and not fixed[w].any()
                        tests.append(dict(unlock=i,obligation=o,deleted=w,exact_margin=str(m)));break
                else:raise AssertionError(('removable lock',i,common))
                fixed[ids[i]]=True
            minimal.append(dict(**common,locks=len(tests),witnesses=tests))
    assert len(cert)==192 and len(minimal)==8
    return dict(indexing='deleted = NPZ unit indices; unlock = zero-based index into suspect_indices',certificates=cert,inclusion_minimality=minimal)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--write',action='store_true');opt=arg.parse_args()
    p=ROOT/'margin_repair/r1_m02_f1_global_certs.json';result=compute()
    if opt.write:p.write_text(json.dumps(result,separators=(',',':')))
    else:assert result==json.loads(p.read_bytes())
    rows=result['certificates'];print('PASS',len(rows),'exact global minima;',sum(r['satisfied'] for r in rows),'satisfy threshold;',sum(r['locks'] for r in result['inclusion_minimality']),'indispensable locks')

