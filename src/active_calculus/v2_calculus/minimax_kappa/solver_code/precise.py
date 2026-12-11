import numpy as np
from integer_gate import integer_brier,exact_ba,exact_brier
from prepare import read
from solvers import points
def tables(ds,obj):
    u,y,m,ss=read(ds);loss={k:integer_brier(v,y) for k,v in m.items()}
    correct={k:((v>=.5)==y).sum(0) for k,v in m.items()}
    out={}
    for r in list(obj['single_models'].values())+obj['pairs']:
        a,b=r['a'],r['b'];v,den=loss[a];scale=den
        if b:
            w,den2=loss[b];scale=max(den,den2);v=[p*(scale//den)-q*(scale//den2) for p,q in zip(v,w)]
        da=correct[a]-(correct[b] if b else 0)
        for sk,s in ss.items():
            B=int(s.sum())
            for metric,d in [('BA',da),('Brier',v)]:
                curves=[]
                for sg in (1,-1):
                    rows=[];rem=[]
                    for c in (0,1):
                        ix=np.flatnonzero(y==c);n=len(ix)
                        vals=sorted([sg*int(d[i]) for i in ix if s[i]],reverse=True)[:n-1]
                        if metric=='BA':
                            tot=sg*int(np.sum(da[ix]))
                            rows.append((tot-np.r_[np.int64(0),np.cumsum(vals,dtype=np.int64)])/(5*(n-np.arange(len(vals)+1))))
                        else:rem.extend(vals)
                    if metric=='BA':
                        x,z=rows;vv=np.full(B+1,np.inf)
                        for k,val in enumerate(x):np.minimum(vv[k:k+len(z)],.5*(val+z),out=vv[k:k+len(z)])
                        curves.append(sg*np.minimum.accumulate(vv))
                    else:
                        actual=sg*sum(d);size=len(y);num=actual;dn=size;vals=[sg*num/(5*scale*dn)]
                        for val in sorted(rem,reverse=True):
                            actual-=val;size-=1
                            if actual*dn<num*size:num,dn=actual,size
                            vals.append(sg*num/(5*scale*dn))
                        curves.append(np.pad(vals,(0,B+1-len(vals)),mode='edge'))
                curve=np.stack(curves);out[a,b,sk,metric]=curve
                entry=r['exclusion'][sk][metric];entry['baseline']=float(curve[0,0]);entry['budgets']=points(curve,curve)
                if b:
                    k=exact_ba(da,y,s) if metric=='BA' else exact_brier(d,y,s)
                    entry['kappa']=None if k=='tie' else [k,k];entry['status']='baseline_tie' if k=='tie' else 'certified_no_strict_reversal' if k is None else 'exact_finite'
    return out

