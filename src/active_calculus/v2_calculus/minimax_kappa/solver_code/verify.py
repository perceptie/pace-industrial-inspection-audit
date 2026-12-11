import json,itertools,time
from pathlib import Path
import numpy as np
from solvers import linear,f1curve
from auc import kernel,cert,exact_enum_rows
from prepare import read
def gate():
    rng=np.random.default_rng(20261201);cases=[];mx=0
    uu,yy,mm,_=read('inspec')
    for trial in range(50):
        n=24;s=np.arange(n)<16;budget=trial%6+1
        if trial%2:
            ix=rng.choice(len(yy),n,replace=False);y=yy[ix]
            ma,mb=rng.choice(list(mm),2,replace=False);a,b=mm[ma][:,ix],mm[mb][:,ix]
        else:
            y=rng.permutation(np.arange(n)%2);a,b=rng.uniform(size=(2,5,n))
        w=[]
        for k in range(budget+1):
            subs=list(itertools.combinations(range(16),k));batch=np.ones((len(subs),n),int)
            if k:batch[np.arange(len(subs))[:,None],np.asarray(subs)]=0
            w.extend(batch)
        w=np.array(w);w=w[(w@y>0)&(w@(1-y)>0)];checks={}
        def check(name,v,ends):
            err=float(np.max(abs(np.array([v.min(),v.max()])-ends)));assert err<1e-15,(trial,name,err);checks[name]=err
        for ns in (1,5):
            for pair in (False,True):
                for metric in ('BA','Brier','F1'):
                    if metric=='F1' and ns>1:continue
                    def actual(p):
                        h=(p[:ns]>=.5).astype(int);tp=w@(h*y).T;fp=w@(h*(1-y)).T
                        if metric=='BA':return .5*(1+tp/(w@y)[:,None]-fp/(w@(1-y))[:,None]).mean(1)
                        if metric=='F1':return (2*tp/((w@y)[:,None]+tp+fp)).mean(1)
                        return ((w@((p[:ns]-y)**2).T)/w.sum(1)[:,None]).mean(1)
                    v=actual(a)-(actual(b) if pair else 0)
                    if metric=='F1':ends=f1curve(y,a[0]>=.5,(b[0]>=.5) if pair else np.zeros(n,int),s,budget)
                    else:
                        def contrib(p):return (((p[:ns]>=.5)==y).mean(0) if metric=='BA' else ((p[:ns]-y)**2).mean(0))
                        d=contrib(a)-(contrib(b) if pair else 0)
                        ends=linear(y,d,s,metric,budget)
                    check(f'{metric}_{ns}_'+('gap' if pair else 'model'),v,ends[:,-1])
        h=kernel(y,a)-kernel(y,b);pos=w[:,y==1];neg=w[:,y==0]
        v=((pos@h)*neg).sum(1)/(10*pos.sum(1)*neg.sum(1))
        ex,vis,tm=exact_enum_rows(h,s[y==1],s[y==0],budget);check('AUROC_gap5',v,np.array(ex)/10)
        out,att=cert(h,s[y==1],s[y==0],10)
        assert out[0,budget]<=v.min()+1e-12<=att[0,budget]+2e-12 and att[1,budget]<=v.max()+1e-12<=out[1,budget]+2e-12
        mx=max(mx,*checks.values())
        cases.append(dict(trial=trial,source='real' if trial%2 else 'synthetic',budget=budget,worlds=len(w),checks=checks,auc_exact_nodes=vis,auc_exact_seconds=tm))
    return dict(seed=20261201,passed=True,max_abs_diff=mx,criterion='float64 < 1e-15',instances=cases)

if __name__=='__main__':
    Path('exp_minimax_verification.json').write_text(json.dumps(gate(),indent=1))

