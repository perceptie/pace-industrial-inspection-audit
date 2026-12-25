import json,itertools
from pathlib import Path
import numpy as np
from auc import kernel,cert
from prepare import read
from worlds import missing,metrics,merge
from fworld import FWorld
from merge_auc import QWorld
from milp import kappa_auc
from solvers import linear
def extra_checks():
    rng=np.random.default_rng(77231);reports=[]
    for it in range(12):
        y=np.array([0]*6+[1]*6);groups=[[0,1],[2,3],[4],[5],[6,7,8],[9,10],[11]]
        models=rng.integers(0,5,(2,5,12))/4
        A,B=models;h=kernel(y,A)-kernel(y,B);f=FWorld(y,(A>=.5).astype(int),(B>=.5).astype(int),groups,True)
        q=QWorld(y,h/10,groups);g=[z for z in groups if len(z)>1];err=0
        for b in range(5):
            values=[]
            for k in range(b+1):
                for sub in itertools.combinations(g,k):
                    w=np.ones(len(y))
                    for z in sub:w[z]=1/len(z)
                    m1,m2=metrics(y,A,w),metrics(y,B,w)
                    values.append([m1[z]-m2[z] for z in ['BA','Brier','F1','AUROC']])
            values=np.array(values)
            for j,v in enumerate([((A>=.5)==y).mean(0)-((B>=.5)==y).mean(0),((A-y)**2).mean(0)-((B-y)**2).mean(0)]):
                ends=merge(y,v,groups,['BA','Brier'][j])[:,b];err=max(err,abs(ends[0]-values[:,j].min()),abs(ends[1]-values[:,j].max()))
            for sg in (1,-1):
                lo,best,n=f.search(b,sg,sg*f.base,50000);target=(sg*values[:,2]).min()
                err=max(err,abs(lo-target),abs(best-target))
                lo,best=q.interval(b,sg);target=(sg*values[:,3]).min()
                err=max(err,abs(lo-target),abs(best-target))
        mask=np.arange(len(y))%3!=0;f=FWorld(y,(A>=.5).astype(int),(B>=.5).astype(int),mask,False)
        bf=[]
        for k in range(4):
            for ids in itertools.combinations(np.flatnonzero(mask),k):
                w=np.ones(len(y));w[list(ids)]=0
                bf.append(metrics(y,A,w)['F1']-metrics(y,B,w)['F1'])
        for sg in (1,-1):
            lo,best,n=f.search(3,sg,sg*f.base,1000000);err=max(err,abs(lo-min(sg*np.array(bf))),abs(best-min(sg*np.array(bf))))
        # All 1- and 2-unit completion assignments on a ternary score grid; endpoint ties included.
        out=missing(y,A,B,2);vals={m:[] for m in out}
        for k in range(3):
            for new in itertools.product(itertools.product([0,1],[0.,.5,1.],[0.,.5,1.]),repeat=k):
                yy=np.r_[y,[t[0] for t in new]].astype(int);v=[]
                for p,i in [(A,1),(B,2)]:
                    pp=np.c_[p,np.tile([t[i] for t in new],(5,1))];v.append(metrics(yy,pp,np.ones(len(yy))))
                for met in out:vals[met].append(v[0][met]-v[1][met])
        for met,z in vals.items():err=max(err,abs(min(z)-out[met][0,2]),abs(max(z)-out[met][1,2]))
        # Verify the exact integer MILP reversal budget against direct deletion worlds.
        if h.sum():
            mat=h if h.sum()>0 else -h;found=None
            for k in range(int(mask.sum())+1):
                for ids in itertools.combinations(np.flatnonzero(mask),k):
                    keep=np.ones(len(y),bool);keep[list(ids)]=False
                    p=keep[y==1];n=keep[y==0]
                    if p.any() and n.any() and mat[np.ix_(p,n)].sum()<0:found=k;break
                if found is not None:break
            kk,info=kappa_auc(mat,mask[y==1],mask[y==0],[1,None],3.)
            assert kk==[found,found],(it,found,kk)
        assert err<1e-12,(it,err)
        reports.append(dict(instance=it,max_error=err))
    return reports
def top():
    u,y,mm,ss=read('inspec');ms=sorted((m for m in mm if not m.startswith('Leaked')),key=lambda m:-metrics(y,mm[m],np.ones(len(y)))['BA'])
    out={}
    for name,s in ss.items():
        edges=[]
        for i,a in enumerate(ms[:3]):
            for b in ms[i+1:]:
                d=(((mm[a]>=.5)==y).astype(int)-((mm[b]>=.5)==y).astype(int)).sum(0)
                v=linear(y,d/5,s,'BA');hits=np.flatnonzero(v[0]<-1e-12)
                ids=None
                if len(hits):
                    k=int(hits[0])
                    idx=[np.array(sorted(np.flatnonzero(s&(y==z)),key=lambda j:-d[j]),int) for z in [0,1]]
                    for k0 in range(max(0,k-len(idx[1])),min(k,len(idx[0]))+1):
                        sel=np.r_[idx[0][:k0],idx[1][:k-k0]];keep=np.ones(len(y),bool);keep[sel]=False
                        if not keep[y==0].any() or not keep[y==1].any():continue
                        value=.1*(d[keep&(y==0)].mean()+d[keep&(y==1)].mean())
                        if value< -1e-12:ids=[u[j] for j in sel];break
                    assert ids is not None
                edges.append(dict(a=a,b=b,kappa=len(ids) if ids is not None else None,removed_units=ids))
        def smallest(es):return min([v['kappa'] for v in es if v['kappa'] is not None],default=None)
        out[name]=dict(top1=smallest([v for v in edges if v['a']==ms[0]]),top3_membership=smallest([v for v in edges if v['b'] not in ms[:3]]),witnesses=edges)
    return out
if __name__=='__main__':
    Path('top.json').write_text(json.dumps(top()))
    Path('extra_gate.json').write_text(json.dumps(extra_checks()))

