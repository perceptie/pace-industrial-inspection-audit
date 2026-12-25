import ctypes,time,json
from pathlib import Path
import numpy as np
from fworld import FWorld,ia,arr,I
from milp import MILP
from prepare import read
from analyze import status
fn=ctypes.CDLL(str(Path(__file__).with_name('oracle.so'))).oracle;fn.argtypes=[I,I,I,I,ia,ia,ia,ia,arr,ia,arr];fn.restype=None
def solve(f,B,seconds,deep=False,target=0.,filtering=False,fixing=False):
    h=f.d-f.c;W=f.w
    av=lambda sign: np.average(h[W*sign>0],axis=0,weights=np.abs(W[W*sign>0])) if (W*sign>0).any() else np.zeros(len(f.n))
    cat=(4*f.c+2*(av(1)>=.5)+(av(-1)>=.5)).astype('i4')
    n=f.n;cap=np.bincount(cat,weights=n,minlength=8).astype('i4')
    masks=(np.arange(2**len(W))[:,None]&(1<<np.arange(len(W))))!=0
    t0=time.monotonic();best=f.base;visited=0
    def visit(lo,hi,cat=cat,depth=0,inherited=None):
        nonlocal best,visited
        visited+=1;hi=np.minimum(hi,B-lo.sum()+lo).astype('i4')
        if (hi<lo).any():return True
        vl=np.zeros(len(n),dtype='i4') if inherited is None else inherited[0].copy();vu=n.copy() if inherited is None else inherited[1].copy()
        def setup():
            offset=np.bincount(cat,weights=vl,minlength=len(lo)).astype('i4')
            left=B-int(vl.sum());newn=vu-vl
            low=np.maximum(0,lo-offset);high=np.minimum(hi-offset,np.bincount(cat,weights=newn,minlength=len(lo)).astype('i4'))
            return left,newn,low,high
        left,newn,low,high=setup()
        if np.any(low>high) or sum(low)>left:return True
        def pick(cost):
            cost=np.ascontiguousarray(np.atleast_2d(cost),float)
            x=np.empty(cost.shape,'i4');v=np.empty(len(x))
            left,newn,low,high=setup()
            fn(len(x),len(n),len(lo),left,newn,cat,low,high,cost.ravel(),x.ravel(),v);return x+vl,v+cost@vl
        dl=np.maximum(1,f.D+pick(-f.d)[1]);du=f.D-pick(f.d)[1]
        q=W/np.where(masks,dl,du)
        def value(x):
            return 2*(f.T-f.t@x)/np.maximum(1,f.D-f.d@x)
        def valid(x):return x@f.c<=f.P and x@(1-f.c)<=f.N
        x=pick(np.zeros(len(n)))[0][0];ref=value(x)
        for _ in range(12):
            v=(W/np.maximum(1,f.D-f.d@x))@(ref[:,None]*f.d-2*f.t);xp=pick(v)[0][0];new=value(xp)
            if valid(xp):best=min(best,W@new)
            if W@new>=W@ref-1e-12:break
            ref=new;x=xp
        if best<target-1e-12:return False
        lp=MILP();alpha=[lp.var(0,1) for _ in W];z=lp.var(-4,4,-1);anchors=[]
        for it in range(25 if deep and np.all(hi==lo) else 7):
            coeff=q@(ref[:,None]*f.d-2*f.t);xx,c=pick(coeff);const=W@ref+q@(2*f.T-ref*f.D);lb=const+c
            if fixing and it>=1 and lb.min()<=target+1e-11:
                from fixing import domain
                left,newn,low,high=setup()
                live=lb<=target+1e-10
                L,U=domain(newn,cat,low,high,left,coeff[live],xx[live]-vl,const[live],target,coeff[live]@vl)
                if L is None:return True
                if np.any(L>0) or np.any(U<newn):
                    vu=vl+U;vl=vl+L
                    left,newn,low,high=setup()
                    if np.any(low>high) or sum(low)>left:return True
                    dl2=np.maximum(1,f.D+pick(-f.d)[1]);du2=f.D-pick(f.d)[1]
                    dl=np.maximum(dl,dl2);du=np.minimum(du,du2)
                    q=W/np.where(masks,dl,du)
                    coeff=q@(ref[:,None]*f.d-2*f.t);xx,c=pick(coeff);const=W@ref+q@(2*f.T-ref*f.D);lb=const+c
            if filtering and it>=2 and lb.min()<=target+1e-11:
                from conditional import tighten_D
                dl2,du2=tighten_D(f,B,cat,lo,hi,const,coeff,np.flatnonzero(lb<=target+1e-10),dl,du,target)
                if np.any(dl2>dl+1e-5) or np.any(du2<du-1e-5):
                    dl,du=dl2,du2;q=W/np.where(masks,dl,du);coeff=q@(ref[:,None]*f.d-2*f.t);xx,c=pick(coeff);const=W@ref+q@(2*f.T-ref*f.D);lb=const+c
            if lb.min()>target+1e-11:return True
            order=np.argsort(lb)[:48];xx=xx[order];qq=q[order]
            dd=f.D-xx@f.d.T;tt=f.T-xx@f.t.T
            ok=(xx@f.c<=f.P)&(xx@(1-f.c)<=f.N)
            if ok.any():best=min(best,float(np.min((2*tt[ok]/dd[ok])@W)))
            if best<target-1e-12:return False
            anchors.extend(xx[:2])
            for vv,const in zip(W-qq*dd,(qq*2*tt).sum(1)):
                lp.row(-np.inf,const,[(z,1)]+[(i,-v) for i,v in enumerate(vv)])
            sol=lp.solve(.5).getSolution()
            if not sol.value_valid:break
            ref=np.array(sol.col_value[:len(W)])
        if time.monotonic()-t0>=seconds:return None
        counts=np.array([np.bincount(cat,weights=x,minlength=len(lo)) for x in anchors+[x]])
        lo=np.maximum(lo,np.bincount(cat,weights=vl,minlength=len(lo)).astype('i4'))
        hi=np.minimum(hi,np.bincount(cat,weights=vu,minlength=len(hi)).astype('i4'))
        span=hi-lo
        if (span<0).any() or sum(lo)>B:return True
        if not span.max():
            if not deep or depth>=5:return None
            # Split one fixed parent class by a seed prediction. Exact child quotas sum
            # to the parent quota. Their union is the full parent allocation.
            choices=[]
            for j in range(len(lo)):
                group=cat==j;goal=lo[j];size=n[group].sum()
                if goal==0 or goal==size:continue
                for v in h:
                    children=group & (v>0);n1=n[children].sum();n0=size-n1
                    start=max(0,goal-n0);end=min(goal,n1)
                    if end>start:choices.append((min(end-start,15),-abs(end-start-10),j,start,end,children))
            if not choices:return None
            *_,j,start,end,children=max(choices,key=lambda item:item[:2])
            cc=cat.copy();cc[children]=len(lo)
            for k in range(start,end+1):
                sub=np.r_[lo,k].astype('i4');sub[j]-=k
                val=visit(sub,sub.copy(),cc,depth+1,(vl,vu))
                if val is not True:return val
            return True
        i=np.argmax(np.minimum(span,1+np.ptp(counts,axis=0))*np.sqrt(span))
        mid=(lo[i]+hi[i])//2;lh=hi.copy();lh[i]=mid;rl=lo.copy();rl[i]=mid+1
        first=visit(lo,lh,cat,depth,(vl,vu))
        if first is not True:return first
        return visit(rl,hi,cat,depth,(vl,vu))
    out=visit(np.zeros(8,'i4'),cap)
    return out,best,visited
if __name__=='__main__':
    for ds in ('MPDD','AeBAD','inspec'):
        u,y,m,ss=read(ds);d=json.load(open(ds+'_cells.json'))
        for p in d['pairs']:
            v=p['exclusion']['all']['F1']
            if v.get('status')!='bounded':continue
            a,b=[(m[k]>=.5).astype(int) for k in (p['a'],p['b'])]
            if v['baseline']<0:a,b=b,a
            f=FWorld(y,a,b,ss['all'],False);l,h=v['kappa'];start=time.monotonic()
            while l<h:
                k=(l+h-1)//2;res,best,n=solve(f,k,5.)
                if res is True:l=k+1
                elif res is False:h=k
                else:break
            status(v,[l,h]);v['endpoint_relaxation_seconds']=time.monotonic()-start
            print(ds,p['a'],l,h,flush=True)
        Path(ds+'_anchored.json').write_text(json.dumps(d,separators=(',',':')))

