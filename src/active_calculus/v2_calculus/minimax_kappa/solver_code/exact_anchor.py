"""Budget-box proof using integer affine minorants and exact reduced-cost fixing."""
import ctypes
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from recertify_f1 import I, gap
from milp import MILP

S=1<<30
R=1<<16

def search(lib,y,A,B,mask,budget,maxnodes=1500,threshold=Q(0)):
    ix=np.flatnonzero(mask);raw=np.r_[A,B];h,inv=np.unique(raw,axis=0,return_inverse=True)
    weight=np.bincount(inv,weights=np.repeat([1,-1],5)).astype(int)
    h=h[weight!=0];weight=weight[weight!=0]
    seed_bits=np.r_[y[None,:],h][:,ix].T
    sig,inv,cnt=np.unique(seed_bits,axis=0,return_inverse=True,return_counts=True)
    c=sig[:,0];pred=sig[:,1:].T;t=pred*c;d=pred+c;T=h@y;D=h.sum(1)+y.sum()
    sides=np.array([np.average(pred[weight*s>0],axis=0,weights=abs(weight[weight*s>0])) if np.any(weight*s>0) else np.zeros(len(c)) for s in (1,-1)])
    cat=(4*c+2*(sides[0]>=.5)+(sides[1]>=.5)).astype('i4')
    masks=((np.arange(1<<len(weight))[:,None]>>np.arange(len(weight)))&1).astype(bool)
    fn=lib.oracle;dbl=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int]*4+[I]*4+[dbl,I,dbl];fn.restype=None
    assert len(y)<=2000 and sum(abs(weight))<=10
    target=5*threshold
    scaled_target=-((-target.numerator*S)//target.denominator)
    nodes=0;lowest=None;witness=None
    def visit(cat,lo,hi,vl,vu,depth):
        nonlocal nodes,lowest,witness
        if nodes>=maxnodes:return None
        nodes+=1
        def total(x):return np.bincount(cat,weights=x,minlength=len(lo)).astype('i4')
        def setup():
            offset=total(vl);n=vu-vl;left=budget-vl.sum()
            low=np.maximum(0,lo-offset);high=np.minimum(hi-offset,total(n))
            return n,int(left),low,high
        n,left,low,high=setup()
        if (low>high).any() or low.sum()>left:return True
        def pick(cost):
            co=np.ascontiguousarray(np.atleast_2d(cost),float);x=np.empty(co.shape,'i4');v=np.empty(len(co))
            fn(len(v),len(c),len(lo),left,n,cat,low,high,co.ravel(),x.ravel(),v)
            return x+vl,v+co@vl
        def inspect(x):
            nonlocal witness
            dd=D-d@x
            if np.any(dd<=0) or x@c>=sum(y) or x@(1-c)>=len(y)-sum(y):return
            val=sum(Q(int(2*w*a),int(b)) for w,a,b in zip(weight,T-t@x,dd))
            if val<target:witness=sorted(int(i) for j,q in enumerate(x) for i in ix[inv==j][:q])
        x=pick(np.zeros(len(c)))[0][0]
        def scores(x):return 2*(T-t@x)/np.maximum(1,D-d@x)
        ref=scores(x)
        for _ in range(15):
            gx=(weight/np.maximum(1,D-d@x))@(ref[:,None]*d-2*t)
            xp=pick(gx)[0][0];rp=scores(xp)
            if weight@rp>=weight@ref:break
            x=xp;ref=rp
        inspect(x)
        if witness is not None:return False
        if not n.any() or left==0 or not high.any():return True
        # LP chooses a convenient anchor only. All pruning uses freshly
        # constructed integer bounds; LP feasibility/optimality is irrelevant.
        lp=MILP();av=[lp.var(0,1) for _ in weight];z=lp.var(-10,10,-1)
        anchors=[]
        for step in range(10):
            dl=np.maximum(1,D+pick(-d)[1].astype(int));du=D-pick(d)[1].astype(int)
            if np.any(du<=0):return True
            Dend=np.where(masks,dl,du)
            rr=np.rint(np.clip(ref,0,1)*R).astype('i8')
            # Divide each affine coefficient downward BEFORE optimizing its
            # nonnegative deletion counts. Integer products and sums fit int64.
            def coefficients(den):
                divisor=R*den
                const=((weight*(2*T*R-rr*D)*S)//divisor).sum()+sum(weight*rr)*(S//R)
                cv=(weight[:,None]*(rr[:,None]*d-2*R*t)*S)//divisor[:,None]
                return const,cv
            c0,v0=coefficients(du);c1,v1=coefficients(dl)
            k0=(weight*(2*T*R-rr*D)*S)//(R*du)
            k1=(weight*(2*T*R-rr*D)*S)//(R*dl)
            const=c0+masks.astype(int)@(k1-k0)
            coeff=v0.sum(0)+masks.astype(int)@(v1-v0)
            # oracle operates on binary64 integers. The exchange algorithm
            # is exact here: coefficients and all partial sums are < 2^53.
            assert np.max(np.abs(coeff))*len(y)<2**52
            xx,_=pick(coeff);val=const+(coeff*xx).sum(1)-scaled_target;v=int(val.min())
            if v>=0:
                lowest=v if lowest is None else min(lowest,v)
                return True
            live=val<0
            cc=coeff[live];xx0=xx[live]-vl;kk=const[live]+cc@vl-scaled_target
            # Exact dual bound and reduced-cost fixing for each reciprocal mask.
            rows=len(cc);na=len(lo);big=1<<48
            lowcost=np.full((rows,na),-big);highcost=np.full((rows,na),big);used=np.zeros((rows,na),int)
            for j in range(na):
                sel=cat==j
                if sel.any():
                    lowcost[:,j]=np.where(xx0[:,sel]>0,cc[:,sel],-big).max(1)
                    highcost[:,j]=np.where(xx0[:,sel]<n[sel],cc[:,sel],big).min(1)
                    used[:,j]=xx0[:,sel].sum(1)
            mult=np.minimum(0,np.where(used<high,highcost,big).min(1))
            mult=np.where(xx0.sum(1)<left,0,mult)
            tg=np.minimum(highcost,np.maximum(lowcost,mult[:,None]));mu=tg-mult[:,None]
            rc=cc-tg[:,cat]
            dual=kk+mult*left+(np.where(mu>=0,low,high)*mu).sum(1)+np.minimum(rc,0)@n
            assert (dual<=val[live]).all()
            dist=(-dual[:,None]-1)//np.maximum(1,abs(rc))
            L=np.where(rc<0,np.maximum(0,n-dist),0).min(0).astype('i4')
            H=np.where(rc>0,np.minimum(n,dist),n).max(0).astype('i4')
            if np.any(L>0) or np.any(H<n):
                vu=vl+H;vl=vl+L;n,left,low,high=setup()
                if (low>high).any() or low.sum()>left:
                    lowest=0 if lowest is None else min(lowest,0);return True
            jj=np.argsort(val)[:32];xs=xx[jj];dd=D-xs@d.T;tt=T-xs@t.T
            ok=(xs@c<y.sum())&(xs@(1-c)<len(y)-y.sum())
            vals=(2*tt/np.maximum(dd,1))@weight
            if np.any(ok&(vals<float(target)+1e-10)):inspect(xs[np.argmin(np.where(ok,vals,np.inf))])
            if witness is not None:return False
            anchors.extend(xs[:2]);q=weight/Dend[jj]
            for v2,cs in zip(weight-q*dd,(q*2*tt).sum(1)):
                lp.row(-np.inf,cs,[(z,1)]+[(j,-a) for j,a in enumerate(v2)])
            sol=lp.solve(.5).getSolution()
            if not sol.value_valid:break
            ref=np.asarray(sol.col_value[:len(weight)])
        lo=np.maximum(lo,total(vl));hi=np.minimum(hi,total(vu));span=hi-lo
        if (span<0).any() or lo.sum()>budget:return True
        if not span.any():
            if (vu==vl).all():
                inspect(vl);lowest=0 if lowest is None else min(lowest,0);return witness is None
            # Split signature bounds exhaustively after fixing the group counts.
            j=int(np.argmax(vu-vl));m=(vu[j]+vl[j])//2
            upper=vu.copy();upper[j]=m;lower=vl.copy();lower[j]=m+1
            for l,h0 in ((vl,upper),(lower,vu)):
                result=visit(cat,lo,hi,l,h0,depth+1)
                if result is not True:return result
            return True
        counts=np.array([total(xp) for xp in anchors+[x]])
        j=int(np.argmax(np.minimum(span,1+np.ptp(counts,axis=0))*np.sqrt(span)))
        mid=(lo[j]+hi[j])//2;hi0=hi.copy();hi0[j]=mid;lo1=lo.copy();lo1[j]=mid+1
        for l,h0 in ((lo,hi0),(lo1,hi)):
            result=visit(cat,l,h0,vl,vu,depth+1)
            if result is not True:return result
        return True
    cap=np.bincount(cat,weights=cnt,minlength=8).astype('i4')
    status=visit(cat,np.zeros(8,'i4'),np.minimum(cap,budget),np.zeros(len(cnt),'i4'),cnt.astype('i4'),0)
    # Fixing discards worlds with nonnegative objective, hence zero is always
    # the safe floor when any fixing was used.
    return status,witness,nodes,'0' if status is True else None

