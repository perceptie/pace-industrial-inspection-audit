import numpy as np,ctypes,itertools,json,time
from pathlib import Path
from solvers import lib
from fworld import ia,I,arr,FWorld
from prepare import read
from analyze import status
lib.f1grid.argtypes=[ia,ia,I,arr,I];lib.f1grid.restype=None

def screen(y,A,B,s,cap):
    p=min(y.sum()-1,y[s].sum())+1;n=min((1-y).sum()-1,(1-y[s]).sum())+1
    grids=[]
    for a in A:
        row=[]
        for b in B:
            z=4*y+2*a+b;total=np.bincount(z,minlength=8).astype('i4');part=np.bincount(z[s],minlength=8).astype('i4')
            vv=np.empty((p,n));lib.f1grid(total,part,cap,vv.ravel(),n)
            row.append(vv[:cap+1,:cap+1].copy())
        grids.append(row)
    # Maximum assignment lower bound via 32 subset dynamic programs.
    levels={0:0.}
    for z in grids:
        vals={}
        for old,v in levels.items():
            for j,g in enumerate(z):
                bit=1<<j
                if old&bit:continue
                key=old|bit
                if key not in vals:vals[key]=v+g
                else:np.maximum(vals[key],v+g,out=vals[key])
        levels=vals
    return levels[31]/5
def solve(ds):
    data=json.load(open(ds+'_polished.json'));u,y,m,sets=read(ds)
    for pair in data['pairs']:
        for s,tt in pair['exclusion'].items():
            obj=tt['F1']
            if obj.get('status')!='bounded':continue
            a,b=pair['a'],pair['b'];A,B=[(m[k]>=.5).astype(int) for k in (a,b)]
            if obj['baseline']<0:A,B=B,A
            l,h=obj['kappa'];cap=(h or int(sets[s].sum())+1)-1;t0=time.monotonic()
            grid=screen(y,A,B,sets[s],cap)
            ip,jn=np.where(grid<-1e-12);f=FWorld(y,A,B,sets[s],False)
            candidates=ip+jn
            l=max(l,int(candidates.min(initial=cap+1)))
            groups=0
            while l!=(h or cap+1):
                k=(l+(h or cap+1)-1)//2
                keep=candidates<=k;ki,kj=ip[keep],jn[keep]
                success=True;hit=False
                for pp in np.unique(ki):
                    nn=max(kj[ki==pp]);f.P=int(pp);f.N=int(nn)
                    # The rectangle 0..pp by 0..nn covers every surviving world of this pp.
                    for limit in (6000,160000,1000000):
                        v,w,nodes=f.search(k,1,f.base,limit,-1e-12)
                        if v>=-1e-12 or w< -1e-12:break
                        if time.monotonic()-t0>18:break
                    groups+=1
                    if w<-1e-12:hit=True;break
                    if v< -1e-12:success=False;break
                if hit:h=k
                elif success:l=k+1
                else:break
            if h is None and l>cap:l=None
            status(obj,[l,h]);obj['shared_class_seed_matching']=dict(class_allocations_at_prior_upper_minus_one=int((candidates<=cap).sum()),seconds=time.monotonic()-t0,checked_rectangles=groups)
            print(ds,s,a,b,l,h,groups,round(time.monotonic()-t0,2),flush=True)
    Path(ds+'_screened.json').write_text(json.dumps(data,separators=(',',':')))
if __name__=='__main__':
    for ds in ('inspec','MPDD','AeBAD'):solve(ds)

