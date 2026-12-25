import numpy as np
from pathlib import Path
import json,sys
from prepare import read
def retained(y,aa,bb):
    h=np.r_[aa,bb];w=np.repeat([1.,-1.],len(aa))/len(aa)
    sig,counts=np.unique(np.r_[y[None,:],h].T,axis=0,return_counts=True);c=sig[:,0];pred=sig[:,1:].T
    p=np.flatnonzero(c);n=np.flatnonzero(1-c)
    tp=pred*c;den=pred+c
    result=[]
    for sg in (1,-1):
        # Enumerate positive/negative signatures and a range of negative multiplicities.
        best=1;initial=[]
        for pk in (1,2,4):
            for nk in (1,2,4,16,1000000):
                pc=np.minimum(pk,counts[p]);nc=np.minimum(nk,counts[n])
                T=tp[:,p,None]*pc[None,:,None];D=den[:,p,None]*pc[None,:,None]+den[:,None,n]*nc[None,None,:]
                v=np.einsum('k,kij->ij',sg*w,2*T/D)
                best=min(best,float(v.min()))
                for ix in np.argsort(v.ravel())[:2]:
                    i,j=np.unravel_index(ix,v.shape)
                    x=np.zeros(len(c),int);x[p[i]]=pc[i];x[n[j]]=nc[j];initial.append((v[i,j],x))
        if best> -1+1e-12:
            for _,x in sorted(initial,key=lambda pair:pair[0])[:12]:
                for _ in range(40):
                    t=tp@x;d=den@x;old=sg*w@(2*t/d);vmin=old;item=None
                    for steps in (1,4,100000):
                        for direction in (1,-1):
                            lim=counts-x if direction==1 else np.minimum(x,np.where(c,(x@c)-1,x@(1-c)-1))
                            q=direction*np.minimum(steps,lim);vs=sg*w@(2*(t[:,None]+q*tp)/(d[:,None]+q*den));i=np.argmin(vs)
                            if vs[i]<vmin-1e-13:vmin=vs[i];item=i,q[i]
                    if item is None:break
                    x[item[0]]+=item[1];best=min(best,vmin)
        result.append(float(sg*best))
    return result

if __name__=='__main__':
    for ds in ('inspec','MPDD','AeBAD'):
        u,y,m,ss=read(ds);d=json.load(open(ds+'_anchored.json'));updates=[]
        for p in list(d['single_models'].values())+d['pairs']:
            a,b=p['a'],p['b'];v=p['exclusion']['all']['F1']['budgets'][str(len(y))]
            if max(np.abs(np.array(v['attained'])-v['outer']))<1e-10:continue
            lo,hi=retained(y,(m[a]>=.5).astype(int),(m[b]>=.5).astype(int) if b else np.zeros_like(m[a],int))
            assert lo>=v['outer'][0]-1e-10 and hi<=v['outer'][1]+1e-10,(a,b,lo,hi,v)
            updates.append([a,b,min(lo,v['attained'][0]),max(hi,v['attained'][1])])
        Path(ds+'_extrema.json').write_text(json.dumps(updates))

