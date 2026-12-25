import numpy as np
from auc import kernel
def rank(y,p,w):
    keep=w>0;y,p,w=y[keep],p[keep],w[keep]
    o=np.argsort(-p,kind='stable');groups=np.r_[0,np.flatnonzero(np.diff(p[o]))+1]
    pos=np.add.reduceat(y[o]*w[o],groups);neg=np.add.reduceat((1-y[o])*w[o],groups)
    tp=pos.cumsum();fp=neg.cumsum()
    return np.sum(pos*(neg.sum()-fp+.5*neg))/(pos.sum()*neg.sum()),np.sum(pos*tp/(tp+fp))/pos.sum()
def metrics(y,p,w):
    h=p>=.5
    tp=(h*y)@w;fp=(h*(1-y))@w;P=y@w;N=(1-y)@w
    auc,ap=np.mean([rank(y,a,w) for a in p],axis=0)
    return dict(BA=float((tp/P+1-fp/N).mean()/2),F1=float(np.mean(2*tp/(P+tp+fp))),Brier=float(np.mean((p-y)**2@w/w.sum())),AUROC=float(auc),AP=float(ap))

def cluster_extrema(v,groups,subset):
    total=v[subset].sum();n=subset.sum();items=[g for g in groups if len(g)>1 and subset[g[0]]]
    count=len(items);red=sum(len(g)-1 for g in items)
    best=np.full((count+1,red+1),-np.inf);best[0,0]=0
    for g in items:
        r=len(g)-1;loss=r*v[g].mean()
        np.maximum(best[1:,r:],best[:-1,:-r]+loss,out=best[1:,r:])
    return ((total-best)/(n-np.arange(red+1))).min(1)

def merge(y,d,groups,metric):
    out=[]
    for sign in (1,-1):
        if metric=='Brier': curve=cluster_extrema(sign*d,groups,np.ones(len(y),bool))
        else:
            a,b=[cluster_extrema(sign*d,groups,y==t) for t in (0,1)]
            curve=np.full(len(a)+len(b)-1,np.inf)
            for j,v in enumerate(a):np.minimum(curve[j:j+len(b)],.5*(v+b),out=curve[j:j+len(b)])
        out.append(sign*np.minimum.accumulate(curve))
    return np.stack(out)

def missing(y,a,b,B,positive_only=None):
    # Add up to B previously unobserved test units, arbitrary common labels and independent endpoint scores.
    # Enumerate (p,n) at each total count. Monotonicity gives simultaneous seedwise extremizers.
    P=y.sum();N=len(y)-P;single=b is None
    def setup(z):
        auc=kernel(y,z).sum()/(2*len(z))
        h=z>=.5
        return (h@y,h@(1-y),((z-y)**2).sum(1).mean(),auc,
                np.array([np.mean((z[:,y==0]<1).sum(1)+.5*(z[:,y==0]==1).sum(1)),np.mean((z[:,y==1]>0).sum(1)+.5*(z[:,y==1]==0).sum(1)),
                          .5*np.mean((z[:,y==0]==0).sum(1)),.5*np.mean((z[:,y==1]==1).sum(1))]))
    def score(data,i,j,correct):
        t,f,loss,auc,c=data
        tp=t[:,None]+correct*i;fp=f[:,None]+(1-correct)*j
        p=P+i;n=N+j
        return np.stack([.5*(tp.mean(0)/p+1-fp.mean(0)/n),(loss+(1-correct)*(i+j))/(p+n),
                         (2*tp/(p+tp+fp)).mean(0),
                         (auc+c[0 if correct else 2]*i+c[1 if correct else 3]*j+correct*i*j)/(p*n)])
    A=setup(a); C=None if single else setup(b)
    out=np.zeros((2,4,B+1))
    for k in range(B+1):
        i=np.arange(k+1) if positive_only is None else np.array([k if positive_only else 0]);j=k-i
        worst=score(A,i,j,False);best=score(A,i,j,True)
        if not single:worst-=score(C,i,j,True);best-=score(C,i,j,False)
        mn=np.minimum(worst,best).min(1);mx=np.maximum(worst,best).max(1)
        out[0,:,k]=mn if k==0 else np.minimum(out[0,:,k-1],mn)
        out[1,:,k]=mx if k==0 else np.maximum(out[1,:,k-1],mx)
    return dict(zip(['BA','Brier','F1','AUROC'],out.transpose(1,0,2)))

