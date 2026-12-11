import numpy as np
def bootstrap(y,models,draws=2000):
    rng=np.random.default_rng(20261202)
    W=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=draws).astype(float)
    P=W@y;N=len(y)-P;assert np.all(P*N>0)
    out={}
    for m,p in models.items():
        h=p>=.5;tp=W@(h*y).T;fp=W@(h*(1-y)).T
        res=dict(BA=(.5*(tp/P[:,None]+1-fp/N[:,None])).mean(1),
                 F1=(2*tp/(P[:,None]+tp+fp)).mean(1),
                 Brier=W@((p-y)**2).mean(0)/len(y))
        auc=np.zeros(draws)
        for prob in p:
            order=np.argsort(prob);v=prob[order];groups=np.r_[0,np.flatnonzero(np.diff(v))+1]
            pos=np.add.reduceat(W[:,order]*y[order],groups,axis=1)
            neg=np.add.reduceat(W[:,order]*(1-y[order]),groups,axis=1)
            auc+=(pos*(neg.cumsum(1)-.5*neg)).sum(1)/(P*N)
        res['AUROC']=auc/len(p);out[m]=res
    return out

