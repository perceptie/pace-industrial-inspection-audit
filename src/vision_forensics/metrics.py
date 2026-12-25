import os
from pathlib import Path
import json, gzip, collections as C, itertools, hashlib
import numpy as np
from PIL import __version__ as PIL_VERSION
V=Path(os.environ.get('PACE_V2_ROOT', Path(__file__).resolve().parents[2]))/'inputs/release/vision'
F=V/'results/final'
U='unit_mean'; R='unit_random_view'; I='inverse_weighted_frame'; E='equal_frame'
RULES=[U,R,I,E]
MET=['BA','AUROC','AP','F1','Precision','Brier','ECE10','ECE15']
def dump(name,d):
    Path(name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def mean(v):return float(np.mean(v))
def ratio(a,b):return float(a/b) if b else None
def load():
    groups=C.defaultdict(dict); ref={}
    with gzip.open(F/'exp2a_per_view_predictions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line); k=(r['protocol'],r['model']+' / '+r['loss'],r['seed'])
            g=groups[k]; path=r['path']
            assert path not in g and 0<=r['prob']<=1
            g[path]=r['prob'];assert ref.setdefault(path,(r['unit'],r['label'],r['scene']))==(r['unit'],r['label'],r['scene'])
    base=sorted(ref); units=sorted(set(x[0] for x in ref.values()))
    assert (len(groups),len(base),len(units))==(300,1250,810)
    for k,g in list(groups.items()):
        protocol,model,seed=k
        if protocol!='official':
            assert all(ref[p][2]==protocol[5:] for p in g)
            pooled=groups['loso_pooled',model,seed]
            assert not (g.keys() & pooled.keys());pooled.update(g)
    for k,g in groups.items():
        if k[0] in ('official','loso_pooled'):assert set(g)==set(base)
    return groups,ref
class Dataset:
    def __init__(self,g,ref):
        paths=sorted(g);self.p=np.array([g[p] for p in paths]);self.y=np.array([ref[p][1] for p in paths])
        self.units,self.uid=np.unique([ref[p][0] for p in paths],return_inverse=True)
        self.m=np.bincount(self.uid);self.n=len(self.m)
        self.w=1/self.m[self.uid]
        self.yu=self.avg(self.y).astype(int);assert np.array_equal(self.yu[self.uid],self.y)
        self.pu=self.avg(self.p)
    def avg(self,a):return np.bincount(self.uid,weights=a)/self.m
    def distribution(self,rule):
        if rule==U:return self.yu,self.pu,np.ones(self.n),np.arange(self.n)
        if rule in (R,I):return self.y,self.p,self.w,self.uid
        return self.y,self.p,np.ones(len(self.p)),self.uid
def rank(y,p,w):
    o=np.argsort(-p,kind='stable');v=p[o];g=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
    a=np.add.reduceat(w[o]*y[o],g);b=np.add.reduceat(w[o]*(1-y[o]),g)
    pa,nb=a.sum(),b.sum()
    if not pa:return None,None
    tp=np.cumsum(a);fp=np.cumsum(b)
    ap=float(np.sum(a*tp/(tp+fp))/pa)
    auc=ratio(np.sum(a*(nb-fp+.5*b)),pa*nb)
    return auc,ap
def stats(y,p,w):
    pred=(p>=.5);pos=y==1; neg=~pos
    tp,fp,fn,tn=(float(w[x].sum()) for x in [pred&pos,pred&neg,~pred&pos,~pred&neg])
    auc,ap=rank(y,p,w)
    out=dict(BA=(tp/(tp+fn)+tn/(tn+fp))/2 if (tp+fn)*(tn+fp) else None,AUROC=auc,AP=ap,
             F1=ratio(2*tp,2*tp+fp+fn),Precision=ratio(tp,tp+fp),Brier=float(np.average((p-y)**2,weights=w)))
    for bins in [10,15]:
        ix=np.minimum((bins*p).astype(int),bins-1)
        out['ECE'+str(bins)]=float(np.abs(np.bincount(ix,weights=w*(p-y),minlength=bins)).sum()/w.sum())
    return out
def metric(d,r):return stats(*d.distribution(r)[:3])
def decomp(d):
    mix={}
    for cond,rule in [('unit',R),('frame',E)]:
        y,p,w,_=d.distribution(rule)
        for pr,prev in [('unit',d.yu.mean()),('frame',d.y.mean())]:
            wm=w*np.where(y,prev/w[y==1].sum(),(1-prev)/w[y==0].sum())
            mix[cond+'_cond__'+pr+'_prev']=rank(y,p,wm)[1]
    u=mix['unit_cond__unit_prev'];up=mix['unit_cond__frame_prev'];fu=mix['frame_cond__unit_prev'];f=mix['frame_cond__frame_prev']
    um=metric(d,U)['AP']
    return dict(**mix,frame_minus_unit_mean=f-um,aggregation=u-um,prevalence_first=up-u,conditional_after_prevalence=f-up,conditional_first=fu-u,prevalence_after_conditional=f-fu,shapley_prevalence=.5*((up-u)+(f-fu)),shapley_conditional=.5*((fu-u)+(f-up)))
def identities(d):
    y=d.y;p=d.p;m=d.m;pred=(p>=.5);avg=d.avg
    def mass(v):
        a=avg(v);u=mean(a);z=mean(v)
        cov=mean((m-m.mean())*(a-u))/m.mean()
        return u,z,cov
    bu,bf,db=mass((p-y)**2)
    ut,ft,dt=mass(y*pred);uf,ff,df=mass((1-y)*pred);un,fn,dn=mass(y*(~pred))
    out={'Brier':abs(bf-bu-db),'TP':abs(ft-ut-dt),'FP':abs(ff-uf-df),'FN':abs(fn-un-dn)}
    for key,(a,da,b,dbb,af,bf_) in {'Precision':(ut,dt,ut+uf,dt+df,ft,ft+ff),'F1':(2*ut,2*dt,2*ut+uf+un,2*dt+df+dn,2*ft,2*ft+ff+fn)}.items():
        if b and bf_:
            out[key]=abs((af/bf_-a/b)-(da*b-a*dbb)/(b*(b+dbb)))
        else:out[key]=None
        # Homogeneous identity works even at the undefined 0/0 boundary.
        out[key+'_crossmultiplied']=abs((af*b-a*bf_)-(da*b-a*dbb))
    return out
def five(table):
    return {model:{rule:{metric:mean([v[rule][metric] for v in seeds.values()]) for metric in MET} for rule in RULES} for model,seeds in table.items()}
def score_proximity(g,ref,prox):
    pset={k:v for k,v in g.items() if k[0]=='official'}
    split={}
    for scope,pr in prox.items():
        series={}
        for name,mask in [('cos_ge_0.95',lambda q:q['max_cos']>=.95),('cos_ge_0.97',lambda q:q['max_cos']>=.97),('hamming_le_8',lambda q:q['min_ham']<=8),('cos_ge_0.95_or_hamming_le_8',lambda q:q['max_cos']>=.95 or q['min_ham']<=8),('cos_ge_0.97_or_hamming_le_8',lambda q:q['max_cos']>=.97 or q['min_ham']<=8)]:
            models=C.defaultdict(lambda:C.defaultdict(dict)); counts={}
            for (_,model,seed),pred in pset.items():
                d=Dataset(pred,ref);near=np.array([mask(pr[u]) for u in d.units])
                for cat,include in [('all',np.ones(d.n,bool)),('high',near),('novel',~near)]:
                    y,p=d.yu[include],d.pu[include]
                    counts[cat]={'units':len(y),'anomaly':int(y.sum()),'normal':int((1-y).sum())}
                    if len(y):
                        s=stats(y,p,np.ones(len(y)));s={k:s[k] for k in ('BA','AUROC')};s['error']=mean((p>=.5)!=y)
                    else:s={k:None for k in ('BA','AUROC','error')}
                    models[model][str(seed)][cat]=s
            av={m:{c:{k:(mean([v[c][k] for v in vv.values()]) if all(v[c][k] is not None for v in vv.values()) else None) for k in ('BA','AUROC','error')} for c in counts} for m,vv in models.items()}
            def inv(c1,c2,k):
                result=[]
                for a,b in itertools.combinations(sorted(av),2):
                    vs=[av[m][c][k] for c in (c1,c2) for m in (a,b)]
                    if any(x is None for x in vs):continue
                    x,y=vs[0]-vs[1],vs[2]-vs[3]
                    if x*y<0 and min(abs(x),abs(y))>1e-12:result.append([a,b,x,y])
                return result
            series[name]=dict(counts=counts,five_seed_mean=av,per_seed=models,strict_order_changes={c1+'_to_'+c2:{k:inv(c1,c2,k) for k in ('BA','AUROC','error')} for c1,c2 in [('all','novel'),('high','novel')]})
        split[scope]=series
    return split
if __name__=='__main__':
    groups,ref=load()
    score=json.load((F/'exp2a_inspecsafe_vision.json').open())
    alltab={};ids={};comps={};err=0.;eq=0.
    for (protocol,model,seed),g in sorted(groups.items()):
        d=Dataset(g,ref)
        if protocol!='loso_pooled':ids['|'.join(map(str,(protocol,model,seed)))]=identities(d)
        if protocol not in ('official','loso_pooled'):continue
        vals={r:metric(d,r) for r in RULES}
        alltab.setdefault(protocol,{}).setdefault(model,{})[seed]=vals
        comps.setdefault(protocol,{}).setdefault(model,{})[seed]=decomp(d)
        for r,old in [(U,'Unit-mean'),(R,'Unit-balanced frame'),(E,'Frame')]:
            for k in ('BA','AUROC'):
                err=max(err,abs(vals[r][k]-score['protocols'][protocol][model][str(seed)][old][k]['estimate']))
        # Independent hierarchical measure: choose unit uniformly then view uniformly.
        for u in range(d.n):
            assert abs(d.w[d.uid==u].sum()-1)<1e-14
        # Distinct grouped-unit confusion, loss, calibration, and tie-block rank check vs flat 1/m.
        y,p=d.y,d.p;pred=p>=.5
        def umass(a):return d.avg(a).mean()
        t,f,n,z=[umass(a) for a in [pred*y,pred*(1-y),(~pred)*y,(~pred)*(1-y)]]
        independent=dict(BA=(t/(t+n)+z/(z+f))/2,Precision=t/(t+f),F1=2*t/(2*t+f+n),Brier=umass((p-y)**2))
        for bins in (10,15):
            ix=np.minimum((p*bins).astype(int),bins-1)
            independent['ECE'+str(bins)]=sum(abs(umass((ix==b)*(p-y))) for b in range(bins))
        # Direct pairwise class-conditional RV AUROC; AP via exact score group CDF (sorted unique indexed mass).
        pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        pair=d.w[pos,None]*d.w[neg][None,:];comp=p[pos,None]-p[neg][None,:]
        independent['AUROC']=np.sum(pair*((comp>0)+.5*(comp==0)))/pair.sum()
        levels,gi=np.unique(p,return_inverse=True)
        posmass=np.bincount(gi,weights=d.w*y);negmass=np.bincount(gi,weights=d.w*(1-y))
        atp=np.cumsum(posmass[::-1]);atn=np.cumsum(negmass[::-1])
        independent['AP']=np.dot(posmass[::-1],atp/(atp+atn))/atp[-1]
        eq=max(eq,max(abs(independent[k]-vals[I][k]) for k in MET))
    means={pr:five(v) for pr,v in alltab.items()}
    residuals={k:dict(defined=sum(a[k] is not None for a in ids.values()),undefined=sum(a[k] is None for a in ids.values()),max_abs=max(a[k] for a in ids.values() if a[k] is not None)) for k in next(iter(ids.values()))}
    print('reference_max',err,'RV parity',eq,'identities',residuals,flush=True)
    assert max(r['max_abs'] for r in residuals.values())<1e-14 and eq<1e-13
    d=Dataset(groups['official',next(iter(means['official'])),42],ref)
    b=dict(definitions={'unit_mean':'one prediction = arithmetic mean probability per unit; threshold >=.5','unit_random_view':'population plug-in metric of the joint law U uniform, view uniform given U. For rank metrics independent draws within class.','inverse_weighted_frame':'per-view mass 1/m_i; algebraically the same law as unit_random_view','equal_frame':'each view gets equal weight','AP':'noninterpolated stepwise AP grouped at tied positive-class probability scores; no trapezoidal interpolation','ECE':'positive-class probability calibration, uniform-width left-closed bins with p=1 in last bin; 10 and 15 bins','confusion':'anomaly is positive, p>=0.5, denominator zero yields null','identity':'population covariance over equally weighted units. For N/D, gap=(deltaN*D-N*deltaD)/(D*(D+deltaD)) where deltaN,deltaD combine component covariances divided by mean multiplicity. Crossmultiplied residual is also given.','AP_decomposition':'2x2 factor swap of class-conditional score laws (conditional m/mean_m_y) and prevalence, exact tie-preserving reweight. Order-specific contributions and symmetric Shapley average; aggregation first is RV minus unit_mean.'},support={'units':d.n,'views':len(d.p),'positive_units':int(d.yu.sum()),'positive_views':int(d.y.sum()),'unit_prevalence':mean(d.yu),'frame_prevalence':mean(d.y),'multiplicity_distribution_by_label':{str(y):dict(zip(*[a.tolist() for a in np.unique(d.m[d.yu==y],return_counts=True)])) for y in [0,1]}},reference_BA_AUROC_max_residual=err,inverse_frame_vs_independent_RV_max_residual=eq,identity_max_residuals=residuals,identity_per_run=ids,per_seed_scores=alltab,five_seed_means=means,distortions={pr:{m:{k:{'frame_minus_unit_mean':tab[E][k]-tab[U][k],'frame_minus_unit_rv':tab[E][k]-tab[R][k]} for k in MET} for m,tab in mm.items()} for pr,mm in means.items()},AP_decomposition_per_seed=comps,AP_decomposition_means={pr:{m:{k:mean([z[k] for z in ss.values()]) for k in next(iter(ss.values()))} for m,ss in mm.items()} for pr,mm in comps.items()})
    dump('b_base.json',b)
    a=json.load(open('a_base.json'));c=a['datasets']['inspec']['cross_split']
    a['train_proximity_performance']=score_proximity(groups,ref,c['per_test_unit_proximity'])
    dump('exp_a_visual_forensics.json',a)

