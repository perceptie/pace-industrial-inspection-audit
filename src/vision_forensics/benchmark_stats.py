"""Stratified paired cluster bootstrap and independent covariance/kernel checks on saved predictions."""
import collections, gzip, hashlib, itertools, json, math, sys
from pathlib import Path
import numpy as np
from numba import njit
from scipy.stats import wilcoxon,rankdata
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'predictions'
REPS=10000
COLS_A=['Unit-mean','Unit-max','Unit-majority','Frame','Unit-balanced frame']
COLS_B=['AUROC','BA','F1']
def write(p,obj):
    (ROOT/p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def ledger(ds):
    return {r['path']:r for r in [json.loads(l) for l in (ROOT/'data'/(ds+'_ledger.jsonl')).read_text().splitlines()]}
def predictions(p):
    with gzip.open(p,'rt') as f:r=[json.loads(s) for s in f]
    return sorted(r,key=lambda a:(a['unit'],a['path']))
def code(r):
    return r['model']+' / '+r['loss']
def unpack(rs):
    units,first,ids,m=np.unique([r['unit'] for r in rs],return_index=True,return_inverse=True,return_counts=True)
    y=np.array([r['label'] for r in rs],np.int64);p=np.array([r['prob'] for r in rs],np.float64)
    assert np.array_equal(y,y[first][ids]) and np.isfinite(p).all()
    return units,first,ids,m,y,p
def clusters(unit_y):
    h=hashlib.sha256(unit_y.astype('uint8').tobytes()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:4],'little')+20261130)
    counts=np.empty((REPS+1,len(unit_y)),np.int16)
    counts[0]=1
    for c in (0,1):
        inds=np.flatnonzero(unit_y==c)
        if len(inds):
            counts[1:,inds]=rng.multinomial(len(inds),np.full(len(inds),1/len(inds)),size=REPS)
    return counts
@njit(cache=True)
def compute(order,starts,score,truth,grp,base,counts):
    # Weighted Mann-Whitney ranks with half ties. Each row resamples entire units.
    out=np.empty((counts.shape[0],3))
    for b in range(counts.shape[0]):
        neg=pos=rank=tp=fp=0.
        for block in range(len(starts)-1):
            a=z=0.
            for q in range(starts[block],starts[block+1]):
                j=order[q]; w=counts[b,grp[j]]*base[j]
                if truth[j]:
                    a+=w
                    if score[j]>=.5:tp+=w
                else:
                    z+=w
                    if score[j]>=.5:fp+=w
            rank+=a*(neg+.5*z);pos+=a;neg+=z
        out[b,0]=rank/(pos*neg) if pos*neg else np.nan
        out[b,1]=.5*(tp/pos+1.-fp/neg) if pos*neg else np.nan
        out[b,2]=2*tp/(pos+tp+fp) if pos+tp+fp else 0.
    return out
def values(s,y,g,w,c):
    idx=np.argsort(s,kind='stable');starts=np.r_[0,1+np.where(np.diff(s[idx])!=0)[0],len(idx)].astype(np.int64)
    return compute(idx,starts,s,y,g,w,c)
def agg_scores(p,ids,m):
    sums=np.bincount(ids,p,minlength=len(m));maximum=np.full(len(m),-np.inf);np.maximum.at(maximum,ids,p)
    correct_votes=np.bincount(ids,(p>=.5).astype(float),minlength=len(m))
    return sums/m,maximum,(correct_votes*2>m).astype(float),correct_votes
def th34(rs,met,aggs):
    u,first,g,m,y,p=unpack(rs);uy=y[first];n=len(u)
    z=np.bincount(g,(y==(p>=.5)).astype(float))/m
    cba=sum(np.mean((m[uy==v]-m[uy==v].mean())*(z[uy==v]-z[uy==v].mean()))/m[uy==v].mean() for v in (0,1))/2
    pos=p[y==1];neg=p[y==0]
    # Accumulate half-tie kernel over all frame pairs sharing their two unit IDs.
    _,gp=np.unique(g[y==1],return_inverse=True);_,gn=np.unique(g[y==0],return_inverse=True)
    pairm=m[uy==1,None]*m[uy==0]
    K=np.zeros(pairm.shape)
    for j,sc in enumerate(pos):
        K[gp[j]]+=np.bincount(gn,(sc>neg).astype(float)+.5*(sc==neg),minlength=K.shape[1])
    K/=pairm
    cauc=np.mean((pairm-pairm.mean())*(K-K.mean()))/pairm.mean()
    obs=met['Frame'][0,:2]-met['Unit-balanced frame'][0,:2]
    pred=np.array([cauc,cba])
    unitavg=np.array([K.mean(),sum(z[uy==v].mean() for v in (0,1))/2])
    restoration_resid=max(abs(unitavg-met['Unit-balanced frame'][0,:2]))
    assert max(abs(pred-obs))<1e-12 and restoration_resid<1e-12
    vote=aggs[3];dis=(vote!=0)&(vote!=m);multi=m>1
    lo=np.zeros(n);hi=np.zeros(n)
    for i in np.flatnonzero(dis):
        correct=np.arange(1,m[i])
        majority_correct=(2*correct>m[i])|((2*correct==m[i])&(uy[i]==0))
        signed=majority_correct.astype(float)-correct/m[i]
        lo[i]=signed.min();hi[i]=signed.max()
    bound=max(abs(sum(lo[uy==v].mean() for v in (0,1))/2),abs(sum(hi[uy==v].mean() for v in (0,1))/2))
    observed=abs(met['Unit-majority'][0,1]-met['Unit-balanced frame'][0,1])
    assert observed<=bound+1e-12
    # The theorem's constant-within-unit corollary can be applied after choosing/reporting aggregation.
    projected={};aggregated={}
    for name,pr in zip(COLS_A[:3],aggs[:3]):
        projection=values(pr[g],y,g,1./m[g],np.ones((1,n),np.int16))[0,:2]
        projected[name]=float(max(abs(projection-met[name][0,:2])))
        apos=pr[uy==1,None];aneg=pr[uy==0]
        pooled=np.array([(np.asarray(apos>aneg,float)+.5*(apos==aneg)).mean(),sum(((pr[uy==v]>=.5)==v).mean() for v in (0,1))/2])
        delta=met['Frame'][0,:2]-met[name][0,:2]
        rem=unitavg-pooled
        err=float(max(abs(pred+rem-delta)))
        assert err<1e-12
        aggregated[name]=dict(observed_frame_minus_aggregated_AUROC_BA=delta.tolist(),aggregation_remainder_AUROC_BA=rem.tolist(),full_decomposition_max_error=err)
    assert max(projected.values())<1e-12
    return dict(covariance_predicted_AUROC=float(cauc),covariance_predicted_BA=float(cba),frame_minus_random_view_unit_AUROC=float(obs[0]),frame_minus_random_view_unit_BA=float(obs[1]),max_identity_error=float(max(abs(pred-obs))),random_view_inverse_weight_identity_error=float(restoration_resid),mean_unit_aggregation_remainder_AUROC=float(met['Unit-balanced frame'][0,0]-met['Unit-mean'][0,0]),mean_unit_aggregation_remainder_BA=float(met['Unit-balanced frame'][0,1]-met['Unit-mean'][0,1]),majority_inverse_BA_abs=float(observed),sharp_disagreement_support_bound=float(bound),discordant_multiview_normal=int((dis&multi&(uy==0)).sum()),multiview_normal=int((multi&(uy==0)).sum()),projection_restore_max_errors=projected,all_aggregations=aggregated)
def stats(x):
    ci=np.quantile(x[1:],[.025,.975])
    return dict(estimate=float(x[0]),unit_cluster_bootstrap_95_CI=ci.tolist())
def paired(a,b):
    d=np.asarray(a)-np.asarray(b);n=len(d)
    obs=abs(d.mean())
    perm=np.abs(np.asarray(list(itertools.product([-1,1],repeat=n)))@d/n)
    wp=1. if np.all(d==0) else float(wilcoxon(d,method='auto').pvalue)
    return dict(mean_difference=float(d.mean()),wilcoxon_signed_rank_p=wp,exact_paired_seed_signflip_p=float((perm>=obs-1e-15).mean()),seeds=n)
def invert(by_seed,entry):
    inversions=[]
    for k,(m1,m2) in enumerate(itertools.combinations(sorted(by_seed),2)):
        for metric in ('AUROC','BA'):
            for unit in COLS_A[:3]+['Unit-balanced frame']:
                u=entry(m1,unit,metric)-entry(m2,unit,metric);f=entry(m1,'Frame',metric)-entry(m2,'Frame',metric)
                if abs(u)>1e-12 and abs(f)>1e-12 and u*f<0:
                    inversions.append(dict(a=m1,b=m2,metric=metric,unit_estimand=unit,unit_difference=float(u),frame_difference=float(f)))
    return inversions
def acell(rs,counts):
    u,first,g,m,y,p=unpack(rs);uy=y[first]
    aggs=agg_scores(p,g,m)
    met={k:values(sc,uy,np.arange(len(m)),np.ones(len(m)),counts) for k,sc in zip(COLS_A[:3],aggs[:3])}
    met['Frame']=values(p,y,g,np.ones(len(g)),counts)
    met['Unit-balanced frame']=values(p,y,g,1./m[g],counts)
    return met,th34(rs,met,aggs)
def expa():
    ds='inspec';records={};verifs={};leader={};tests={};byfold={}
    predlist=sorted((RESULTS/ds).glob('*/*.jsonl.gz'))
    assert len(predlist)==300,len(predlist)
    for p in predlist:
        rs=predictions(p);fst=rs[0];fold=fst['protocol']
        byfold.setdefault(fold,{}).setdefault((code(fst),fst['seed']),[]).extend(rs)
    folds=[f for f in byfold if f.startswith('loso_')]
    assert len(folds)==5
    byfold['loso_pooled']={key:sorted(itertools.chain.from_iterable(byfold[f][key] for f in folds),key=lambda r:(r['unit'],r['path'])) for key in byfold['official']}
    for fold,cells in byfold.items():
        records[fold]={};verifs[fold]={};leader[fold]={};tests[fold]={}
        first_cell=next(iter(cells.values()))
        if len({r['label'] for r in first_cell})<2:
            reason='Official held-out scene has only one class; binary BA, AUROC, their CIs, and their distortions are undefined.'
            for (model,s),rs in sorted(cells.items()):
                units,first,g,m,y,p=unpack(rs);mean,maximum,major,votes=agg_scores(p,g,m)
                assert np.all(y==0)
                records[fold].setdefault(model,{})[s]=dict(status='NOT_EVALUABLE',reason=reason,BA=None,AUROC=None,view_count=len(rs),unit_count=len(m),specificity_unit_mean=float((mean<.5).mean()),specificity_frame=float((p<.5).mean()),specificity_unit_balanced_frame=float(np.average(p<.5,weights=1/m[g])),multi_view_disagreement_count=int(((votes>0)&(votes<m)).sum()))
            verifs[fold]=dict(status='NOT_EVALUABLE',reason=reason)
            continue
        reference=None;counts=None;sums={};pts={}
        for (model,s),rs in sorted(cells.items()):
            units,first,_,_,y,_=unpack(rs)
            if reference is None:
                reference=units; counts=clusters(y[first])
            assert np.array_equal(reference,units)
            met,verification=acell(rs,counts)
            records[fold].setdefault(model,{})[s]={k:{metric:stats(arr[:,j]) for j,metric in enumerate(('AUROC','BA'))} for k,arr in met.items()}
            verifs[fold].setdefault(model,{})[s]=verification
            if model not in sums:
                sums[model]={k:np.zeros_like(v[:,:2]) for k,v in met.items()};pts[model]={k:[] for k in met}
            for k,a in met.items():
                sums[model][k]+=a[:,:2]/5;pts[model][k].append(a[0,:2].tolist())
        for model in sums:
            records[fold][model]['five_seed_mean']={k:{metric:dict(**stats(a[:,j]),sample_sd=float(np.std(np.array(pts[model][k])[:,j],ddof=1))) for j,metric in enumerate(('AUROC','BA'))} for k,a in sums[model].items()}
        for s in list(range(42,47))+['five_seed_mean']:
            leader[fold][s]=invert(sums,lambda model,protocol,metric:records[fold][model][s][protocol][metric]['estimate'])
        # Shared-unit bootstrap differences and exact paired seed tests for every model pair and scoring pair.
        for metric,j in [('AUROC',0),('BA',1)]:
            cmp=[]
            def add(a,k,b,l):
                cmp.append(dict(a=a,protocol_a=k,b=b,protocol_b=l,**paired(np.array(pts[a][k])[:,j],np.array(pts[b][l])[:,j]),paired_unit_bootstrap_95_CI=np.quantile((sums[a][k]-sums[b][l])[1:,j],[.025,.975]).tolist()))
            for a,b in itertools.combinations(sums,2):
                for k in COLS_A:add(a,k,b,k)
            for a in sums:
                for k,l in itertools.combinations(COLS_A,2):add(a,k,a,l)
            tests[fold][metric]=cmp
        print('analyzed',fold,flush=True)
    write('exp2a_inspecsafe_vision.json',dict(protocols=records,leaderboard_inversions=leader,bootstrap_replicates=REPS,bootstrap='stratified release units; paired weights across models and scoring rules; mean-of-seeds bootstrap conditions on five fixed fits',probability_threshold=.5,majority_tie='normal; AUROC ranks binary majority decision',loso='fit on eligible original train views from four scenes and evaluate original test views of held-out scene; pooled concatenation combines disjoint held-out predictions',pvalues='two-sided; exploratory and unadjusted; sign flip minimum two-sided p=0.0625 for five nonzero pairs'))
    write('exp2a_theorem34_verification.json',dict(protocols=verifs,target='Theorem 3 uses the unit-uniform random-view risk/kernel, equal to inverse-weighted frames. Frame minus pooled-unit adds the aggregation remainder. Theorem 4 conservation for pooled decisions is evaluated by broadcasting a fixed unit score.',tolerance=1e-12))
    write('exp2a_paired_contrasts.json',tests)
    with gzip.open(ROOT/'exp2a_per_view_predictions.jsonl.gz','wt') as out:
        for p in predlist:
            with gzip.open(p,'rt') as f:
                for line in f:out.write(line)
def expb():
    allres={};alltests={};effects={};audits={}
    for ds in ('MPDD','AeBAD'):
        lg=ledger(ds);allres[ds]={};alltests[ds]={};effects[ds]={}
        moved=[r for r in lg.values() if r['split_original']=='test' and r['split_final']=='train']
        audits[ds]=dict(split_counts=dict(collections.Counter('|'.join([r['split_original'],r['split_final'],str(r['label'])]) for r in lg.values())),original_test_anomalies=sum(r['split_original']=='test' and r['label']==1 for r in lg.values()),original_test_anomalies_moved_to_train=sum(r['label'] for r in moved),origin_by_label=dict(collections.Counter(r['annotation_origin']+'|'+str(r['label']) for r in lg.values())))
        subset={p for p,r in lg.items() if r['split_original']=='test' and r['split_final']=='test'}
        overlap_union=sorted(p for p,r in lg.items() if r['split_original']=='test' or r['split_final']=='test')
        union_id={p:i for i,p in enumerate(overlap_union)}
        paired_counts=clusters(np.array([lg[p]['label'] for p in overlap_union]))
        published_boot={}
        for split in ('split_original','split_final'):
            tr=[r for r in lg.values() if r[split]=='train'];te=[r for r in lg.values() if r[split]=='test']
            audits[ds][split+'_exact_hash_overlap']={k:len({r[k] for r in tr}&{r[k] for r in te}) for k in ('raw_sha256','clean_sha256')}
        raw={};points={};means={}
        for split in ('split_original','split_final'):
            for p in sorted((RESULTS/ds/split).glob('*.jsonl.gz')):
                rs=predictions(p);fst=rs[0];model=code(fst);s=fst['seed']
                for scope in ('published_test','common_heldout'):
                    cell=split+'/'+scope
                    rr=rs if scope=='published_test' else [r for r in rs if r['path'] in subset]
                    u,first,g,m,y,pr=unpack(rr);assert np.all(m==1)
                    if cell not in raw:raw[cell]=clusters(y)
                    met=values(pr,y,g,np.ones(len(g)),raw[cell])
                    if scope=='published_test':
                        shared=values(pr,y,np.array([union_id[r['path']] for r in rr]),np.ones(len(g)),paired_counts)
                        published_boot.setdefault(split,{}).setdefault(model,np.zeros_like(met))
                        published_boot[split][model]+=shared/5
                    agg=allres[ds].setdefault(cell,{}).setdefault(model,{});assert s not in agg
                    agg[s]={metric:stats(met[:,j]) for j,metric in enumerate(COLS_B)}
                    points.setdefault(cell,{}).setdefault(model,[]).append((s,met[0]))
                    means.setdefault(cell,{}).setdefault(model,np.zeros_like(met));means[cell][model]+=met/5
        for cell,ms in means.items():
            alltests[ds][cell]={}
            assert len(ms)==5
            for model,arr in ms.items():
                points[cell][model]=np.array([v for s,v in sorted(points[cell][model])])
                assert len(points[cell][model])==5
                allres[ds][cell][model]['five_seed_mean']={metric:dict(**stats(arr[:,j]),sample_sd=float(points[cell][model][:,j].std(ddof=1))) for j,metric in enumerate(COLS_B)}
            for a,b in itertools.combinations(ms,2):
                alltests[ds][cell][a+' vs '+b]={metric:paired(points[cell][a][:,j],points[cell][b][:,j]) for j,metric in enumerate(COLS_B)}
        for scope in ('published_test','common_heldout'):
            aa='split_final/'+scope;bb='split_original/'+scope
            effects[ds][scope]={}
            for model in means[aa]:
                delta=means[aa][model]-means[bb][model]
                res={metric:paired(points[aa][model][:,j],points[bb][model][:,j]) for j,metric in enumerate(COLS_B)}
                if scope=='common_heldout':
                    for j,metric in enumerate(COLS_B):res[metric]['paired_image_bootstrap_95_CI']=np.quantile(delta[1:,j],[.025,.975]).tolist()
                else:
                    d=published_boot['split_final'][model]-published_boot['split_original'][model]
                    for j,metric in enumerate(COLS_B):res[metric]['paired_image_bootstrap_95_CI']=np.quantile(d[1:,j],[.025,.975]).tolist()
                effects[ds][scope][model]=res
    write('exp2b_cross_release_contamination.json',dict(results=allres,split_audit=audits,final_minus_original=effects,paired_tests=alltests,bootstrap_replicates=REPS,interpretation='Published held-out sets differ. The common held-out contrast controls image composition; training-set size, class supervision, and normal composition can still change. Normal-only memory banks discard anomalous training images. Original FT has only negative BCE targets; its ranking is descriptive, not a trained two-class decision boundary.'))
    with gzip.open(ROOT/'exp2b_per_image_predictions.jsonl.gz','wt') as out:
        for ds in ('MPDD','AeBAD'):
            for p in sorted((RESULTS/ds).glob('*/*.jsonl.gz')):
                with gzip.open(p,'rt') as f:
                    for line in f:out.write(line)
if __name__=='__main__':
    (expa if sys.argv[1]=='a' else expb)()

