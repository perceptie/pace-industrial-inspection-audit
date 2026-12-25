"""Paired unit inference using stratified count vectors shared by arms, seeds and models."""
import ctypes
import itertools
from collections import Counter
import subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
from common import *

MET = ['BA','AUROC','F1','Brier','ErrorRate']
B = 10000
TOL = 1e-12

def compiled():
    scratch=OUT/'.runtime'; scratch.mkdir(exist_ok=True)
    dst=scratch/'weighted_metrics.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(OUT/'code/weighted_metrics.cpp'),'-o',str(dst)],check=True)
    lib=ctypes.CDLL(str(dst))
    def ptr(dtype): return ndpointer(dtype,flags='C_CONTIGUOUS')
    lib.evaluate.argtypes=[ctypes.c_int,ctypes.c_int,ptr(np.uint16),ptr(np.int32),
       ptr(np.uint8),ptr(np.uint8),ptr(np.uint8),ptr(np.float64),ptr(np.float64)]
    lib.evaluate.restype=None
    return lib

def draws(y,rng):
    # Row zero is the observed sample; every other row is one with-replacement resample.
    counts=np.ones((B+1,len(y)),dtype=np.uint16)
    for lab in [0,1]:
        idx=np.flatnonzero(y==lab)
        assert len(idx)>0
        counts[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
        assert (counts[:,idx].sum(1)==len(idx)).all()
    return counts

def independent_metrics(y,p,w):
    pos=y==1; neg=~pos
    hard=p>=.5
    tp=w[pos&hard].sum(); fp=w[neg&hard].sum(); P=w[pos].sum(); N=w[neg].sum()
    pair=(p[pos,None]>p[None,neg])+.5*(p[pos,None]==p[None,neg])
    return [.5*(tp/P+1-fp/N), (w[pos]@pair@w[neg])/(P*N), 2*tp/(P+tp+fp),
            np.average((p-y)**2,weights=w),(P-tp+fp)/(P+N)]

def scores(lib, probabilities, y, counts):
    # Axis order is model, seed, (observation + B bootstrap draws), metric.
    out=np.empty((len(MODELS),len(SEEDS),len(counts),len(MET)))
    for i,model in enumerate(MODELS):
        for j,p in enumerate(probabilities[i]):
            order=np.argsort(p,kind='stable').astype('int32'); ranked=p[order]; yy=y[order]
            args=[order,yy.astype('uint8'),(ranked>=.5).astype('uint8'),
                np.r_[ranked[:-1]!=ranked[1:],True].astype('uint8'),(ranked-yy)**2]
            lib.evaluate(len(counts),len(y),counts,*args,out[i,j])
            # Independent direct positive-negative pairing for point and two actual replicates.
            for b in [0,1,17]:
                assert np.allclose(out[i,j,b],independent_metrics(y,p,counts[b].astype(float)),rtol=0,atol=2e-14),(model,j,b)
    return out

def summarize(sample):
    # sample is shape (5 seeds, 10001 draws). Fixed fits; bootstrap only samples units.
    mean=sample.mean(axis=0)
    seeds=sample[:,0]
    point=float(mean[0])
    pos=int(sum(seeds>TOL)); neg=int(sum(seeds< -TOL)); ties=len(seeds)-pos-neg
    matching=pos if point>TOL else neg if point< -TOL else ties
    ci=np.quantile(mean[1:],[.025,.975],method='linear').tolist()
    return dict(estimate=point,ci95=ci,per_seed=seeds.tolist(),n_positive=pos,n_negative=neg,n_tied=ties,
                agreement_with_estimate=matching)

def summarize_all(data):
    return {key:summarize(data[:,:,j]) for j,key in enumerate(MET)}

def rankings(arr, metric):
    j=MET.index(metric); values=arr[:,:,0,j].mean(axis=1)
    utility=values if metric not in ['Brier','ErrorRate'] else -values
    rank=(1+(utility[None,:]>utility[:,None]+TOL).sum(axis=1)).tolist()
    per_seed={}
    for t,s in enumerate(SEEDS):
        v=arr[:,t,0,j]*(-1 if metric in ['Brier','ErrorRate'] else 1)
        positions=1+(v[None,:]>v[:,None]+TOL).sum(axis=1)
        per_seed[str(s)]=dict(zip(MODELS,positions.tolist()))
    winners=[m for m,r in zip(MODELS,rank) if r==1]
    return dict(ranks=dict(zip(MODELS,rank)),winner=winners,per_seed_ranks=per_seed,
                winner_seeds={m:sum(row[m]==1 for row in per_seed.values()) for m in winners})

def compare_flips(before,purge,metric):
    j=MET.index(metric); direction=-1 if metric=='Brier' else 1
    result=[]
    for i,k in itertools.combinations(range(len(MODELS)),2):
        prev=direction*(before[i,:,:,j]-before[k,:,:,j])
        cur=direction*(purge[i,:,:,j]-purge[k,:,:,j])
        p=prev[:,0].mean(); c=cur[:,0].mean()
        if (p>TOL and c< -TOL) or (p< -TOL and c>TOL):
            ps=np.sign(p); cs=np.sign(c)
            result.append(dict(a=MODELS[i],b=MODELS[k],before_gap=summarize(prev),after_gap=summarize(cur),
                     change_in_gap=summarize(cur-prev),
                     jointly_reversed_seeds=int(sum((ps*prev[:,0]>TOL)&(cs*cur[:,0]>TOL))),
                     seeds_with_any_strict_reversal=int(sum(((prev[:,0]>TOL)&(cur[:,0]< -TOL))|((prev[:,0]< -TOL)&(cur[:,0]>TOL))))))
    return result

def main():
    spec=read('design.json.gz')
    base=read('baseline.json.gz')
    y=np.array(spec['labels'],dtype='int32'); units=np.array(spec['units'])
    archive=dict(unit_ids=spec['units'],unit_labels=spec['labels'],unit_scenes=spec['scenes'],
                 unit_test_view_counts=spec['test_view_counts'],seeds=SEEDS,models=MODELS,probabilities={'Full':base},
                 description='Model -> seed -> probabilities in unit_ids order; unrounded float64 mean view probabilities; Parity-Full is fresh seed 42.')
    archive['probabilities']['Parity-Full']={}
    receipts=[]
    for arm in ['Parity-Full']+[a+'-'+k for k in REGIMES for a in ['Purge','RandMatch']]:
        archive['probabilities'][arm]={}
        for model in MODELS:
            block=archive['probabilities'][arm][model]={}
            for s in ([42] if arm=='Parity-Full' else SEEDS):
                result=read(cell(arm,model,s))
                assert (result['arm'],result['model'],result['seed'])==(arm,model,s)
                p=result.pop('p')
                assert len(p)==810 and np.logical_and(np.array(p)>=0,np.array(p)<=1).all()
                block[str(s)]=p
                c=spec['full_counts'] if arm=='Parity-Full' else (spec['regimes'][arm.split('-')[1]]['purge_remaining'] if arm.startswith('Purge') else spec['regimes'][arm.split('-')[1]]['random_summary'][str(s)]['remaining'])
                assert (c['units'],c['views'])==(result['train_units'],result['train_views'])
                assert result['fit_views']==c['views']-(c['anomaly_views'] if 'normal-only' in model else 0)
                receipts.append(result)
    dump('unit_predictions.json.gz',archive)
    probs={a:np.array([[v[m][str(s)] for s in SEEDS] for m in MODELS]) for a,v in archive['probabilities'].items() if a!='Parity-Full'}
    out=dict(seeds=SEEDS,models=MODELS,metrics=MET,bootstrap=dict(replicates=B,method='paired percentile, linear quantiles; fixed training seeds; same draw across all fits, arms and models',
             full_rng_seed=202612010,near_far_rng_seeds=[202612011,202612012,202612013],full_strata='label',did_strata='near_flag x label',sign_tolerance=TOL,
             metric_direction='raw differences except leaderboard gaps: higher-is-better oriented, i.e. negated Brier',multiplicity='pointwise unadjusted 95% intervals'),
             full_training_counts=spec['full_counts'],baseline_verification=spec['baseline_verification'],
             baseline_seed42_parity=read('parity.json'),regimes={},receipts=receipts,
             input_sha256=spec['inputs'],prediction_archive_sha256=sha(OUT/'unit_predictions.json.gz'),
             design_manifest='design.json.gz',design_sha256=sha(OUT/'design.json.gz'))
    release=VISION/'results/final/inspecsafe_rgb_payload_validation.json'
    out['dataset']=dict(name='InspecSafe-V1',publisher_revision=json.loads(release.read_text())['pinned_revision'],
                        payload_validation_sha256=sha(release),split='official',train_filter='fit_eligible',
                        test_units=len(y),test_views=sum(spec['test_view_counts']))
    lib=compiled()
    # Validate the AUC tie convention on constructed tied positive-negative pairs as well.
    yy=np.array([0,1,0,1]); pp=np.array([.5,.5,.8,.2])
    c=draws(yy,np.random.default_rng(712))
    scores(lib,np.tile(pp,(9,5,1)),yy,c[:18])
    full_counts=draws(y,np.random.default_rng(202612010))
    full=scores(lib,probs['Full'],y,full_counts)
    prior_source=PROBE1/'exp_b_multimetric_distortion.json'
    prior=json.loads(prior_source.read_text())['per_seed_scores']['official']
    max_error=max(abs(float(full[i,j,0,t])-prior[m][str(s)]['unit_mean'][metric])
                  for i,m in enumerate(MODELS) for j,s in enumerate(SEEDS)
                  for t,metric in enumerate(MET[:4]))
    assert max_error<1e-13
    out['probe1_baseline_metric_check']=dict(comparisons=180,max_abs_difference=max_error,
                                            source_sha256=sha(prior_source))
    for t,k in enumerate(REGIMES):
        names=['RandMatch-'+k,'Purge-'+k]
        near=np.isin(units,spec['regimes'][k]['test_near'])
        f=[full]+[scores(lib,probs[n],y,full_counts) for n in names]
        d=dict(train_design=spec['regimes'][k],test_counts={str(int(b)):dict(total=int((near==b).sum()),positive=int(y[near==b].sum())) for b in [False,True]},models={},leaderboards={},pairwise_flips={},group_did={},group_contrasts={})
        rng=np.random.default_rng(202612011+t)
        deltas=[]; subgroup=[]
        for flag in [True,False]:
            sub=near==flag
            counts=draws(y[sub],rng)
            a,b=[scores(lib,probs[n][:,:,sub],y[sub],counts) for n in names]
            deltas.append(b-a)
            subgroup.append((a[:,:,0,:].copy(), b[:,:,0,:].copy()))
        did=deltas[0]-deltas[1]
        for i,m in enumerate(MODELS):
            d['models'][m]=dict(
                full_test={n:summarize_all(z[i]) for n,z in zip(['Full',*names],f)},
                full_shifts={'Purge-Full':summarize_all(f[2][i]-f[0][i]),'Purge-RandMatch':summarize_all(f[2][i]-f[1][i])},
                subgroup_per_seed={sub:{arm:{metric:v[i,:,j].tolist() for j,metric in enumerate(MET)}
                      for arm,v in zip(names,values)} for sub,values in zip(['near','far'],subgroup)},
                delta_near=summarize_all(deltas[0][i]),delta_far=summarize_all(deltas[1][i]),did=summarize_all(did[i]))
        groups={'FT5':list(range(5)), 'LP2':[5,6], 'MIL':[7], 'Mahalanobis':[8]}
        group_mean={g:did[idx].mean(axis=0) for g,idx in groups.items()}
        d['group_members']={g:[MODELS[i] for i in idx] for g,idx in groups.items()}
        d['group_did']={g:summarize_all(z) for g,z in group_mean.items()}
        for g in ['LP2','MIL','Mahalanobis']:
            d['group_contrasts']['FT5-'+g]=summarize_all(group_mean['FT5']-group_mean[g])
        for metric in MET[:4]:
            ranks={n:rankings(z,metric) for n,z in zip(['Full',*names],f)}
            shifts={n:{m:ranks[names[1]]['ranks'][m]-ranks[n]['ranks'][m] for m in MODELS} for n in ['Full',names[0]]}
            d['leaderboards'][metric]=dict(arms=ranks,purge_rank_minus=shifts)
            d['pairwise_flips'][metric]={n:compare_flips(before,f[2],metric) for n,before in zip(['Full',names[0]],f[:2])}
        out['regimes'][k]=d
        print('analyzed',k,flush=True)
    dump('exp10_causal_retrain.json',out)

if __name__=='__main__':
    main()
