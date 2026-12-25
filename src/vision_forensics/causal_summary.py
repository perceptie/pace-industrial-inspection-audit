import collections
import ctypes
import itertools
import time
from numpy.ctypeslib import ndpointer
from runtime import *
from fits import CANON,MODERN
import analyze as a

def main(kind):
    start=time.monotonic()
    data=read(OUT/'causal'/'design.json.gz')
    units=data['units']
    y=np.asarray(data['labels'])
    suffix='canonical' if kind=='canonical' else 'expanded'
    configs=CANON if kind=='canonical' else CANON+MODERN
    models=[m+' / '+l for m,l in configs]
    a.MODELS=models
    a.OUT=OUT
    lib=a.compiled()
    base={}
    for m,l in configs:
        name=m+' / '+l
        base[name]={}
        for s in SEEDS:
            path=OUT/'predictions'/'inspec'/'official'/f'{m}_{l}_{s}.jsonl.gz'
            rec=read(path.with_suffix('').with_suffix('.receipt.json'))
            assert rec['evidence_sha256']==sha(path)
            by=collections.defaultdict(list)
            with gzip.open(path,'rt') as fp:
                for r in map(json.loads,fp):
                    by[r['unit']].append((r['path'],r['prob']))
            assert sorted(by)==units
            base[name][str(s)]=[sum(v for _,v in sorted(by[u]))/len(by[u]) for u in units]
    parity={}
    for m,l in CANON:
        name=m+' / '+l
        r=read(OUT/'causal'/'runs'/f'Parity-Full__{m}__{l}__42.json.gz')
        p=np.array(r['p'])
        ref=np.array(base[name]['42'])
        parity[name]=dict(max_abs_prob_diff=float(abs(p-ref).max()),hard_disagreements=int(np.count_nonzero((p>=.5)!=(ref>=.5))))
    assert all(p['max_abs_prob_diff']<=1e-6 and p['hard_disagreements']==0 for p in parity.values()),parity
    dump(OUT/'causal'/'parity.json',parity)
    probs={}
    separate={'Full':base}
    receipts=[]
    for k,reg in data['regimes'].items():
        for a1 in ('RandMatch','Purge'):
            arm=a1+'-'+k
            prob={}
            for m,l in configs:
                name=m+' / '+l
                prob[name]={}
                for s in SEEDS:
                    r=read(OUT/'causal'/'runs'/f'{arm}__{m}__{l}__{s}.json.gz')
                    assert (r['arm'],r['model'],r['seed'])==(arm,name,s)
                    c=reg['purge_remaining'] if a1=='Purge' else reg['random_summary'][str(s)]['remaining']
                    assert (r['train_views'],r['train_units'],r['fit_views'])==(c['views'],c['units'],c['views']-(c['anomaly_views'] if l=='normal-only' else 0))
                    p=np.array(r.pop('p'))
                    assert p.shape==(810,) and np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
                    prob[name][str(s)]=p.tolist()
                    receipts.append(r)
            separate[arm]=prob
    dump(OUT/'causal'/f'unit_predictions_{suffix}.json.gz',dict(unit_ids=units,unit_labels=y.tolist(),unit_scenes=data['scenes'],unit_test_view_counts=data['test_view_counts'],models=models,seeds=SEEDS,probabilities=separate))
    probs={arm:np.asarray([[q[m][str(s)] for s in SEEDS] for m in models]) for arm,q in separate.items()}
    groups={'FT5':list(range(5)),'LP2':[5,6],'MIL':[7],'Mahalanobis':[8]}
    contrasts=[('FT5','LP2'),('FT5','MIL'),('FT5','Mahalanobis')]
    if kind!='canonical':
        groups.update(ModernFT3=[i for i in range(9,len(models)) if '-FT /' in models[i]],
                      ModernLP3=[i for i in range(9,len(models)) if '-LP /' in models[i]])
        groups.update(FT8=groups['FT5']+groups['ModernFT3'],LP5=groups['LP2']+groups['ModernLP3'])
        contrasts.extend([('ModernFT3','ModernLP3'),('FT8','LP5')])
    W=a.draws(y,np.random.default_rng(202612010))
    full=a.scores(lib,probs['Full'],y,W)
    out=dict(models=models,seeds=SEEDS,metrics=a.MET,baseline_seed42_parity=parity,regimes={},receipts=receipts,
             input_sha256=data['inputs'],design_sha256=sha(OUT/'causal'/'design.json.gz'),
             group_members={k:[models[i] for i in v] for k,v in groups.items()},
             bootstrap=dict(replicates=10000,strata='near x label for DiD; label for all-test scores',near_far_seeds=[202612011,202612012,202612013],full_seed=202612010,interval='pointwise percentile 95%, joint paired draws across arms, models and five fixed seeds',delta='(purge minus matched random near) minus (purge minus matched random far); raw metric, Brier lower is better'))
    for j,(k,regime) in enumerate(data['regimes'].items()):
        arms=['RandMatch-'+k,'Purge-'+k]
        f=[full]+[a.scores(lib,probs[n],y,W) for n in arms]
        near=np.isin(units,regime['test_near'])
        rng=np.random.default_rng(202612011+j)
        deltas=[];point=[]
        for mask in [near,~near]:
            sub=a.draws(y[mask],rng)
            rand,purge=[a.scores(lib,probs[n][:,:,mask],y[mask],sub) for n in arms]
            deltas.append(purge-rand)
            point.append([rand[:,:,0,:].copy(),purge[:,:,0,:].copy()])
        did=deltas[0]-deltas[1]
        gr={g:did[ix].mean(0) for g,ix in groups.items()}
        block=dict(test_counts={key:dict(total=int(sel.sum()),positive=int(y[sel].sum())) for key,sel in [('near',near),('far',~near)]},
                   group_did={g:a.summarize_all(v) for g,v in gr.items()},
                   group_contrasts={g+'-'+h:a.summarize_all(gr[g]-gr[h]) for g,h in contrasts},models={},leaderboards={},pairwise_flips={})
        for i,m in enumerate(models):
            block['models'][m]=dict(full_test={n:a.summarize_all(z[i]) for n,z in zip(['Full',*arms],f)},
              full_shifts={'Purge-Full':a.summarize_all(f[2][i]-f[0][i]),'Purge-RandMatch':a.summarize_all(f[2][i]-f[1][i])},
              subgroup_per_seed={sub:{arm:{met:v[i,:,t].tolist() for t,met in enumerate(a.MET)} for arm,v in zip(arms,vals)} for sub,vals in zip(['near','far'],point)},
              delta_near=a.summarize_all(deltas[0][i]),delta_far=a.summarize_all(deltas[1][i]),did=a.summarize_all(did[i]))
        for metric in a.MET[:4]:
            ranks={n:a.rankings(v,metric) for n,v in zip(['Full',*arms],f)}
            block['leaderboards'][metric]=ranks
            block['pairwise_flips'][metric]={n:a.compare_flips(v,f[2],metric) for n,v in zip(['Full',arms[0]],f[:2])}
        out['regimes'][k]=block
        print(kind,k,'analyzed',round(time.monotonic()-start,2),flush=True)
    out['analysis_seconds']=time.monotonic()-start
    dump(OUT/'causal'/f'exp10_causal_retrain_{suffix}.json',out)
if __name__=='__main__':main(sys.argv[1])
