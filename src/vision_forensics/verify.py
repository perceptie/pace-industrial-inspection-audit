from runtime import *
import collections
import itertools

def check_exports():
    for dataset in ('inspec','MPDD','AeBAD'):
        for form in ('canonical','expanded'):
            p=OUT/'panels'/form/(dataset+'.npz')
            data=np.load(p,allow_pickle=False)
            scores=data['p'];units=data['units'];labels=data['y']
            methods=data['models']
            assert sorted(units)==units.tolist() and np.isfinite(scores).all() and set(labels.tolist())=={0,1}
            for mi,name in enumerate(methods):
                m,l=name.split(' / ')
                for sj,s in enumerate(SEEDS):
                    folder='official' if dataset=='inspec' else 'split_original'
                    ufile=OUT/'unit_predictions'/dataset/folder/f'{m}_{l}_{s}.jsonl.gz'
                    with gzip.open(ufile,'rt') as stream: rr=list(map(json.loads,stream))
                    assert units.tolist()==[r['unit'] for r in rr]
                    assert np.array_equal(scores[mi,sj],[r['prob'] for r in rr])
        canon=np.load(OUT/'panels'/'canonical'/(dataset+'.npz'))
        new=np.load(OUT/'panels'/'expanded'/(dataset+'.npz'))
        for name in canon['models']:
            assert np.array_equal(canon['p'][canon['models'].tolist().index(name)], new['p'][new['models'].tolist().index(name)])
    counts={}
    for form in ('canonical','expanded'):
        for target in ('exp2a_per_view_predictions.jsonl.gz','exp2b_per_image_predictions.jsonl.gz'):
            file=OUT/'panels'/form/target
            counter=collections.Counter()
            with gzip.open(file,'rt') as stream:
                for r in map(json.loads,stream):
                    counter[(r['dataset'],r['protocol'],r['model'],r['loss'],r['seed'])]+=1
            assert len(counter)=={('canonical','exp2a'):300,('canonical','exp2b'):100,('expanded','exp2a'):330,('expanded','exp2b'):160}[form,target[:5]]
            counts[form+'/'+target]=dict(cells=len(counter),prediction_rows=sum(counter.values()))
    return counts

def check_stats():
    modern=read(OUT/'causal'/'exp10_causal_retrain_expanded.json')
    canon=read(OUT/'causal'/'exp10_causal_retrain_canonical.json')
    dist=read(OUT/'forensics'/'exp_b_multimetric_distortion.json')
    a2=read(OUT/'canonical'/'exp2a_inspecsafe_vision.json')
    max1=0.;max2=0.;matches=0
    for k,reg in modern['regimes'].items():
        for m,mr in reg['models'].items():
            if m in canon['models']:
                for met in ('BA','AUROC','F1','Brier'):
                    for what in ('did','delta_near','delta_far'):
                        observed=mr[what][met]
                        other=canon['regimes'][k]['models'][m][what][met]
                        assert np.allclose([observed['estimate'],*observed['ci95'],*observed['per_seed']],[other['estimate'],*other['ci95'],*other['per_seed']],atol=1e-13,rtol=0)
            for met in ('BA','AUROC','F1','Brier'):
                for j,s in enumerate(SEEDS):
                    val=mr['full_test']['Full'][met]['per_seed'][j]
                    ref=dist['per_seed_scores']['official'][m][str(s)]['unit_mean'][met]
                    max1=max(max1,abs(val-ref))
                    if m in canon['models'] and met in ('BA','AUROC'):
                        max2=max(max2,abs(a2['protocols']['official'][m][str(s)]['Unit-mean'][met]['estimate']-val))
                    matches+=1
    assert max(max1,max2)<1e-12
    return dict(paired_full_metric_checks=matches,causal_vs_distortion_max_abs=max1,causal_vs_original_scoring_max_abs=max2)
def check_partitions():
    source=read(OUT/'scenario_asset_forensics.json')['datasets']
    partitions={}
    for ds,block in source.items():
        strata=block['strata']
        scopes=({'scene':[n for n in strata if n.startswith('scene/')],
                 'platform':[n for n in strata if n.startswith('platform/')],
                 'scene_platform':[n for n in strata if n.startswith('scene_platform/')]}
                if ds=='inspec' else {'category_or_regime':[n for n in strata if n!='all']})
        partitions[ds]={}
        for label,names in scopes.items():
            for field in ('units','views','anomaly_units','anomaly_views'):
                assert sum(strata[n]['counts']['test'][field] for n in names)==strata['all']['counts']['test'][field]
            for regime in ('S1','S2','S3'):
                for field in ('near_units','near_views'):
                    assert sum(strata[n]['overlap'][regime][field] for n in names)==strata['all']['overlap'][regime][field]
            if ds=='inspec':
                h=strata['all']['release_header_availability']
                for scope,counts in h.items():
                    selected=[strata[n]['release_header_availability'][scope] for n in names]
                    assert sum(r['denominator_units'] for r in selected)==counts['denominator_units']
                    for mod,v in counts['available_units'].items():
                        assert sum(r['available_units'][mod] for r in selected)==v
            partitions[ds][label]=names
    return partitions
def verify():
    return dict(panels=check_exports(),scores=check_stats(),verified_scenario_partitions=check_partitions())
if __name__=='__main__':
    dump(OUT/'validation.json',verify())
