import collections
import itertools
import re
from runtime import *
from metrics import stats
from fits import CANON,MODERN

def safe_mean(v):
    return float(np.mean(v)) if len(v) and all(z is not None for z in v) else None
def ratio(n,d):
    return n/d if d else None

def main():
    header=collections.defaultdict(set)
    for r in map(json.loads,(OUT/'inputs'/'sensor_members.jsonl').open()):
        header[r['split'],r['unit']].add(r['sensor_type'])
        if re.search(r'radar|毫米波|雷达',r['name'],re.I):
            header[r['split'],r['unit']].add('radar_name')
    inv=list(map(json.loads,(OUT/'inputs'/'release_unit_availability.jsonl').open()))
    for r in inv:
        derived=header[r['split'],r['unit']]-{'radar_name'}
        assert set(r['sensor_types'])==derived
        scene,level,platform,_=r['unit'].rsplit('-',3)
        r.update(scene=scene,platform=platform)
    result={'definitions':{
        'near':'Unit has at least one cross-split byte-distinct view pair passing the specified gate; InspecSafe uses fit-eligible train, external uses split_original train.',
        'view_overlap':'Individual test views that have a qualifying train partner. Unit counts include any such member.',
        'accuracy':'binary unit mean probability >= 0.5; table averages separately scored fixed seeds 42..46 with equal weight; drop_near_to_far=accuracy_near minus accuracy_far.',
        'header':'Denominator is the release-unit inventory for this stratum. RGB_annotation_still is staged decoded RGB; RGB_visible_video, IR, LiDAR, Audio and Radar are member headers. Radar counts explicitly named radar members; unobserved sensor payload and synchronization are undetermined.',
        'scope':'All/staged counts describe the staged ledger; test metrics use official held-out units. Release header inventory covers additional unstaged units.',
        'external_training':'Original external training splits contain normal images only. Classification accuracy for learned FT/LP models at 0.5 can reflect that single-class supervision.'},
        'datasets':{}}
    for ds in ('inspec','MPDD','AeBAD'):
        rows=ledger(ds)
        spec=read(OUT/'forensics'/f'{ds}_suspects.json.gz')
        split='split' if ds=='inspec' else 'split_original'
        te={r['unit']:r for r in rows if r[split]=='test'}
        units=np.asarray(spec['units'])
        assert set(units)==set(te)
        y=np.asarray(spec['labels'])
        near={k:np.isin(units,v['test_near']) for k,v in spec['regimes'].items()}
        near_views={k:set(v['test_near_views']) for k,v in spec['regimes'].items()}
        pr='official' if ds=='inspec' else 'split_original'
        models=collections.defaultdict(dict)
        for p in sorted((OUT/'unit_predictions'/ds/pr).glob('*.jsonl.gz')):
            with gzip.open(p,'rt') as fp:rr=list(map(json.loads,fp))
            assert np.array_equal(units,[v['unit'] for v in rr]) and np.array_equal(y,[v['label'] for v in rr])
            m=rr[0]['model']+' / '+rr[0]['loss']
            models[m][rr[0]['seed']]=np.asarray([v['prob'] for v in rr])
        assert len(models)==(16 if ds=='inspec' else 11)
        assert all(sorted(q)==SEEDS for q in models.values())
        if ds=='inspec':
            strs={'all':(None,None)}
            for field in ('scene','platform'):
                for v in sorted({r[field] for r in rows}):
                    strs[field+'/'+v]=(v,None) if field=='scene' else (None,v)
            for sc,pl in itertools.product(sorted({r['scene'] for r in rows}),sorted({r['platform'] for r in rows})):
                strs['scene_platform/'+sc+'/'+pl]=(sc,pl)
            def match(r,t):
                sc,pl=t
                return (sc is None or r['scene']==sc) and (pl is None or r['platform']==pl)
        else:
            field='category_original' if ds=='MPDD' else 'domain'
            if ds=='AeBAD':
                for r in rows:
                    z=re.search(r'_(background|illumination|view|same)_',r['image_id'])
                    assert z,r['image_id']
                    r[field]=z[1]
            levels=sorted({r[field] for r in rows})
            assert len(levels)==(6 if ds=='MPDD' else 4)
            strs={'all':None,**{v:v for v in levels}}
            def match(r,t):
                return t is None or r[field]==t
        strata={}
        for name,t in strs.items():
            part=[r for r in rows if match(r,t)]
            selected=np.asarray([match(te[u],t) for u in units],dtype=bool)
            onlytest=[r for r in part if r[split]=='test']
            def overview(rr):
                uu={r['unit']:r['label'] for r in rr}
                return dict(units=len(uu),views=len(rr),anomaly_units=sum(uu.values()),anomaly_views=sum(r['label'] for r in rr),
                    anomaly_prevalence_U=ratio(sum(uu.values()),len(uu)),anomaly_prevalence_F=ratio(sum(r['label'] for r in rr),len(rr)))
            obj={'counts':{q:overview(rr) for q,rr in [('all_staged',part),('train',[r for r in part if r[split]=='train']),('test',onlytest)]},
                 'overlap':{},'models':{},'families':{}}
            for k,sel in near.items():
                nu=int(np.count_nonzero(sel&selected))
                nv=sum(r['path'] in near_views[k] for r in onlytest)
                obj['overlap'][k]=dict(near_units=nu,unit_rate=ratio(nu,int(selected.sum())),near_views=nv,view_rate=ratio(nv,len(onlytest)))
            if ds=='inspec':
                obj['counts']['fit_eligible_train']=overview([r for r in part if r['fit_eligible']])
                relevant=[r for r in inv if match(r,t)]
                obj['release_header_availability']={}
                for scope in ('all','train','test'):
                    hh=[r for r in relevant if scope=='all' or r['split']==scope]
                    hu={(r['split'],r['unit']) for r in hh}
                    rgb={(r['split'],r['unit']) for r in part}
                    values={'RGB_annotation_still':len(hu&rgb)}
                    for modality,tag in [('RGB_visible_video','visible_video'),('IR','infrared_video'),('LiDAR','point_cloud_bag'),('Audio','audio'),('Radar','radar_name')]:
                        values[modality]=sum(tag in header[key] for key in hu)
                    obj['release_header_availability'][scope]={'denominator_units':len(hu),'available_units':values,'rates':{key:ratio(n,len(hu)) for key,n in values.items()}}
            for m,ss in models.items():
                scores={}
                for s,p in ss.items():
                    def accuracy(mask):
                        return float(np.mean((p[mask]>=.5)==y[mask])) if mask.any() else None
                    near_far={}
                    for k,sel in near.items():
                        a,b=accuracy(selected&sel),accuracy(selected&~sel)
                        near_far[k]=dict(near=a,far=b,drop_near_to_far=a-b if a is not None and b is not None else None)
                    summary=stats(y[selected],p[selected],np.ones(int(selected.sum()))) if selected.any() else {}
                    scores[s]=dict(accuracy=accuracy(selected),metrics={k:summary.get(k) for k in ['BA','AUROC','F1','Brier']},near_far=near_far)
                obj['models'][m]=dict(five_seed_accuracy=safe_mean([v['accuracy'] for v in scores.values()]),
                    five_seed_metrics={k:safe_mean([v['metrics'][k] for v in scores.values()]) for k in ['BA','AUROC','F1','Brier']},
                    five_seed_near_far={k:{q:safe_mean([v['near_far'][k][q] for v in scores.values()]) for q in ('near','far','drop_near_to_far')} for k in near},
                    per_seed=scores)
            for fam,keys in [('canonical_CNN_FT',[m for m in models if m.startswith(('ResNet','MobileNet')) and '-FT /' in m]),('modern_FT',[m for m in models if m.startswith(('ConvNeXt','ViT','Swin')) and '-FT /' in m]),('modern_LP',[m for m in models if m.startswith(('ConvNeXt','ViT','Swin')) and '-LP /' in m])]:
                obj['families'][fam]=dict(models=keys,accuracy=safe_mean([obj['models'][m]['five_seed_accuracy'] for m in keys]),
                                near_far={k:{q:safe_mean([obj['models'][m]['five_seed_near_far'][k][q] for m in keys]) for q in ('near','far','drop_near_to_far')} for k in near})
            strata[name]=obj
        result['datasets'][ds]=dict(protocol=pr,strata=strata,ledger_sha256=sha(DATA/(ds+'_ledger.jsonl')))
    dump(OUT/'scenario_asset_forensics.json',result)
if __name__=='__main__':main()
