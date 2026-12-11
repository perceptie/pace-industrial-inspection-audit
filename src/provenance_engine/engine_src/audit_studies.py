"""Source-bound ecosystem adapters and prespecified claim templates. Public/Unified VisA denotes the same image set twice."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,hashlib,json,math,statistics
from fractions import Fraction as F
from pace_core import ROOT,P,U,X,digest
from workload import ROOT
I=ROOT/'inputs';E=I/'evidence'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def SHA(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def entropy(counts):
    n=sum(counts)
    return -sum((v/n)*math.log2(v/n) for v in counts if v)
def assoc(rr,col):
    if not rr or any(r.get(col) is None for r in rr):return None
    by=defaultdict(Counter);ys=Counter()
    for r in rr:
        y=r['y'];by[str(r[col])][y]+=1;ys[y]+=1
    n=len(rr);hy=entropy(ys.values());mi=hy-sum(sum(c.values())/n*entropy(c.values()) for c in by.values())
    ba=None if not ys[0]*ys[1] else str(sum(max(F(c[0],ys[0]),F(c[1],ys[1])) for c in by.values())/2)
    tr=defaultdict(Counter);t0=Counter();evals=Counter();hit=Counter();unseen=0
    for r in rr:
        if r['split']=='train':tr[str(r[col])][r['y']]+=1;t0[r['y']]+=1
    for r in rr:
        if r['split']!='test' or not t0[0]*t0[1]:continue
        key=str(r[col]);unseen+=int(key not in tr);y=r['y'];p=int(tr[key][1]*t0[0]>tr[key][0]*t0[1])
        evals[y]+=1;hit[y]+=int(y==p)
    testba=str((F(hit[0],evals[0])+F(hit[1],evals[1]))/2) if evals[0]*evals[1] else None
    return dict(in_sample_optimal_balanced_accuracy=ba,train_fitted_test_ba=testba,test_unseen_keys=unseen,mi_bits=mi,nmi_y=mi/hy if hy else None,levels=len(by))
def releases():
    unified=I/'unified_iad_metadata.csv';pub=E/'revision_20261011/external/source/split_csv/1cls.csv'
    pubrows=read(pub);orig={};pr=[]
    for x in pubrows:
        key='visa_'+x['object'].lower()+'_'+x['label'].lower()+'_'+Path(x['image']).stem.lower()
        if key in orig:raise ValueError(key)
        orig[key]=x['split'];pr.append(dict(u=key,y=int(x['label']=='anomaly'),split=x['split'],m=1,category=x['object'],mask=int(bool(x['mask'])),mask_count=int(bool(x['mask']))))
    groups=defaultdict(list);matched=set()
    for x in read(unified):
        name={'VisA':'VisA-Unified','Large Scale Wood Defects':'LSWD','Simplified Object Detection for Manufacturing':'SODM'}.get(x['dataset'],x['dataset'])
        key=x['image_id'];o=x['split_original'] or None
        if name=='VisA-Unified':
            if key not in orig:raise KeyError(key)
            matched.add(key);o=orig[key]
        groups[name].append(dict(u=key,y=int(x['is_anomalous']),split=x['split_final'],orig='val' if o=='valid' else o,
           m=1,category=x['category_original'],dims=(x['image_width'],x['image_height']) if x['image_width'] and x['image_height'] else None,
           origin=x['annotation_origin'],mask=int(x['mask_available']),mask_count=int(bool(x['mask_path'])),native_split=x['split_original'] or None))
    assert matched==set(orig)
    groups['VisA-Publisher']=pr
    rf=E/'revision_20261010/metadata/reconstructed_units.csv';jf=E/'revision_20261010/contract/case_study_input.json'
    bundle=json.load(jf.open());joins=next(e['payload'] for e in bundle['evidence'] if e['kind']=='header_joins')
    joinmap={r['unit']:r.get('match_count') for r in joins['records']}
    groups['InspecSafe-V1']=[dict(u=x['unit'],y=int(x['anomaly']),split=x['split'],m=int(x['frame_count']),scene=x['scene'],platform=x['platform'],level=x['level'],category=x['scene']+'|'+x['platform'],sensor=joinmap.get(x['unit'])) for x in read(rf)]
    src={k:[str(unified.relative_to(ROOT))] for k in groups};src['VisA-Unified'].append(str(pub.relative_to(ROOT)));src['VisA-Publisher']=[str(pub.relative_to(ROOT))];src['InspecSafe-V1']=[str(p.relative_to(ROOT)) for p in (rf,jf)]
    fixed=E/'revision_20261010/metadata/test_predictions.jsonl';availability=E/'revision_20261010/metadata/release_unit_availability.jsonl'
    with fixed.open() as f:pred={r['unit']:r for r in map(json.loads,f) if r['method']=='lookup_scene'}
    with availability.open() as f:av={r['unit']:r for r in map(json.loads,f)}
    for r in groups['InspecSafe-V1']:
        r['sensor_types']=av[r['u']]['sensor_types']
        if r['split']=='test':
            z=pred[r['u']];assert z['y']==r['y'] and z['frame_count']==r['m']
            r.update(scores=[z['prediction']]*r['m'],weights=[str(F(1,r['m']))]*r['m'])
    src['InspecSafe-V1']+=[str(p.relative_to(ROOT)) for p in (fixed,availability,E/'revision_20261011/runtime/repaired_original_task.trace.json')]
    return groups,src
def stats(name,rr):
    n=len(rr);m=sum(r['m'] for r in rr);cls=Counter(r['y'] for r in rr)
    pairs=Counter((r.get('orig'),r['split']) for r in rr if r.get('orig'));den=sum(pairs.values());moves=pairs['test','train']+pairs['train','test']
    assert len({r['u'] for r in rr})==n
    origins_vs_mask=assoc([dict(r,y=r['mask']) for r in rr],'origin') if all('mask' in r and r.get('origin') is not None for r in rr) else None
    return dict(release=name,units=n,views=m,both_classes=bool(cls[0]*cls[1]),positives=cls[1],unit_anomaly_rate=str(F(cls[1],n)),frame_anomaly_rate=str(F(sum(r['y']*r['m'] for r in rr),m)),
        mean_m=str(F(m,n)),cv_m=statistics.pstdev([r['m'] for r in rr])/(m/n),multiplicity=dict(Counter(r['m'] for r in rr)),split_pairs={a+'->'+b:v for (a,b),v in pairs.items()},
        cross_release_comparable=den,test_to_train=pairs['test','train'] if den else None,train_to_test=pairs['train','test'] if den else None,
        two_direction_rate=str(F(moves,den)) if den else None,any_split_change_rate=str(F(sum(v for (a,b),v in pairs.items() if a!=b),den)) if den else None,
        origin_assoc=assoc(rr,'origin'),mask_assoc=assoc(rr,'mask'),origin_vs_mask_flag=origins_vs_mask,dimension_assoc=assoc(rr,'dims'),category_assoc=assoc(rr,'category'),
        scene_assoc=assoc(rr,'scene'),platform_assoc=assoc(rr,'platform'),grade_assoc=assoc(rr,'level'),
        no_sensor_header_units=sum(r['sensor']==0 for r in rr) if name=='InspecSafe-V1' else None)
def prepare(name,rr,src):
    roots=['rgb','category','label'];origins=sorted({r['origin'] for r in rr if r.get('origin')})
    if origins:roots.append('mask')
    if name=='VisA-Publisher':roots.append('mask')
    a=dict(rows=rr,complete=True,join_complete=True,parents={'input_tensor':['rgb'],'mask_input':['mask']},terminals=roots,origins={'mask':origins},sources={p:SHA(ROOT/p) for p in src})
    qs=[];oracle={}
    def add(id,k,expect,**kwargs):
        q=dict(id=id,kind=k,**kwargs);qs.append(q);oracle[id]=expect
    add('release_identity','split_separation',P);add('physical_identity','split_separation',U,scope='physical_asset')
    add('mission_identity','split_separation',U,scope='mission')
    for pair in (['test','train'],['train','test']):
        old=[r for r in rr if r.get('orig')]
        state=X if any([r['orig'],r['split']]==pair for r in old) else U if len(old)<len(rr) else P
        add('no_'+'_to_'.join(pair),'cross_release_split_drift',state,direction=pair)
    add('rgb_policy','declared_inputs_lineage',P,fields=['input_tensor'],allow=['rgb'])
    add('category_as_rgb','declared_inputs_lineage',X,fields=['category'],allow=['rgb'])
    add('mask_policy','declared_inputs_lineage',X if 'generated_empty_normal' in origins else P if 'mask' in roots else U,fields=['mask_input'],allow=['mask'])
    if name=='InspecSafe-V1':
        a['trace']=json.load((E/'revision_20261011/runtime/repaired_original_task.trace.json').open())
        a['terminals']+=['scene','platform']
        add('repaired_context_trace','observed_inputs_trace',P,fields=['scene','platform'],allow=['scene','platform'])
        add('fixed_scene_lookup_test','scoring_protocol',P,mass='inverse',threshold=1,target='test')
    add('runtime_rgb','observed_inputs_trace',X if name=='InspecSafe-V1' else U,fields=['rgb'],allow=['rgb'])
    for target in ['all','train','test']:
        selected=[r for r in rr if target=='all' or r['split']==target]
        add(target+'_binary','target_class_support',P if len({r['y'] for r in selected})==2 else U,target=target)
    for key in ('mask_count','sensor'):
        vals=[r.get(key) for r in rr]
        add(key+'_exact','exact_join_fact',P if all(x is not None for x in vals) else U,role=key)
        add(key+'_paired','named_associations',X if 0 in vals else P if all(x is not None for x in vals) else U,role=key)
    add('sensor_decode_sync','paired_payload_validation',X if any(r.get('sensor')==0 for r in rr) else U,role='sensor')
    add('fixed_scorer','scoring_protocol',U,mass='inverse')
    return dict(audit=a,digest=digest(a),claims=qs),oracle

