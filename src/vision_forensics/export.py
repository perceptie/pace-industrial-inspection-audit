from runtime import *
import collections
import shutil
def export():
    fs=sorted((OUT/'predictions').glob('*/*/*.jsonl.gz'))
    groups=collections.defaultdict(list)
    ledgers={ds:{r['path']:r for r in ledger(ds)} for ds in ('inspec','MPDD','AeBAD')}
    for f in fs:
        rec=f.with_suffix('').with_suffix('.receipt.json')
        if not rec.exists():
            continue
        r=read(rec)
        assert sha(f)==r['evidence_sha256']
        key=(r['dataset'],r['protocol'],r['model']+' / '+r['loss'],r['seed'])
        is_new=r['model'].startswith(('ConvNeXt','ViT','Swin'))
        units=collections.defaultdict(list)
        paths=set()
        with gzip.open(f,'rt') as fp:
            for v in map(json.loads,fp):
                assert (v['dataset'],v['protocol'],v['model']+' / '+v['loss'],v['seed'])==key
                ref=ledgers[key[0]][v['path']]
                assert ref['unit']==v['unit'] and ref['label']==v['label'] and v['path'] not in paths and 0<=v['prob']<=1
                paths.add(v['path'])
                units[v['unit']].append((v['path'],v['prob'],v['label']))
        assert (len(paths),len(units))==(r['test_views'],r['test_units'])
        ud=OUT/'unit_predictions'/key[0]/key[1]/f.name
        ud.parent.mkdir(exist_ok=True,parents=True)
        tmp=ud.with_suffix('.pending')
        with gzip.open(tmp,'wt') as fp:
            for u,rr in sorted(units.items()):
                assert len({q[2] for q in rr})==1
                obj=dict(dataset=key[0],protocol=key[1],model=r['model'],loss=r['loss'],seed=key[3],unit=u,label=rr[0][2],
                         n_views=len(rr),prob=sum(q[1] for q in sorted(rr))/len(rr))
                fp.write(json.dumps(obj)+'\n')
        tmp.replace(ud)
        for panel in (['expanded'] if is_new else ['canonical','expanded']):
            groups[panel,'exp2a_per_view_predictions.jsonl.gz' if key[0]=='inspec' else 'exp2b_per_image_predictions.jsonl.gz'].append(f)
    for (panel,name),files in groups.items():
        expected={('canonical','exp2a'):300,('expanded','exp2a'):330,('canonical','exp2b'):100,('expanded','exp2b'):160}[panel,name[:5]]
        if len(files)!=expected:
            continue
        path=OUT/'panels'/panel/name
        path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_suffix('.pending')
        with temp.open('wb') as out:
            for f in files:
                with f.open('rb') as inp: shutil.copyfileobj(inp,out)
        temp.replace(path)
    print('export validated',len(fs),'prediction files',flush=True)
if __name__=='__main__':export()
