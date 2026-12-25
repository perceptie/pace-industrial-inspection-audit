import collections
import time
from runtime import *
from fits import CANON,MODERN
def prepare(ds,panel,files,spec):
    u=spec['units']
    ref=dict(zip(u,spec['labels']))
    per={}
    digests={}
    for f in files:
        rr=read(f.with_suffix('').with_suffix('.receipt.json'))
        assert sha(f)==rr['evidence_sha256']
        m=rr['model']+' / '+rr['loss']; s=rr['seed']
        bins=collections.defaultdict(list)
        paths=set()
        with gzip.open(f,'rt') as fp:
            for v in map(json.loads,fp):
                assert ref[v['unit']]==v['label'] and v['path'] not in paths and 0<=v['prob']<=1
                paths.add(v['path'])
                bins[v['unit']].append((v['path'],v['prob']))
        assert sorted(bins)==u and len(paths)==rr['test_views']
        per[m,s]=[sum(v for _,v in sorted(bins[t]))/len(bins[t]) for t in u]
        digests[f.name]=rr['evidence_sha256']
    ms=sorted(set(m for m,s in per))
    p=np.array([[per[m,s] for s in SEEDS] for m in ms])
    d=OUT/'panels'/panel
    d.mkdir(parents=True,exist_ok=True)
    path=d/(ds+'.npz')
    tmp=path.with_suffix('.tmp.npz')
    masks={k:np.isin(u,r['test_near']) for k,r in spec['regimes'].items()}
    np.savez_compressed(tmp,units=u,y=spec['labels'],models=ms,p=p,**masks,all=np.ones(len(u),bool))
    tmp.replace(path)
    dump(path.with_suffix('.ready.json'),dict(dataset=ds,panel=panel,protocol='official' if ds=='inspec' else 'split_original',
         seeds=SEEDS,models=ms,n_units=len(u),n_view_predictions=sum(spec['test_view_counts'])*len(files),n_fit_cells=len(files),
         source_view_sha256=digests,sha256=sha(path)))
    print(ds,panel,p.shape,flush=True)

def main():
    remaining={(d,p) for d in ('inspec','MPDD','AeBAD') for p in ('canonical','expanded')}
    while remaining:
        for ds,panel in sorted(remaining):
            proto='official' if ds=='inspec' else 'split_original'
            methods=(CANON+[('Leaked-Meta+R18','frame')] if ds=='inspec' else
             [('ResNet-50-kNN','normal-only'),('ResNet-50-Mahalanobis','normal-only'),('Origin-Shortcut','metadata'),('ResNet-18-FT','frame'),('ResNet-50-FT','frame')])
            if panel=='expanded': methods=methods+MODERN
            files=[OUT/'predictions'/ds/proto/f'{m}_{l}_{s}.jsonl.gz' for m,l in methods for s in SEEDS]
            if not all(f.exists() for f in files): continue
            prepare(ds,panel,files,read(OUT/'forensics'/f'{ds}_suspects.json.gz'))
            remaining.remove((ds,panel))
        if remaining: time.sleep(20)
if __name__=='__main__': main()
