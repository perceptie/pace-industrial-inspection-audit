import os
import collections, gzip, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
V=Path(os.environ.get('PACE_V2_ROOT', Path(__file__).resolve().parents[3]))/'inputs/release/vision'
FINAL=V/'results/final'

def load_data(ds):
    path=FINAL/('exp2a_per_view_predictions.jsonl.gz' if ds=='inspec' else 'exp2b_per_image_predictions.jsonl.gz')
    g=collections.defaultdict(lambda:collections.defaultdict(list)); labels={}
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line)
            if r['protocol']!=('official' if ds=='inspec' else 'split_original') or r.get('dataset',ds)!=ds: continue
            u=r['unit']; assert labels.setdefault(u,r['label'])==r['label']
            g[r['model']+' / '+r['loss'],r['seed']][u].append((r['path'],r['prob']))
    units=sorted(labels); y=np.array([labels[u] for u in units]); scores={}
    for model in sorted(set(m for m,s in g)):
        vals=[]
        for seed in range(42,47):
            d=g[model,seed]; assert set(d)==set(units)
            vals.append([np.mean([p for _,p in sorted(d[u])]) for u in units])
        scores[model]=np.array(vals)
    return units,y,scores

def forensic(ds,units):
    import torch
    lp=V/'data'/f'{ds}_ledger.jsonl'
    rows=[json.loads(l) for l in lp.open()]
    digest=hashlib.sha256(lp.read_bytes()).hexdigest()
    cp=V/'cache'/f'{ds}_{digest[:16]}_r50_224.pt'
    x=torch.load(cp,map_location='cpu',weights_only=True).numpy().astype(float)
    x/=np.linalg.norm(x,axis=1)[:,None]
    tr,te=[np.array([i for i,r in enumerate(rows) if r.get('split',r.get('split_original'))==v]) for v in ('train','test')]
    raw=np.unique([r['raw_sha256'] for r in rows],return_inverse=True)[1]
    uidx={u:i for i,u in enumerate(units)}
    ids=np.array([uidx[rows[i]['unit']] for i in te])
    import tarfile,io
    by_path={r['path']:i for i,r in enumerate(rows)}
    h=[None]*len(rows)
    with tarfile.open(V/'data'/f'{ds}.tar','r|*') as archive:
        for member in archive:
            if member.name not in by_path:continue
            i=by_path[member.name];raw_image=archive.extractfile(member).read()
            assert hashlib.sha256(raw_image).hexdigest()==rows[i]['clean_sha256'] and h[i] is None
            with Image.open(io.BytesIO(raw_image)) as im:
                a=np.array(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
            h[i]=np.packbits(a[:,1:]>a[:,:-1])
    assert all(v is not None for v in h)
    h=np.stack(h); lut=np.array([i.bit_count() for i in range(256)],np.uint8)
    def pairs(i):
        c=x[i]@x[te].T
        d=sum(lut[h[i,j,None]^h[te,j][None,:]] for j in range(8))
        eq=raw[i,None]==raw[te][None,:]; c[eq]=-2;d[eq]=65
        return c,d
    c,d=pairs(tr)
    masks={k:np.isin(np.arange(len(units)),ids[tmp.any(0)]) for k,tmp in [('S1',(c>=.99)&(d<=6)),('S2',(c>=.97)&(d<=6)),('S3',c>=.97)]}
    masks['all']=np.ones(len(units),bool)
    assert [masks[k].sum() for k in ['S1','S2','S3']]=={'inspec':[84,149,383],'MPDD':[83,306,424],'AeBAD':[0,29,286]}[ds]
    graphs={}
    if ds=='inspec':
        c,d=pairs(te)
        for key,edges in [('cos99',c>=.99),('hash6',d<=6),('cos98',c>=.98),('cos97',c>=.97)]:
            parent=list(range(len(units)))
            def root(i):
                while i!=parent[i]:
                    parent[i]=parent[parent[i]]; i=parent[i]
                return i
            for i,j in zip(*np.where(np.triu(edges,1))):
                a,b=root(ids[i]),root(ids[j]);parent[a]=b
            groups=collections.defaultdict(list)
            for j in range(len(units)): groups[root(j)].append(j)
            graphs[key]=list(groups.values())
            assert len(groups)=={'cos99':744,'hash6':711,'cos98':644,'cos97':486}[key]
    return masks,graphs

def prepared(ds):
    u,y,p=load_data(ds); masks,graphs=forensic(ds,u)
    np.savez_compressed(f'{ds}.npz',units=u,y=y,models=list(p),p=np.stack(list(p.values())),**masks)
    if graphs:Path('graphs.json').write_text(json.dumps(graphs))
def read(ds):
    d=np.load(ds+'.npz')
    return d['units'].tolist(),d['y'],dict(zip(d['models'].tolist(),d['p'])),{k:d[k] for k in ('S1','S2','S3','all') if ds=='inspec' or k!='S3'}
if __name__=='__main__':
    for ds in ('inspec','MPDD','AeBAD'):prepared(ds)

