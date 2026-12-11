import collections
from PIL import Image
from runtime import *

def compile_sets(ds):
    rows=ledger(ds)
    stamp=sha(DATA/(ds+'_ledger.jsonl'))
    fp=OUT/'cache'/f'{ds}_{stamp[:16]}_r50_224.pt'
    x=torch.load(fp,map_location='cpu',weights_only=True).numpy().astype('float64')
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(x).all()
    h=[]
    for r in rows:
        p=DATA/r['path']
        assert sha(p)==r['clean_sha256'],r['path']
        with Image.open(p) as im:
            gray=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
        h.append(np.packbits(gray[:,1:]>gray[:,:-1]))
    h=np.stack(h)
    _,raw=np.unique([r['raw_sha256'] for r in rows],return_inverse=True)
    lut=np.asarray([i.bit_count() for i in range(256)],dtype='uint8')
    unit=np.asarray([r['unit'] for r in rows])
    pr='split' if ds=='inspec' else 'split_original'
    tr=np.array([i for i,r in enumerate(rows) if (r['fit_eligible'] if ds=='inspec' else r[pr]=='train')])
    te=np.array([i for i,r in enumerate(rows) if r[pr]=='test'])
    cos=x[tr]@x[te].T
    valid=raw[tr,None]!=raw[te][None,:]
    ham=np.zeros(cos.shape,'uint8')
    for j in range(8):
        ham+=lut[h[tr,j,None]^h[te,j][None,:]]
    train=sorted(set(unit[tr]))
    test=sorted(set(unit[te]))
    groups={r['unit']:(r.get('scene',r.get('category_original')),r['label']) for r in rows}
    m=collections.Counter(unit[tr])
    def counts(us):
        return dict(units=len(us),views=sum(m[u] for u in us),anomaly_units=sum(groups[u][1] for u in us),
                    anomaly_views=sum(m[u]*groups[u][1] for u in us))
    regimes={}
    for j,(k,mask) in enumerate(zip(('S1','S2','S3'),[(cos>=.99)&(ham<=6),(cos>=.97)&(ham<=6),cos>=.97])):
        mask &= valid
        near=set(unit[te[mask.any(0)]])
        purge=set(unit[tr[mask.any(1)]])
        block=dict(test_near=sorted(near),test_far=sorted(set(test)-near),train_near=sorted(purge),
                   test_near_views=[rows[i]['path'] for i in te[mask.any(0)]],pairs=int(mask.sum()),
                   train_near_counts=counts(purge),purge_remaining=counts(set(train)-purge))
        if ds=='inspec':
            strata={g:[u for u in train if groups[u]==g] for g in sorted({groups[u] for u in train})}
            block['strata']=[dict(scene=g[0],label=g[1],full=counts(us),purged=counts(set(us)&purge),remaining=counts(set(us)-purge)) for g,us in strata.items()]
            block['random_drop']={}
            block['random_summary']={}
            for s in SEEDS:
                rng=np.random.default_rng(np.random.SeedSequence([20261201,j+1,s]))
                sel=set()
                for g,us in strata.items():
                    sel.update(rng.choice(us,size=len(set(us)&purge),replace=False).tolist())
                assert collections.Counter(groups[u] for u in sel)==collections.Counter(groups[u] for u in purge)
                block['random_drop'][str(s)]=sorted(sel)
                block['random_summary'][str(s)]=dict(remaining=counts(set(train)-sel),removed=counts(sel),overlap_with_purge=counts(sel&purge))
        regimes[k]=block
    assert set(regimes['S1']['test_near'])<=set(regimes['S2']['test_near'])<=set(regimes['S3']['test_near'])
    spec=dict(dataset=ds,units=test,labels=[groups[u][1] for u in test],scenes=[groups[u][0] for u in test],
              test_view_counts=[collections.Counter(unit[te])[u] for u in test],fit_units=train,
              full_counts=counts(train),regimes=regimes,
              inputs={'ledger_sha256':stamp,'fresh_R50_embedding_sha256':sha(fp)},
              random_generator='PCG64 SeedSequence([20261201,threshold_index_1_to_3,fit_seed]); sorted train units, sorted scene x class strata')
    if ds=='inspec':
        assert (len(te),len(test),len(tr),len(train))==(1250,810,3585,2334)
        dump(OUT/'causal'/'design.json.gz',spec)
    dump(OUT/'forensics'/f'{ds}_suspects.json.gz',spec)
    print(ds,[(k,len(v['test_near']),v['pairs']) for k,v in regimes.items()],flush=True)
if __name__=='__main__':
    import time
    for ds in ('inspec','MPDD','AeBAD'):
        target=OUT/'cache'/f"{ds}_{sha(DATA/(ds+'_ledger.jsonl'))[:16]}_r50_224.pt"
        while not target.exists():
            time.sleep(15)
        compile_sets(ds)
