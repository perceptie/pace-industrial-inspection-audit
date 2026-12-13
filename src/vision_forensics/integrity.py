import collections
import datetime
import platform
import shutil
import PIL
from PIL import Image
import re
import scipy
import torchvision
from runtime import *
from fits import CANON,MODERN,WEIGHTS

def system(cmd):
    return subprocess.check_output(cmd,text=True).strip()
def manifests():
    validation=read(OUT/'validation.json')
    if 'verified_scenario_partitions' not in validation:
        from verify import check_partitions
        validation['verified_scenario_partitions']=check_partitions()
        dump(OUT/'validation.json',validation)
    paths=sorted((OUT/'predictions').glob('*/*/*.jsonl.gz'))
    assert len(paths)==490
    causalpaths=sorted((OUT/'causal'/'views').glob('*/*.jsonl.gz'))
    assert len(causalpaths)==459
    counts=collections.Counter()
    recs=[]
    for f in paths+causalpaths:
        r=read(f.with_suffix('').with_suffix('.receipt.json'))
        assert r['ledger_sha256']==sha(DATA/(r['dataset']+'_ledger.jsonl'))
        assert sha(f)==r['evidence_sha256']
        phase=('canonical' if not r['model'].startswith(tuple(WEIGHTS)) else 'modern')+('_causal' if f in causalpaths else '_base')
        counts[phase]+=1
        recs.append((phase,r))
    assert counts==dict(canonical_base=400,canonical_causal=279,modern_base=90,modern_causal=180),counts
    assert len(list((OUT/'unit_predictions').rglob('*.jsonl.gz')))==490
    assert len(list((OUT/'causal'/'runs').glob('*.json.gz')))==459
    feature_audit=read(OUT/'forensics'/'embedding_seed_verification.json')
    assert len(feature_audit['rows'])==30 and all(r['all_elements_bit_equal'] for r in feature_audit['rows'])
    for exp in ['canonical','expanded']:
        for ds in ['inspec','MPDD','AeBAD']:
            path=OUT/'panels'/exp/(ds+'.npz')
            assert sha(path)==read(path.with_suffix('.ready.json'))['sha256']
    def clock(r):
        t=datetime.datetime.fromisoformat(r['start_utc']).timestamp()
        return (t,t+r['seconds'])
    def iso(t):
        return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
    phases={}
    for k in counts:
        rr=[r for phase,r in recs if phase==k]
        starts,ends=zip(*(clock(r) for r in rr))
        phases[k]=dict(runs=len(rr),start_utc=iso(min(starts)),end_utc=iso(max(ends)),fit_elapsed_sum_seconds=sum(r['seconds'] for r in rr),
                       span_seconds=max(ends)-min(starts),peak_reserved_bytes=max(r['peak_cuda_reserved_bytes'] for r in rr))
    weights={p.name:sha(p) for p in (ROOT/'weights').glob('*.pth')}
    assert len(weights)==7 and all(h.startswith(p.rsplit('-',1)[1].split('.')[0]) for p,h in weights.items())
    inventory={}
    for ds in ('inspec','MPDD','AeBAD'):
        data=ledger(ds)
        sizes=collections.Counter()
        for row in data:
            with Image.open(DATA/row['path']) as im:
                sizes[f'{im.format} {im.width}x{im.height}']+=1
        revisions={match.group(1) for row in data if (match:=re.search(r'/resolve/([0-9a-f]{40})/',row['source']))}
        inventory[ds]=dict(images=len(data),staged_image_headers=dict(sizes),source_revisions=sorted(revisions),
                           units=len({r['unit'] for r in data}),source_rgb_sha_count=len({r['raw_sha256'] for r in data}),
                           ledger_sha256=sha(DATA/(ds+'_ledger.jsonl')))
        assert sizes=={f'JPEG 256x256':len(data)},(ds,sizes)
    manifest=dict(created_utc=iso(time.time()),host=platform.node(),platform=platform.platform(),python=sys.version,executable=sys.executable,
       torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
       numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__,pythonpath=os.environ['PYTHONPATH'],
       device_inventory_at_close=system(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total','--format=csv,noheader']),
       cpu=system(['lscpu']).splitlines(),code_sha256={p.name:sha(p) for p in sorted((OUT/'code').iterdir()) if p.is_file() and p.suffix in ('.py','.cpp','.sh')},
       official_weight_sha256=weights,seeds=SEEDS,dataset_inventory=inventory,ledger_sha256={p.name:sha(p) for p in sorted(DATA.glob('*_ledger.jsonl'))},
       source_archive_sha256={p.name:sha(p) for p in sorted((ROOT/'src_archive').glob('*.tar.gz'))},
       modality_input_sha256={p.name:sha(p) for p in (OUT/'inputs').glob('*.jsonl')},
       stage_input='All 8348 staged RGB files verified against clean_sha256 before analysis. Inputs are the staged 256-square derivatives supplied with original raw-source SHA metadata. No historical feature or prediction files loaded.',
       deterministic=dict(cudnn_benchmark=False,cudnn_deterministic=True,torch_use_deterministic_algorithms=True,
                          CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS=4),
       protocol=dict(embeddings=dict(size=224,resize='Pillow bilinear to square',norm='ImageNet mean/std',dtype='float32',seed=42,stochastic_layers='eval; weights fixed so embeddings reused across seeds and arms within this run only'),
         canonical_ft=dict(size=96,batch=48,epochs=2,lr=.0002,weight_decay=.01,optimizer='fused AdamW',training='FP16 autocast + GradScaler init_scale 1024',eval='float32',device='logical CUDA device 0 (one visible GPU)'),
         modern_ft=dict(size=224,batch=16,epochs=2,lr=.0002,weight_decay=.01,optimizer='fused AdamW',training='FP16 autocast + GradScaler init_scale 1024',eval='float32',device='see per-fit receipts',augmentation='none',samples='shuffled train views; no test views'),
         modern_features='ConvNeXt classifier final Linear, Swin head or ViT heads.head replaced by Identity after strict torchvision ImageNet state load; pooled/normalized penultimate representation',
         linear_probes=dict(input_size=224,training='full-batch standardized on training rows, AdamW lr .003, wd 0, explicit L2 sum .005, 80 steps'),
         MIL=dict(epochs=5,bag_batch=128,lr=.0005,weight_decay=.01),anomaly=dict(random_dimensions=128,normal_calibration='q95 centered, normal IQR scaled',mahalanobis_reg=.1),
         MPDD_AeBAD=dict(canonical_models_per_split=5,modern_models_split_original=6,external_training='original normal-only; report discrimination as measured',canonical_protocols=['split_original','split_final']),
         InspecSafe=dict(canonical_configs=10,official_expanded_configs=16,canonical_loso_folds=5,fit_train_views=3585,fit_train_units=2334,test_views=1250,test_units=810),
         groups=dict(FT5=[m+' / '+l for m,l in CANON[:5]],LP2=[m+' / '+l for m,l in CANON[5:7]],modern=[m+' / '+l for m,l in MODERN])),
       counts=dict(counts),phases=phases,embedding_seed_audit='forensics/embedding_seed_verification.json; full re-extractions at each of seeds 42..46 matched bit for bit in all 30 dataset/backbone/seed combinations',original_code_note='Canonical fitting functions executed from the staged v1 code archive. New runtime selects the live GPU by PCI order/UUID, uses four host torch threads and removes unused historical host-specific resource settings.',
       analysis_checks=['fresh per-view SHA per cell','complete disjoint train/test support at fit time','exact fixed-ID full-data seed-42 parity','independent direct-pair AUROC checks on point and two bootstrap replicates','C++ v1 bootstrap checked against Python source on tied example','unit/frame distribution identity across eight metrics'],
       output_paths=dict(view_cells='predictions/<dataset>/<protocol>/',unit_cells='unit_predictions/<dataset>/<protocol>/',causal_views='causal/views/<arm>/',causal_units='causal/runs/',suite_c='panels/{canonical,expanded}/{inspec,MPDD,AeBAD}.npz'))
    dump(OUT/'env_manifest.json',manifest)
def checksums():
    omit={'SHA256SUMS.txt'}
    files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and not p.is_symlink() and p.name not in omit and not any(k in p.parts for k in ('.runtime','__pycache__','locks')) and p.suffix not in ('.so','.lock','.pid','.part','.pending','.tmp')]
    pending=OUT/'SHA256SUMS.tmp'
    pending.write_text(''.join(sha(p)+'  '+str(p.relative_to(OUT))+'\n' for p in files))
    pending.replace(OUT/'SHA256SUMS.txt')
if __name__=='__main__':
    import time
    manifests()
    subprocess.run([sys.executable,str(OUT/'code'/'report.py')],check=True)
    checksums()
