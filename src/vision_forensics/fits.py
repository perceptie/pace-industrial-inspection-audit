import collections
import datetime
import fcntl
import re
import time
from torch import nn
from torch.nn import functional as F
from torchvision import models as tv
from runtime import *

WEIGHTS = {'ConvNeXt-Tiny': (tv.convnext_tiny,'convnext_tiny-983f1562.pth'),
           'Swin-Tiny': (tv.swin_t,'swin_t-704ceda3.pth'),
           'ViT-B16': (tv.vit_b_16,'vit_b_16-c867db91.pth')}
CANON = [(m,loss) for m in v1.FAMILIES for loss in (['frame','unit-balanced'] if m=='ResNet-18-FT' else ['frame'])]
CANON += [('ResNet-18-Frozen-LP','frame'),('ResNet-18-Frozen-LP','unit-balanced'),('MV-AttnMIL-R50','bag'),('Unsup-Mahalanobis-R50','normal-only')]
MODERN = [(arch+'-'+mode,'frame') for mode in ('LP','FT') for arch in WEIGHTS]
BATCH = 16
def modern_model(arch, frozen):
    ctor, fname = WEIGHTS[arch]
    net = ctor(weights=None)
    net.load_state_dict(torch.load(ROOT/'weights'/fname,weights_only=True,map_location='cpu'),strict=True)
    if arch=='ConvNeXt-Tiny':
        parent, attr = net.classifier, '2'
    elif arch=='Swin-Tiny':
        parent, attr = net, 'head'
    else:
        parent, attr = net.heads, 'head'
    old=getattr(parent,attr)
    setattr(parent,attr,nn.Identity() if frozen else nn.Linear(old.in_features,1))
    return net.cuda()

def modern_ft(x,y,tr,te,arch,s):
    v1.seed(s)
    net=modern_model(arch,False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    for epoch in range(2):
        net.train()
        for ids in torch.randperm(len(tr)).split(BATCH):
            batch=tr[ids]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=F.binary_cross_entropy_with_logits(net(v1.norm(x[batch])).flatten(),y[batch])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(v1.norm(x[b])).flatten() for b in te.split(BATCH)])

class Data:
    def __init__(self,ds):
        self.ds=ds
        self.rows=ledger(ds)
        self.ledger_hash=sha(DATA/(ds+'_ledger.jsonl'))
        self.y=torch.tensor([r['label'] for r in self.rows],dtype=torch.float32,device='cuda')
        self.sizes=collections.Counter(r['unit'] for r in self.rows)
        self.pixels={}
        self.emb={}
    def pix(self,size):
        if size not in self.pixels:
            self.pixels[size]=v1.load_pixels(self.rows,size)
        return self.pixels[size]
    def embedding(self,arch):
        if arch not in self.emb:
            path=OUT/'cache'/f'{self.ds}_{self.ledger_hash[:16]}_{arch}_224.pt'
            if arch in WEIGHTS and not path.exists():
                with open(str(path)+'.lock','w') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if not path.exists():
                        v1.seed(42)
                        net=modern_model(arch,True).eval()
                        with torch.inference_mode():
                            parts=[net(v1.norm(b)).cpu() for b in self.pix(224).split(BATCH)]
                        tmp=path.with_suffix('.part')
                        torch.save(torch.cat(parts),tmp)
                        tmp.replace(path)
                        del net
                        torch.cuda.empty_cache()
            self.emb[arch]=torch.load(path,weights_only=True,map_location='cpu').cuda()
        return self.emb[arch]

def canonical_prob(data,model,loss,s,tr,te,w):
    if model in v1.FAMILIES:
        return v1.ft(data.pix(96),data.y,tr,te,w,v1.FAMILIES[model],s)
    if model=='Unsup-Mahalanobis-R50':
        return v1.distance(data.embedding('r50'),data.y,tr,te,'mah',s)
    if 'MIL' in model:
        return v1.mil(data.embedding('r50')[:,-2048:],data.y,data.rows,tr,te,s)[0]
    return v1.probe(data.embedding('r18'),data.y,tr,te,w,s)

def fit(data, arm, drop, model, loss, s):
    ds=data.ds
    causal=arm!='Full'
    proto='official' if ds=='inspec' else 'split_original'
    dirname=OUT/'causal'/'views'/arm if causal else OUT/'predictions'/ds/proto
    dirname.mkdir(exist_ok=True,parents=True)
    predfile=dirname/f'{model}_{loss}_{s}.jsonl.gz'
    receipt=predfile.with_suffix('').with_suffix('.receipt.json')
    unitfile=OUT/'causal'/'runs'/f'{arm}__{model}__{loss}__{s}.json.gz'
    if predfile.exists() and receipt.exists() and (not causal or unitfile.exists()):
        return
    lockdir=OUT/'locks'
    lockdir.mkdir(exist_ok=True)
    lockname=lockdir/f'{ds}_{arm}_{model}_{loss}_{s}.lock'
    with lockname.open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return
        if predfile.exists() and receipt.exists() and (not causal or unitfile.exists()):
            return
        rows=data.rows
        tr=torch.tensor([i for i,r in enumerate(rows) if (r['fit_eligible'] if ds=='inspec' else r[proto]=='train') and r['unit'] not in drop])
        te=torch.tensor([i for i,r in enumerate(rows) if r.get('split',r.get(proto))=='test'])
        tr_units={rows[i]['unit'] for i in tr.tolist()}
        te_units={rows[i]['unit'] for i in te.tolist()}
        assert tr_units.isdisjoint(te_units)
        w=torch.tensor([1/data.sizes[rows[i]['unit']] if loss=='unit-balanced' else 1. for i in tr.tolist()],device='cuda')
        w/=w.mean()
        start=time.time()
        torch.cuda.reset_peak_memory_stats()
        arch=model.rsplit('-',1)[0]
        if arch in WEIGHTS:
            pred=(modern_ft(data.pix(224),data.y,tr,te,arch,s) if model.endswith('-FT')
                  else v1.probe(data.embedding(arch),data.y,tr,te,w,s))
        else:
            pred=canonical_prob(data,model,loss,s,tr,te,w)
        assert pred.is_cuda and torch.isfinite(pred).all() and len(pred)==len(te)
        logit=pred.double().cpu().tolist()
        prob=pred.double().sigmoid().cpu().tolist()
        vals=[]
        for i,z,p in zip(te.tolist(),logit,prob):
            r=rows[i]
            vals.append(dict(dataset=ds,protocol=proto,model=model,loss=loss,seed=s,path=r['path'],unit=r['unit'],
                             scene=r.get('scene'),label=r['label'],logit=z,prob=p))
        tmp=predfile.with_suffix('.pending')
        with gzip.open(tmp,'wt') as fp:
            for v in vals:
                fp.write(json.dumps(v,allow_nan=False)+'\n')
        rec=dict(dataset=ds,protocol=proto,arm=arm,model=model,loss=loss,seed=s,ledger_sha256=data.ledger_hash,
                 seconds=time.time()-start,start_utc=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),
                 gpu=torch.cuda.get_device_name(),device=os.environ['CUDA_VISIBLE_DEVICES'],
                 peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                 eligible_train_views=len(tr),eligible_train_units=len(tr_units),eligible_train_anomalies=int(data.y[tr].sum()),
                 fit_views=int((data.y[tr]==0).sum()) if loss=='normal-only' else len(tr),
                 test_views=len(te),test_units=len(te_units),evidence_sha256=sha(tmp))
        dump(receipt,rec)
        tmp.replace(predfile)
        if causal:
            by=collections.defaultdict(list)
            for v in sorted(vals,key=lambda r:r['path']):
                by[v['unit']].append(v['prob'])
            p=[sum(by[u])/len(by[u]) for u in sorted(by)]
            assert len(p)==810
            dump(unitfile,dict(arm=arm,model=model+' / '+loss,seed=s,p=p,elapsed_seconds=rec['seconds'],
                   train_views=len(tr),train_units=len(tr_units),fit_views=rec['fit_views'],start_utc=rec['start_utc'],
                   peak_allocated=rec['peak_cuda_allocated_bytes'],peak_reserved=rec['peak_cuda_reserved_bytes']))
        print(datetime.datetime.now().isoformat(),ds,arm,model,s,round(rec['seconds'],2),flush=True)
        del pred
        torch.cuda.empty_cache()

def run(mode):
    setup()
    if mode in ('modern','modern_full'):
        # LP cells are prioritized for downstream scoring while FT cells are running.
        for phase in ('LP','FT'):
            for ds in ('inspec','MPDD','AeBAD'):
                d=Data(ds)
                for arch in WEIGHTS:
                    for s in SEEDS:
                        fit(d,'Full',set(),arch+'-'+phase,'frame',s)
                del d
                torch.cuda.empty_cache()
        if mode=='modern_full':
            return
    spec=read(OUT/'causal'/'design.json.gz')
    d=Data('inspec')
    if mode=='canonical_causal':
        for m,l in CANON:
            fit(d,'Parity-Full',set(),m,l,42)
    for k,regime in spec['regimes'].items():
        for s in SEEDS:
            for arm,drop in [('Purge',regime['train_near']),('RandMatch',regime['random_drop'][str(s)])]:
                for m,l in CANON if mode=='canonical_causal' else MODERN:
                    fit(d,arm+'-'+k,set(drop),m,l,s)
if __name__=='__main__':
    run(sys.argv[1])
