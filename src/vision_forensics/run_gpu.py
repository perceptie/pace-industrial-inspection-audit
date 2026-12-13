"""GPU-only benchmark runner. The ledger and JSONL outputs are addressed by image path."""
import argparse, collections, datetime, gzip, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from models import backbone,binary_model,FILES
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; OUT=ROOT/'results'; CACHE=ROOT/'cache'
SEEDS=range(42,47); BATCH=48; EPOCHS=2; TRAIN_SIZE=96; EMBED_SIZE=224
FAMILIES={'ResNet-18-FT':'r18','ResNet-34-FT':'r34','ResNet-50-FT':'r50','MobileNetV3-Large-FT':'mobile'}
def atomic_json(p,x):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    tmp.replace(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def check_device():
    """Require an explicit single-device allocation before fitting."""
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Set CUDA_DEVICE_ORDER=PCI_BUS_ID before starting Python")
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected or "," in selected or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one visible CUDA device")
    expected = os.environ.get("PACE_GPU_MODEL")
    if expected is not None and torch.cuda.get_device_name() != expected:
        raise RuntimeError("Visible device differs from PACE_GPU_MODEL")
    return selected


def setup():
    selected = check_device()
    # The standalone benchmark used an RTX 2080 Ti. Other models require explicit selection.
    if "PACE_GPU_MODEL" not in os.environ and "2080 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected an RTX 2080 Ti or an explicit PACE_GPU_MODEL")
    if not selected.startswith("GPU-"):
        raise RuntimeError("Use launch.sh or select a full NVIDIA device UUID for this benchmark")
    row = subprocess.check_output(
        ["nvidia-smi", "-i", selected, "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
        text=True,
    ).strip()
    uuid, pci = (field.strip() for field in row.split(","))
    if uuid != selected or not pci:
        raise RuntimeError("Could not verify the selected GPU and PCI address")
    torch.cuda.set_per_process_memory_fraction(.62)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    env=dict(hostname=platform.node(),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),numpy=np.__version__,pillow=Image.__version__,gpu=torch.cuda.get_device_name(),device=os.environ['CUDA_VISIBLE_DEVICES'],pci=pci,gpu_order=os.environ['CUDA_DEVICE_ORDER'],memory_fraction=.62,seeds=list(SEEDS),torch_deterministic_algorithms=True,torch_threads=2,ft=dict(size=TRAIN_SIZE,epochs=EPOCHS,batch=BATCH,optimizer='AdamW',learning_rate=.0002,weight_decay=.01,mixed_precision='FP16 with GradScaler',augmentation='none',normalization='ImageNet'),embeddings=dict(size=EMBED_SIZE,mixed_precision=False,source='strict official weights; layer4 global average for probes, concatenated pooled layer2,3,4 for AD'),threshold='logit >= 0; train-normal 95th percentile for anomaly distances; majority ties normal',weight_sha256={k:digest(ROOT/'weights'/(f+'.pth')) for k,f in FILES.items()},code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    atomic_json(OUT/'env_manifest.json',env)
def seed(n):
    np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def load_pixels(rows,size):
    imgs=np.empty((len(rows),size,size,3),np.uint8)
    for i,r in enumerate(rows):
        with Image.open(DATA/r['path']) as im:
            imgs[i]=np.asarray(im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR))
    return torch.from_numpy(imgs)
MEAN=None; STD=None
def norm(x):
    global MEAN,STD
    if MEAN is None:
        MEAN=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
        STD=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    return (x.cuda().permute(0,3,1,2).float()/255-MEAN)/STD
def features(rows,ds,source_hash):
    ans={}; imgs=None
    for arch in ('r18','r50'):
        p=CACHE/f'{ds}_{source_hash[:16]}_{arch}_{EMBED_SIZE}.pt'
        if not p.exists():
            if imgs is None:imgs=load_pixels(rows,EMBED_SIZE)
            model=backbone(arch).cuda().eval().to(memory_format=torch.channels_last); batches=[]
            with torch.inference_mode():
                for x in imgs.split(24):
                    batches.append(model.embed(norm(x),multi=arch=='r50').cpu())
            tmp=p.with_suffix('.part')
            torch.save(torch.cat(batches),tmp);tmp.replace(p)
            del model,batches;torch.cuda.empty_cache()
        ans[arch]=torch.load(p,weights_only=True).cuda()
    return ans
def ft(pixels,y,train,test,weights,arch,s):
    seed(s);model=binary_model(arch).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    for epoch in range(EPOCHS):
        model.train()
        order=torch.randperm(len(train))
        for ids in order.split(BATCH):
            batch=train[ids]
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(norm(pixels[batch])).flatten()
                loss=(F.binary_cross_entropy_with_logits(logits,y[batch],reduction='none')*weights[ids]).mean()
            opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.step(opt);scaler.update()
    model.eval()
    with torch.inference_mode():
        # Compute final logits using float32 inference independently of AMP training.
        pred=torch.cat([model(norm(pixels[ids])).flatten() for ids in test.split(BATCH)])
    return pred.detach()
def standardize(x,train):
    return (x-x[train].mean(0))/x[train].std(0,unbiased=False).clamp_min(1e-4)
def probe(x,y,train,test,w,s):
    seed(s);x=standardize(x,train)
    model=nn.Linear(x.shape[1],1).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0)
    # Explicit L2 penalty on weights, not on the intercept.
    for step in range(80):
        z=model(x[train]).flatten()
        loss=(F.binary_cross_entropy_with_logits(z,y[train],reduction='none')*w).mean()+.005*model.weight.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():return model(x[test]).flatten()
def meta(rows,train):
    fields=['scene','platform']
    cats={k:sorted({rows[i][k] for i in train.tolist()}) for k in fields}
    m=collections.Counter(r['unit'] for r in rows)
    arr=[[float(m[r['unit']])]+[float(r[k]==v) for k in fields for v in cats[k]] for r in rows]
    return torch.tensor(arr,device='cuda')
class Gated(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.h=nn.Linear(d,64);self.v=nn.Linear(64,32);self.u=nn.Linear(64,32)
        self.att=nn.Linear(32,1);self.out=nn.Linear(64,1)
    def forward(self,x,mask):
        h=F.relu(self.h(x))
        a=self.att(torch.tanh(self.v(h))*torch.sigmoid(self.u(h))).squeeze(-1).masked_fill(~mask,float('-inf')).softmax(1)
        return self.out((h*a.unsqueeze(-1)).sum(1)).flatten(),a
def bags(rows,ids):
    groups=collections.defaultdict(list)
    for i in ids.tolist():groups[rows[i]['unit']].append(i)
    idx=torch.full((len(groups),max(map(len,groups.values()))),-1,dtype=torch.long,device='cuda')
    for j,v in enumerate(groups.values()):idx[j,:len(v)]=torch.tensor(v,device='cuda')
    return idx,idx>=0
def mil(x,y,rows,train,test,s):
    seed(s);x=standardize(x,train)
    tr,tm=bags(rows,train);te,em=bags(rows,test)
    net=Gated(x.shape[1]).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)
    for epoch in range(5):
        for idx in torch.randperm(len(tr)).split(128):
            pred,_=net(x[tr[idx].clamp_min(0)],tm[idx])
            loss=F.binary_cross_entropy_with_logits(pred,y[tr[idx,0]])
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        p,a=net(x[te.clamp_min(0)],em)
        pred=y.new_empty(len(rows));weights=y.new_empty(len(rows))
        pred[te[em]]=p[:,None].expand_as(a)[em];weights[te[em]]=a[em]
        return pred[test],weights[test]
def distance(x,y,train,test,method,s):
    seed(s);normals=train[y[train].cpu()==0];dims=torch.randperm(x.shape[1])[:128]
    z=standardize(x[:,dims],normals);bank=z[normals];query=z[test]
    with torch.no_grad():
        if method=='knn':
            # Exact mean distance to five normal training neighbors; self excluded when calibrating.
            train_d=torch.cdist(bank,bank);train_d.fill_diagonal_(float('inf'))
            cal=train_d.topk(5,largest=False).values.mean(1)
            score=torch.cdist(query,bank).topk(5,largest=False).values.mean(1)
        else:
            mu=bank.mean(0);v=bank-mu
            cov=v.T@v/(len(v)-1)+.1*torch.eye(v.shape[1],device='cuda')
            ch=torch.linalg.cholesky(cov)
            def d(q):
                return torch.linalg.solve_triangular(ch,(q-mu).T,upper=False).square().sum(0).sqrt()
            cal=d(bank);score=d(query)
        center=cal.quantile(.95)
        scale=(cal.quantile(.75)-cal.quantile(.25)).clamp_min(1e-5)
        return (score-center)/scale
def origin(rows,train,test):
    # Label-derived adapter field (empty normal masks vs source defect masks). The field semantics are fixed across splits.
    return torch.tensor([1.0 if rows[i]['annotation_origin']!='generated_empty_normal' else -1.0 for i in test.tolist()],device='cuda')
def run(ds,stage):
    led=DATA/(ds+'_ledger.jsonl');rows=[json.loads(s) for s in led.read_text().splitlines()];stamp=digest(led)
    y=torch.tensor([r['label'] for r in rows],dtype=torch.float32,device='cuda')
    embeddings=features(rows,ds,stamp) if stage=='frozen' else None
    pix=load_pixels(rows,TRAIN_SIZE) if stage=='ft' else None
    units=collections.Counter(r['unit'] for r in rows)
    if ds=='inspec':
        protocols=['official']+['loso_'+s for s in sorted({r['scene'] for r in rows})]
        methods=[('ResNet-18-Frozen-LP','frame'),('ResNet-18-Frozen-LP','unit-balanced'),('Unsup-Mahalanobis-R50','normal-only'),('MV-AttnMIL-R50','bag'),('Leaked-Meta+R18','frame')] if stage=='frozen' else [(m,w) for m in FAMILIES for w in (['frame','unit-balanced'] if m=='ResNet-18-FT' else ['frame'])]
    else:
        protocols=['split_original','split_final'];methods=[('ResNet-50-kNN','normal-only'),('ResNet-50-Mahalanobis','normal-only'),('Origin-Shortcut','metadata')] if stage=='frozen' else [('ResNet-18-FT','frame'),('ResNet-50-FT','frame')]
    for protocol in protocols:
        if ds=='inspec':
            scene=protocol.removeprefix('loso_') if protocol.startswith('loso_') else None
            tr=[i for i,r in enumerate(rows) if r['fit_eligible'] and r['scene']!=scene]
            te=[i for i,r in enumerate(rows) if r['split']=='test' and (scene is None or r['scene']==scene)]
        else:
            tr=[i for i,r in enumerate(rows) if r[protocol]=='train'];te=[i for i,r in enumerate(rows) if r[protocol]=='test']
        assert set(tr).isdisjoint(te) and set(rows[i]['unit'] for i in tr).isdisjoint(rows[i]['unit'] for i in te)
        train=torch.tensor(tr);test=torch.tensor(te)
        for s in SEEDS:
            for method,loss in methods:
                sub=OUT/'predictions'/ds/protocol;sub.mkdir(parents=True,exist_ok=True)
                p=sub/f'{method}_{loss}_{s}.jsonl.gz'
                if p.exists():continue
                start=time.time();torch.cuda.reset_peak_memory_stats()
                w=torch.tensor([1/units[rows[i]['unit']] if loss=='unit-balanced' else 1. for i in tr],device='cuda');w/=w.mean()
                extra=None
                if method in FAMILIES:
                    pred=ft(pix,y,train,test,w,FAMILIES[method],s)
                elif 'Mahalanobis' in method or method.endswith('kNN'):
                    pred=distance(embeddings['r50'],y,train,test,'knn' if method.endswith('kNN') else 'mah',s)
                elif 'MIL' in method:
                    pred,extra=mil(embeddings['r50'][:,-2048:],y,rows,train,test,s)
                elif method=='Origin-Shortcut':
                    pred=origin(rows,train,test)
                else:
                    x=embeddings['r18']
                    if method=='Leaked-Meta+R18':x=torch.cat([x,meta(rows,train)],1)
                    pred=probe(x,y,train,test,w,s)
                torch.cuda.synchronize()
                assert pred.is_cuda and torch.isfinite(pred).all() and len(pred)==len(te)
                logits=pred.double().cpu().tolist();probs=pred.double().sigmoid().cpu().tolist()
                attention=extra.cpu().tolist() if extra is not None else None
                tmp=p.with_suffix('.pending')
                with gzip.open(tmp,'wt') as f:
                    for j,(i,z,prob) in enumerate(zip(te,logits,probs)):
                        r=rows[i]; info=dict(dataset=ds,protocol=protocol,model=method,loss=loss,seed=s,path=r['path'],unit=r['unit'],scene=r.get('scene'),label=r['label'],logit=z,prob=prob)
                        if attention is not None:info['attention_weight']=attention[j];info['score_scope']='bag_logit_broadcast_to_member_views'
                        f.write(json.dumps(info,allow_nan=False)+'\n')
                elapsed=time.time()-start
                rec=dict(dataset=ds,protocol=protocol,model=method,loss=loss,seed=s,ledger_sha256=stamp,seconds=elapsed,start_utc=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),eligible_train_views=len(tr),eligible_train_units=len({rows[i]['unit'] for i in tr}),eligible_train_anomalies=sum(rows[i]['label'] for i in tr),fit_views=sum(rows[i]['label']==0 for i in tr) if loss=='normal-only' else (0 if loss=='metadata' else len(tr)),test_views=len(te),test_units=len({rows[i]['unit'] for i in te}),evidence_sha256=digest(tmp))
                atomic_json(p.with_suffix('').with_suffix('.receipt.json'),rec);tmp.replace(p)
                print(ds,protocol,s,method,loss,round(elapsed,2),'s',flush=True)
                del pred;torch.cuda.empty_cache()
if __name__=='__main__':
    setup();run(sys.argv[1],sys.argv[2])

