import time
import collections
from runtime import *

def main():
    while len([p for p in (OUT/'causal'/'runs').glob('*.json.gz') if not any(t in p.name for t in ('ConvNeXt','Swin','ViT'))])<279:
        time.sleep(20)
    setup()
    all_runs=[]
    for ds in ('inspec','MPDD','AeBAD'):
        rows=ledger(ds)
        pix=v1.load_pixels(rows,224)
        stamp=sha(DATA/(ds+'_ledger.jsonl'))
        for arch in ('r18','r50'):
            baseline=OUT/'cache'/f'{ds}_{stamp[:16]}_{arch}_224.pt'
            ref=torch.load(baseline,weights_only=True,map_location='cpu')
            for s in SEEDS:
                start=time.monotonic()
                v1.seed(s)
                net=v1.backbone(arch).cuda().eval().to(memory_format=torch.channels_last)
                with torch.inference_mode():
                    out=torch.cat([net.embed(v1.norm(part),multi=arch=='r50').cpu() for part in pix.split(24)])
                residual=float((out-ref).abs().max())
                assert out.shape==ref.shape and torch.equal(out,ref),(ds,arch,s,residual)
                all_runs.append(dict(dataset=ds,arch=arch,seed=s,shape=list(out.shape),max_abs_difference=residual,
                     all_elements_bit_equal=True,embedding_tensor_data_sha256=hashlib.sha256(out.numpy().tobytes()).hexdigest(),seconds=time.monotonic()-start))
                del out,net
                torch.cuda.empty_cache()
            print(ds,arch,'all five independent full-ledger extractions bit-identical',flush=True)
        del pix
    dump(OUT/'forensics'/'embedding_seed_verification.json',dict(rows=all_runs,seeds=SEEDS,
         source='All staged RGB views; original strict official-weight load; deterministic fp32 eval at 224x224 on canonical GPU; equal tensors checked over every feature element.'))
if __name__=='__main__':main()
