from pathlib import Path
import os
import sys
import json
import gzip
import hashlib
import subprocess
import numpy as np
import torch
import run_gpu as v1

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
DATA = ROOT / "data"
SEEDS = list(range(42,47))
v1.DATA = DATA
v1.OUT = OUT
v1.CACHE = OUT / 'cache'
def setup():
    assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID' and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    print('GPU', os.environ['CUDA_VISIBLE_DEVICES'], torch.cuda.get_device_name(), 'free_bytes', torch.cuda.mem_get_info()[0], flush=True)
    v1.seed(42)

def ledger(ds):
    return [json.loads(r) for r in (DATA / (ds + '_ledger.jsonl')).read_text().splitlines()]

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name+'.tmp')
    data = json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    t.write_bytes(gzip.compress(data,mtime=0) if p.suffix=='.gz' else data)
    t.replace(p)

def read(path):
    p=Path(path)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())

if __name__ == '__main__':
    setup()
    for stage in ('frozen','ft'):
        for ds in ('inspec','MPDD','AeBAD'):
            v1.run(ds,stage)
