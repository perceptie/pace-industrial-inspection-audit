import os
import gzip
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
VISION = Path(os.environ.get('PACE_V2_ROOT', OUT.parents[1]))/'inputs/release/vision'
PROBE1 = OUT.parent/'forensics_distortion'
PROBE2 = OUT.parent/'minimax_kappa'
SEEDS = list(range(42,47))
REGIMES = ['S1','S2','S3']
MODELS = [
    'ResNet-18-FT / frame', 'ResNet-18-FT / unit-balanced',
    'ResNet-34-FT / frame', 'ResNet-50-FT / frame', 'MobileNetV3-Large-FT / frame',
    'ResNet-18-Frozen-LP / frame', 'ResNet-18-Frozen-LP / unit-balanced',
    'MV-AttnMIL-R50 / bag', 'Unsup-Mahalanobis-R50 / normal-only',
]
def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def dump(path, obj):
    path = OUT/path
    tmp = path.with_suffix('.part')
    raw = json.dumps(obj, ensure_ascii=False, separators=(',',':'), allow_nan=False).encode()
    if path.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    tmp.write_bytes(raw)
    tmp.replace(path)

def read(path):
    path = OUT/path
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)

def ledger():
    return list(map(json.loads,(VISION/'data/inspec_ledger.jsonl').read_text().splitlines()))

def features_path(arch):
    prefix = sha(VISION/'data/inspec_ledger.jsonl')[:16]
    return VISION/'cache'/f'inspec_{prefix}_{arch}_224.pt'

def cell(arm, model, seed):
    return 'runs/'+arm+'__'+model.replace(' / ','__')+'__'+str(seed)+'.json.gz'
