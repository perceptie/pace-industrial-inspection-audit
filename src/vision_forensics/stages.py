import collections
import time
from runtime import *
def run(script,*args):
    subprocess.run([sys.executable,'-u',str(OUT/'code'/script),*args],check=True)
def count(pattern,exclude_new=False):
    return sum(not exclude_new or not p.name.startswith(('ConvNeXt','Swin','ViT')) for p in OUT.glob(pattern))
def wait_for(pattern,n,exclude_new=False):
    while True:
        m=count(pattern,exclude_new)
        assert m<=n,(pattern,m,n)
        if m==n:
            return
        time.sleep(30)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='canonical':
        wait_for('predictions/*/*/*.jsonl.gz',400,True)
        run('benchmark.py')
    elif stage=='baseline':
        wait_for('predictions/*/*/*.jsonl.gz',490)
        run('export.py')
        run('scenario.py')
        run('distortion.py')
    elif stage=='causal_canonical':
        while len([p for p in (OUT/'causal'/'runs').glob('*.json.gz') if not any(tag in p.name for tag in ('ConvNeXt','Swin','ViT'))])<279:
            time.sleep(30)
        run('causal_summary.py','canonical')
    elif stage=='causal_expanded':
        wait_for('causal/runs/*.json.gz',459)
        run('causal_summary.py','expanded')
