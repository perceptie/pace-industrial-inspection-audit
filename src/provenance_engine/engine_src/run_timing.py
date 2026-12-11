"""Run the full timing protocol; resume skips existing per-trial JSON, so use an empty runs directory for a fresh run."""
import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from workload import ROOT
def job(script,backend,base):
    log=ROOT/'runs'/f'frozen-{script}-{backend}.log'
    with log.open('w') as f:subprocess.run([sys.executable,str(ROOT/'src'/f'{script}.py'),backend],env={**os.environ,'CPU_BASE':str(base)},stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:
        wave=[p.submit(job,'scale_runner',b,c) for b,c in [('shacl',32),('sql',42),('python',52)]]
        for f in wave:f.result()
        wave=[p.submit(job,s,b,c) for s,b,c in [('scale_runner','cpp',32),('stream_runner','cpp',42),('stream_runner','python',52)]]
        for f in wave:f.result()

