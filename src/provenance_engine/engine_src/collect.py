"""Aggregate only complete fresh outcomes. Statistics use linearly interpolated quartiles."""
from collections import defaultdict
from pathlib import Path
from fractions import Fraction as F
import csv,json,platform,statistics as st,subprocess,sys,os,hashlib,datetime,sqlite3
import numpy as np
from workload import ROOT,DATA,AXES,config,read
from metrics import uniform_terms,theory,exact
from verify_suites import dump,csvout
R=ROOT/'results';runs=ROOT/'runs'
def desc(v):
    return {} if not v else dict(median=float(np.median(v)),q1=float(np.quantile(v,.25)),q3=float(np.quantile(v,.75)),iqr=float(np.quantile(v,.75)-np.quantile(v,.25)),min=min(v),max=max(v))
def describe(rows,pairs):
    out={}
    for src,tag in pairs:
        for k,v in desc([r[src] for r in rows if src in r]).items():out[tag+'_'+k]=v
    return out
def load(name):return [json.load(p.open()) for p in sorted(runs.glob(name))]
def exp4():
    raw=load('scale-*.json');assert len(raw)==540
    by=defaultdict(list);chk=defaultdict(dict)
    for row in raw:
        by[row['backend'],row['axis'],row['x']].append(row)
        if row['status']=='ok' and row['backend']!='shacl':chk[row['axis'],row['x'],row['trial']][row['backend']]=row['result']
    details={}
    for a,xx in AXES.items():
        for x in xx:
            n,d,k,cv=config(a,x);path=DATA/f'n{n}_cv{cv:.2f}.bin';u,s=read(path)
            fact=dict(N=n,M=len(s),d=d,K=k,actual_cv=float(u['m'].std()/u['m'].mean()),mean_m=float(u['m'].mean()),max_m=int(u['m'].max()))
            if a=='C':
                h=uniform_terms(u,s);scores=exact(h);fact['theorem3']=theory(h,scores);fact['scores']=scores
            details[a,x]=fact
    summary=[]
    for (b,a,x),group in sorted(by.items()):
        assert sorted(r['trial'] for r in group)==[1,2,3,4,5]
        ok=[r for r in group if r['status']=='ok']
        summary.append(dict(backend=b,axis=a,x=x,**details[a,x],ok=len(ok),timeouts=sum(r['status']=='timeout' for r in group),errors=sum(r['status']=='error' for r in group),
            **describe(ok,[('seconds','wall_s'),('rss_MiB','peak_rss_MiB')])))
    diff=[dict(axis=k[0],x=k[1],trial=k[2],match=len(v)==3 and v['cpp']==v['python']==v['sql']) for k,v in chk.items()]
    dump(R/'exp4_scalability.json',dict(trials=raw,summary=summary,differential=diff));csvout(R/'exp4_summary.csv',summary)
def exp5():
    raw=load('stream-*.json');assert len(raw)==420
    by=defaultdict(list);checks=defaultdict(dict)
    for row in raw:
        by[row['backend'],row['N'],row['fraction'],row['mutation']].append(row)
        checks[row['N'],row['fraction'],row['mutation'],row['trial']][row['backend']]=row.get('full')
    summary=[]
    for (b,n,f,kind),group in sorted(by.items()):
        assert sorted(r['trial'] for r in group)==[1,2,3,4,5]
        summary.append(dict(backend=b,N=n,M=2*n,fraction=f,delta=int(round(n*f)),mutation=kind,trials=5,exact=sum(bool(r.get('exact')) for r in group),
            **describe(group,[('inc_s','incremental_s'),('full_s','full_s'),('speedup','speedup'),('index_rss_delta_MiB','index_rss_delta_MiB'),('peak_MiB','process_peak_MiB')])))
    cross=[dict(N=k[0],fraction=k[1],mutation=k[2],trial=k[3],match=len(v)==2 and v['cpp']==v['python']) for k,v in checks.items()]
    dump(R/'exp5_incremental.json',dict(trials=raw,summary=summary,cross_backend=cross));csvout(R/'exp5_summary.csv',summary)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def env():
    def cmd(argv):return subprocess.check_output(argv,text=True).strip()
    src={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'src').glob('*')) if p.is_file()}
    inp={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'inputs').rglob('*')) if p.is_file()}
    dump(R/'env_manifest.json',dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=platform.node(),uname=platform.uname()._asdict(),os=platform.freedesktop_os_release(),
        lscpu=json.loads(cmd(['lscpu','--json'])),ram=Path('/proc/meminfo').read_text().splitlines()[0],python=sys.version,python_executable=sys.executable,
        gxx=cmd(['/usr/bin/g++-13','--version']),sqlite=sqlite3.sqlite_version,numpy=np.__version__,blas_threads=os.getenv('OPENBLAS_NUM_THREADS'),hashseed=os.getenv('PYTHONHASHSEED'),
        compiler_command='/usr/bin/g++-13 -O3 -std=c++20 src/pace_cpp.cpp -ljson-c -lcrypto -o pace_cpp',binary_sha256=sha(ROOT/'pace_cpp'),source_sha256=src,input_sha256=inp,
        cwd=str(ROOT),trial_protocol='Each trial uses a fresh process pinned to one logical CPU. Five trial workers per backend, no more than 16 simultaneous workers. Elapsed monotonic wall time and GNU time maximum resident KiB/1024. Shared host, no CPU frequency lock.',
        seed='workload NumPy PCG64 20261130+N; stream patch PCG64 20261130+1000*trial+100*mutation_index+fraction_index, sampled without replacement; exact per trial in exp5.',
        commands=[sys.executable+' src/workload.py',sys.executable+' -m pip install --no-index --find-links inputs/wheels --target deps pyshacl==0.30.1',
                  sys.executable+' src/run_timing.py',*[sys.executable+' src/scale_runner.py '+x for x in ('cpp','python','sql','shacl')],*[sys.executable+' src/stream_runner.py '+x for x in ('cpp','python')],
                  *[sys.executable+' src/verify_suites.py '+str(x) for x in (1,3)],*[sys.executable+' src/'+x+'.py' for x in ('shacl_interop','retain_replay','collect','finalize')]],
        per_trial_commands='exp4_scalability.json and exp5_incremental.json / trials[*].argv'))
if __name__=='__main__':exp4();exp5();env()

