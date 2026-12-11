import json,sys,os,time,subprocess,resource,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from workload import ROOT,DATA,read,file_hash,build_hash
from pace_incremental import State,full
import numpy as np
FRACS=[.0001,.0005,.001,.005,.01,.05,.1]
KINDS=['arrivals','crosswalk','predictions']
def rss():return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/1048576
def pytrial(path,patch,kind,t):
    u,s=read(path);i=np.fromfile(patch,'<u4').astype(np.int64);n=len(u)
    base=rss();st=State(u,s,n+len(i));indexed=rss()
    tic=time.perf_counter_ns();st.apply(i,kind,t);inc=st.result();ti=(time.perf_counter_ns()-tic)/1e9
    # Independent mutation replay against a separate raw copy, outside full evaluation.
    a=s.reshape(-1,2)
    if kind=='arrivals':
        added=u[i].copy();added['group']=np.arange(n,n+len(i));u=np.concatenate([u,added]);a=np.concatenate([a,a[i]])
    elif kind=='crosswalk':u['group'][i]=(i+1)%n
    else:a[i,0]=(a[i,0]+1+t)%8
    tic=time.perf_counter_ns();fresh=full(u,a);tf=(time.perf_counter_ns()-tic)/1e9
    return dict(incremental=inc,full=fresh,inc_s=ti,full_s=tf,index_rss_delta_MiB=indexed-base,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def run(b,n,f,kind,t):
    path=DATA/f'n{n}_cv0.00.bin';patch=DATA/f'patch-{n}-{f}-{kind}-{t}.bin'
    seed=20261130+t*1000+KINDS.index(kind)*100+FRACS.index(f)
    if not patch.exists():
        ids=np.random.default_rng(seed).choice(np.arange(0,n,4) if kind=='crosswalk' else n,int(round(n*f)),replace=False).astype('<u4');ids.tofile(patch)
    args=[str(ROOT/'pace_cpp'),'stream'] if b=='cpp' else [sys.executable,__file__,'child']
    cmd=['taskset','-c',str(int(os.environ.get('CPU_BASE','42'))+t-1),*args,str(path),str(patch),kind,str(t)]
    p=subprocess.run(cmd,capture_output=True,text=True)
    row=dict(backend=b,N=n,fraction=f,mutation=kind,trial=t,seed=seed,argv=shlex.join(cmd))
    row.update(build_sha256=build_hash(b),workload_sha256=file_hash(path),patch_sha256=file_hash(patch))
    if p.returncode:row.update(error=p.stderr[-1500:],exit=p.returncode)
    else:
        row.update(json.loads(p.stdout));row['exact']=row['incremental']==row['full'];row['speedup']=row['full_s']/row['inc_s']
    (ROOT/'runs'/f'stream-{b}-{n}-{f}-{kind}-{t}.json').write_text(json.dumps(row))
    return row
if __name__=='__main__':
    if sys.argv[1]=='child':print(json.dumps(pytrial(*sys.argv[2:5],int(sys.argv[5]))))
    else:
        b=sys.argv[1]
        with ThreadPoolExecutor(5) as pool:
            for n in (100000,500000):
                for f in FRACS:
                    for kind in KINDS:
                        jobs=[pool.submit(run,b,n,f,kind,t) for t in range(1,6) if not (ROOT/'runs'/f'stream-{b}-{n}-{f}-{kind}-{t}.json').exists()]
                        rows=[j.result() for j in jobs]
                        if rows:print(n,f,kind,rows[0].get('exact',rows[0].get('error')),flush=True)

