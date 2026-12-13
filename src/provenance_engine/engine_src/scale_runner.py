import csv,json,os,shlex,sys,time,resource,subprocess,statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from workload import AXES,config,read,create,ROOT,DATA,file_hash,build_hash
def one(backend,axis,x,t):
    n,d,k,cv=config(axis,x)
    file=DATA/f'n{n}_cv{cv:.2f}.bin'
    if backend=='cpp': cmd=[str(ROOT/'pace_cpp'),'scale',str(file),str(d),str(k)]
    else: cmd=[sys.executable,__file__,'child',backend,str(file),str(d),str(k)]
    timer=ROOT/'runs'/f'{backend}-{axis}-{x}-{t}.time'
    cpu=int(os.environ.get('CPU_BASE',32))+t-1
    argv=[os.environ.get("PACE_GNU_TIME", "time"),'-f','%M','-o',str(timer),'timeout','-k','2','120' if backend in ('shacl','sql') else '600','taskset','-c',str(cpu),*cmd]
    bh=build_hash(backend);ih=file_hash(file)
    start=time.perf_counter();p=subprocess.run(argv,capture_output=True,text=True)
    elapsed=time.perf_counter()-start
    status='ok' if p.returncode==0 else 'timeout' if p.returncode==124 else 'error'
    row=dict(backend=backend,axis=axis,x=x,trial=t,N=n,d=d,K=k,cv_target=cv,seconds=elapsed,rss_MiB=int(timer.read_text().strip().splitlines()[-1])/1024,status=status,exit=p.returncode,argv=shlex.join(argv))
    row.update(build_sha256=bh,workload_sha256=ih)
    if status=='ok': row['result']=json.loads(p.stdout)
    elif status=='error': row['stderr']=p.stderr[-1500:]
    (ROOT/'runs'/f'scale-{backend}-{axis}-{x}-{t}.json').write_text(json.dumps(row))
    return row
if __name__=='__main__' and sys.argv[1]=='child':
    b,path,d,k=sys.argv[2:];u,s=read(path)
    if b=='shacl':from baseline_shacl import scale
    elif b=='sql':from pace_sql import scale
    else:from pace_core import scale
    print(json.dumps(scale(u,s,int(d),int(k))))
elif __name__=='__main__':
    b=sys.argv[1]
    with ThreadPoolExecutor(5) as pool:
        for a,xx in AXES.items():
            for x in xx:
                jobs=[pool.submit(one,b,a,x,t) for t in range(1,6) if not (ROOT/'runs'/f'scale-{b}-{a}-{x}-{t}.json').exists()]
                rows=[f.result() for f in jobs]
                if rows:print(a,x,rows[0]['status'],round(rows[0]['seconds'],3),flush=True)

