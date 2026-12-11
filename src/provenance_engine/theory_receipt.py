import datetime
from common import *
from importlib.metadata import version
path=ROOT/"v2_artifact_ref/theory/verify_theorems_v2_sympy.py"
cmd=[sys.executable,"-u",str(path)]
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
t=time.perf_counter_ns()
p=subprocess.run(cmd,capture_output=True,text=True)
elapsed=(time.perf_counter_ns()-t)/1e9
entries=[line for line in p.stdout.splitlines() if line.startswith("PASS T")]
assert p.returncode==0 and [l.split()[1] for l in entries]==["T"+str(i) for i in range(1,10)]
dump(OUT/"theory_check.json",dict(command=cmd,host=os.uname().nodename,utc=start,elapsed_s=elapsed,
   sympy=version("sympy"),numpy=version("numpy"),python=sys.version,source_sha256=sha(path),
   v1_checks_sha256=sha(path.with_name("v1_checks.py")),assertions_enabled=__debug__,
   exit=p.returncode,results=entries,stdout=p.stdout,stderr=p.stderr))

