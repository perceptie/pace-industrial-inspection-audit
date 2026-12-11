from pathlib import Path as P
import subprocess,concurrent.futures
w=P.cwd();c=w/'v2_calculus/minimax_kappa/solver_code';jobs=[(c/name,c/(name.stem+'.so')) for name in map(P,('f1.cpp','signcell.cpp','fraction_search.cpp','quad.cpp','oracle.cpp'))]
for group in ('active_voi_robots','margin_repair'):
 base=w/'v2_calculus'/group
 for level,files in [('study3',[('engine.cpp','engine.so')]),('study4',[('engine.cpp','engine_base.so'),('active.cpp','engine.so'),('independent.cpp','independent.so')])]:
  for a,b in files:jobs.append((base/level/a,base/level/b))
hdr=w/'v2_calculus/active_voi_robots/study4/exact_mean.hpp'
import shutil
shutil.copyfile(hdr,w/'v2_calculus/margin_repair/study4/exact_mean.hpp')
def build(j):
 src,dst=j
 subprocess.run(['g++','-std=c++20','-O3','-fPIC','-shared',str(src),'-o',str(dst)],check=True)
 print(dst.relative_to(w),flush=True)
with concurrent.futures.ThreadPoolExecutor() as ex:list(ex.map(build,jobs))
