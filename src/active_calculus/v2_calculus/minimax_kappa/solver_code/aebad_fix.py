import json,time
from pathlib import Path
from endpoint import solve
from prepare import read
from fworld import FWorld
u,y,m,ss=read('AeBAD');a,b=list(m.values())[-2:];f=FWorld(y,(a>=.5).astype(int),(b>=.5).astype(int),ss['all'],False)
out=[]
for k in (604,603):
    t0=time.monotonic();res,best,n=solve(f,k,260,deep=True,fixing=True)
    out.append(dict(B=k,decision=res,feasible=best,nodes=n,seconds=time.monotonic()-t0))
    print(out[-1],flush=True);Path('aebad_fixing.json').write_text(json.dumps(out))
    if k==604 and res is True:break

