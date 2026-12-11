import time,json
from pathlib import Path
from fworld import FWorld
from prepare import read
from endpoint import solve
u,y,m,ss=read('AeBAD');a,b=list(m.values())[-2:]
w=FWorld(y,(a>=.5).astype(int),(b>=.5).astype(int),ss['all'],False)
records=[]
for k in (604,603):
    t=time.monotonic();res,best,nodes=solve(w,k,220,deep=True,filtering=True)
    records.append(dict(B=k,decision=res,feasible=best,nodes=nodes,seconds=time.monotonic()-t));print(records[-1],flush=True)
    Path('aebad_filtered.json').write_text(json.dumps(records))
    if res is True and k==604:break

