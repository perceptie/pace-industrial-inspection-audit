import time,json,sys
from pathlib import Path
from endpoint import solve
from prepare import read
from fworld import FWorld
u,y,m,ss=read('AeBAD');a,b=list(m.values())[-2:];f=FWorld(y,(a>=.5).astype(int),(b>=.5).astype(int),ss['all'],False)
k=int(sys.argv[1]);start=time.monotonic()
res,b,n=solve(f,k,360,deep=True,fixing=True)
Path('aebad_inherit_'+str(k)+'.json').write_text(json.dumps(dict(B=k,decision=res,feasible=b,nodes=n,seconds=time.monotonic()-start)))

