from endpoint import solve
from fworld import FWorld
from prepare import read
from pathlib import Path
import json,time
d=json.load(open('AeBAD_anchored.json'));u,y,m,s=read('AeBAD');r=d['pairs'][-1];o=r['exclusion']['all']['F1']
assert o['status']=='bounded'
w=FWorld(y,(m[r['a']]>=.5).astype(int),(m[r['b']]>=.5).astype(int),s['all'],False)
l,h=o['kappa'];audit=[]
while l<h:
    k=(l+h-1)//2;start=time.monotonic();res,best,nodes=solve(w,k,200.,deep=True)
    audit.append(dict(B=k,decision=res,feasible=best,nodes=nodes,sec=time.monotonic()-start))
    print(audit[-1],flush=True)
    if res is True:l=k+1
    elif res is False:h=k
    else:break
json.dump(dict(kappa=[l,h],log=audit),open('aebad_closure.json','w'))

