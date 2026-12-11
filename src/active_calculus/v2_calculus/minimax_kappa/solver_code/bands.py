from endpoint import solve
from fworld import FWorld
from prepare import read
from pathlib import Path
import numpy as np,json,time
def run(ds):
    d=json.load(open(ds+'_anchored.json'));u,y,m,sets=read(ds);ext={(a,b):(l,h) for a,b,l,h in json.load(open(ds+'_extrema.json'))};out=[]
    for p in list(d['single_models'].values())+d['pairs']:
        a,b=p['a'],p['b'];A=(m[a]>=.5).astype(int);B=(m[b]>=.5).astype(int) if b else np.zeros_like(A)
        for sk,s in sets.items():
            budget=int(s.sum());v=p['exclusion'][sk]['F1']['budgets'][str(budget)]
            raw=v['outer'].copy();att=v['attained'].copy()
            if sk=='all' and (a,b) in ext:att=list(ext[a,b])
            f=FWorld(y,A,B,s,False)
            for ix,sg in [(0,1),(1,-1)]:
                l,h=sg*raw[ix],sg*att[ix]
                if h-l<1e-7:continue
                f.w*=sg;f.base*=sg
                for _ in range(5):
                    if h-l<2e-5:break
                    target=(l+h)/2
                    decision,feas,_=solve(f,budget,.035,target=target)
                    h=min(h,feas)
                    if decision is True:l=max(l,target)
                    elif decision is None:break
                f.w*=sg;f.base*=sg
                raw[ix]=sg*l;att[ix]=sg*h
            assert raw[0]<=att[0]+1e-10 and raw[1]>=att[1]-1e-10
            out.append([a,b,sk,raw,att])
    Path(ds+'_bands.json').write_text(json.dumps(out))
if __name__=='__main__':
    for ds in ('inspec','MPDD','AeBAD'):run(ds)

