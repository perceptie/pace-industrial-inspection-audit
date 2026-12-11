import itertools,json,numpy as np
from endpoint import solve
from fworld import FWorld
from pathlib import Path
rng=np.random.default_rng(34791);log=[]
for i in range(25):
    y=rng.permutation(np.arange(14)%2);A,B=rng.integers(0,2,(2,5,len(y)));s=np.arange(len(y))<10;budget=1+i%4
    f=FWorld(y,A,B,s,False);values=[]
    for k in range(budget+1):
        for zz in itertools.combinations(np.flatnonzero(s),k):
            z=np.ones(len(y),int);z[list(zz)]=0
            score=lambda h:2*(h@(y*z))/(y@z+h@z)
            values.append(np.mean(score(A)-score(B)))
    target=min(values)+(.0001 if i%2 else -.0001)
    decision,best,n=solve(f,budget,.3,deep=True,target=target)
    assert best>=min(values)-1e-12
    assert decision is None or decision==(min(values)>=target),(i,decision,min(values),target)
    log.append(dict(instance=i,B=budget,brute=min(values),target=target,proved=decision,witness=best,nodes=n))
Path('endpoint_gate.json').write_text(json.dumps(log))

