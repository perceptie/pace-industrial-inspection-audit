"""Independent brute-force validation of both zero crossings on small panels."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random
import sys
import numpy as np

here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'supplementary/figures'))
from paired_budgets import solve
from linear_budgets import solve as linear_solve

def powerset(v):
    return [set(c) for r in range(len(v)+1) for c in combinations(v,r)]

def check():
    rand=Random(923605)
    ncases=nmasks=nplans=0
    for n in range(2,10):
        for trial in range(32):
            positives=rand.randrange(1,n)
            classes=[set(range(positives,n)),set(range(positives))]
            y=np.array([int(i<positives) for i in range(n)])
            s=set(rand.sample(range(n),rand.randrange(n+1))) if trial%4 else set(range(n))
            d=np.array([rand.randrange(-5,6) for _ in range(n)])
            def delta(mask):
                return sum(Fraction(sum(int(d[i]) for i in c-mask),10*len(c-mask)) for c in classes)
            if delta(set())==0:
                continue
            if delta(set())<0:d=-d
            choices=powerset(s)
            outcomes=[(m,delta(m)) for m in choices if all(c-m for c in classes)]
            weak=min((len(m) for m,g in outcomes if g<=0),default=None)
            strict=min((len(m) for m,g in outcomes if g<0),default=None)
            best={}
            for x in choices:
                floor=min(g for m,g in outcomes if m.isdisjoint(x))
                best[len(x)]=max(best.get(len(x),-2),floor)
            cost=min(i for i,g in best.items() if g>0)
            mask=np.array([i in s for i in range(n)])
            test=solve(y,mask,d,5)
            if test!=linear_solve(y,mask,d,5):
                raise RuntimeError(('Linear versus sorting reference',n,trial,s,d,y))
            if (weak,strict,cost,best[0],best[cost],best.get(cost-1))!=tuple(test[t] for t in
                      ('kappa_le','kappa','confirmations','unrestricted','floor','previous')):
                raise RuntimeError((n,trial,s,d,y,best,test))
            ncases+=1
            nmasks+=len(outcomes)
            nplans+=len(choices)
    print('Exhaustive checks, nominal leads only:',ncases,'panels,',nmasks,'admissible masks,',nplans,'retention sets')
if __name__=='__main__':
    check()
