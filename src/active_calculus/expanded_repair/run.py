import repair as r
from repair import *
import os
full=pack(np.ones(len(y),'i'));s0=pack(init());ob=[];sg={};baseline_ties=[]
for o in eng:
 nom=exact(o,1,full)
 if not nom:baseline_ties.append(key(o));continue
 direction=1 if nom>0 else -1
 if exact(o,direction,s0)<=0:ob.append(o);sg[o]=direction
r.sg=sg
def run(tag,e):
 ft=Fraction(1,10**9)-frac(e);c=np.array([1 if tag=='uniform' else {'coal_conveyor':2,'metallurgy':4,'oil_chemical':5,'power':3,'tunnel':4}[units[i].split('-')[0]]+(2 if 'Wheeled' in units[i] else 1)+int(units[i].split('-')[-1])%3 for i in ids]);tau=float(ft)
 start=perf_counter();x=greedy(ob,c,tau);v=checked(ob,x,c,ft);assert v['certified']==len(ob)
 ts=perf_counter()-start
 single=[greedy([o],c,tau) for o in ob];u=sorted(set().union(*single));vu=checked(ob,u,c,ft);assert vu['certified']==len(ob)
 failures=[]
 for i in x:
  st=state([j for j in x if j!=i]);p=pack(st)
  for o in ob:
   val=exact(o,sg[o],p)
   if val<ft:failures.append(dict(lock=i,obligation=key(o),margin=str(val)));break
  else:raise ValueError(('removable',i))
 save(f'{tag}_{e}.json',dict(models=models,RGB_indices=rgb,suspect_units=[units[i] for i in ids],pairs=105,total_pair_metrics=len(eng),nominal_ties=baseline_ties,obligations=[key(o) for o in ob],winner_direction={key(o):sg[o] for o in ob},eps=e,cost_model=tag,tau=str(ft),greedy=v,greedy_seconds=ts,union=vu,greedy_to_union=(v['cost']/vu['cost'] if vu['cost'] else 1),inclusion_minimality=failures))
if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]))
