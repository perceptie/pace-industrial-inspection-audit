from landscape import *
from recertify_f1 import candidate
t=time.perf_counter();z=dataset('inspec','expanded');y=z['y'];a,b=(z['p'][[11,14]]>=.5).astype(int);s=z['all'];n=gap(y,a,b);assert n>0
lo=1;hi=len(y)-2;best=None
while lo<=hi:
 k=(lo+hi)//2;v=candidate(y,a,b,s,k);q=gap(y,a,b,v);print('witness probe',k,len(v),str(q),flush=True)
 if q<0:hi=len(v)-1;best=v
 else:lo=k+1
assert best
k=len(best);print('candidate',k,flush=True)
for h in (k-1,k-2,k-3,k-4):
 print('start',h,flush=True)
 result,w,nodes,_=search(ctypes.CDLL(str(C/'oracle.so')),y,a,b,s,h,2000)
 print('decision',h,result,nodes,flush=True)
 if result is True:
  if h==len(best)-1:
   f=dict(status='exact_finite',after=[len(best)]*2,exact_nominal=str(n),witness_deleted=best,exact_witness_margin=str(gap(y,a,b,best)),anchor_calls=[dict(budget=h,decision=True,nodes=nodes)],proof='Fresh integer affine exclusion for all smaller budgets and a directly rescored negative shared world.')
   r=dict(panel='expanded',dataset='inspec',a=str(z['models'][11]),b=str(z['models'][14]),scope='all',metric='F1',proof=f,seconds=time.perf_counter()-t)
   (W/'hard_f1.json').write_text(json.dumps(r));break
 elif result is False:best=w
