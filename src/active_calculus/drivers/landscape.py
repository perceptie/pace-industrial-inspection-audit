from pathlib import Path
import ctypes,sys,itertools,json,time,os
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
W=Path(__file__).resolve().parents[1]
C=W/'v2_calculus/minimax_kappa/solver_code'
sys.path.insert(0,str(C))
from recertify_f1 import library,certify as cert_f1,gap
from exact_anchor import search
from r2_auroc_certs import certify as cert_auc, pair_kernel,score_mask
from integer_gate import exact_ba,exact_brier,integer_brier
from exact_tables import ba,brier
from concurrent.futures import ProcessPoolExecutor
B=W.parent/'results/suite_b_vision/panels'
O=W/'landscape_cells';O.mkdir(exist_ok=True)
@lru_cache(None)
def dataset(ds,scope):
 z=np.load(B/scope/(ds+'.npz'))
 return {k:z[k] for k in z.files}
@lru_cache(40)
def loss(ds,scope,i):
 z=dataset(ds,scope);return integer_brier(z['p'][i],z['y'])
@lru_cache(40)
def auc(ds,scope,i):
 z=dataset(ds,scope);return pair_kernel(z['y'],z['p'][i])
def jobs(which):
 for pnl in ['canonical','expanded']:
  for ds in ['inspec','MPDD','AeBAD']:
   z=dataset(ds,pnl);names=z['models']
   indices=[i for i,n in enumerate(names) if pnl=='canonical' or not (n.startswith('Leaked') or 'metadata' in n)]
   for i,j in itertools.combinations(indices,2):
    if pnl=='canonical' and names[i].split(' / ')[0]==names[j].split(' / ')[0]:continue
    for scope in ['S1','S2','S3','all']:
     if pnl=='canonical' and ds!='inspec' and scope=='S3':continue
     yield pnl,ds,i,j,scope,which
def one(task):
 pnl,ds,i,j,scope,m=task;path=O/('_'.join(map(str,task))+'.json')
 if path.exists():return
 z=dataset(ds,pnl);y=z['y'].astype(int);a,b=z['p'][[i,j]];s=z[scope];t=time.perf_counter()
 A,B=(a>=.5).astype(int),(b>=.5).astype(int);size=int(s.sum())
 r=dict(panel=pnl,dataset=ds,a=str(z['models'][i]),b=str(z['models'][j]),scope=scope,metric=m)
 if m=='linear':
  xa,da=loss(ds,pnl,i);xb,db=loss(ds,pnl,j);den=max(da,db);v=[q*(den//db)-p*(den//da) for p,q in zip(xa,xb)]
  d=(A==y).sum(0)-(B==y).sum(0);lin={}
  for mm in ('BA','Brier'):
   fn=(lambda k,sg:ba(y,d,s,k,sg)) if mm=='BA' else (lambda k,sg:brier(y,v,5*den,s,k,sg))
   k=exact_ba(d,y,s) if mm=='BA' else exact_brier(v,y,s)
   lo,hi=[fn(size,u)[0] for u in (1,-1)];nom=fn(0,1)[0];sg=1 if nom>0 else -1
   row=dict(kappa=k,nominal=str(nom),lower=str(lo),upper=str(hi))
   if type(k)==int:
    bad,ids=fn(k,sg);before=fn(k-1,sg)[0];assert sg*bad<0<=sg*before and len(ids)==k
    row.update(witness=ids,witness_gap=str(bad),gap_before=str(before))
   elif k is None:assert lo>=0 if sg==1 else hi<=0
   if nom and (lo if sg==1 else -hi)<=0:
    l,h=1,size
    while l<h:
     mid=(l+h)//2
     if sg*fn(mid,sg)[0]<=0:h=mid
     else:l=mid+1
    row['first_loss_of_strict_order']=h
   else:row['first_loss_of_strict_order']=0 if not nom else None
   lin[mm]=row
  r['metrics']=lin
 elif m=='AUROC':
  h=auc(ds,pnl,i)-auc(ds,pnl,j);n=int(h.sum());r['nominal_numerator']=n
  if n:
   mat=h*int(np.sign(n));cap=min(16,size)
   while True:
    w,proof=cert_auc(mat,s,y,cap)
    if w is not None or cap==size:break
    cap=min(cap*2,size)
   v=score_mask(mat,y,s,w) if w is not None else None
   assert v is None or v<0
   r.update(kappa=len(w) if w is not None else None,witness=w,witness_numerator=v,exclusion=proof,status='exact')
  else:r.update(kappa='tie',status='baseline_tie')
 else:
  lib=library(C/'signcell.so');cap=min(16,size)
  while True:
   f=cert_f1(lib,y,A,B,s,[0,cap],node_limit=4000) if cap else dict(status='certified_no_strict_reversal',after=[None,None],exact_nominal=str(gap(y,A,B))) if gap(y,A,B) else dict(status='baseline_tie',after=None,exact_nominal='0')
   if f['status']!='bounded' or cap==size or f['after'][1] is not None or f['after'][0]<=cap:break
   cap=min(2*cap,size)
  if f['status']=='bounded':
   lo,hi=f['after'];oracle=ctypes.CDLL(str(C/'oracle.so'));aa,bb=(A,B) if Q(f['exact_nominal'])>0 else (B,A)
   for limit in (100,500,2000):
    upper=hi-1 if hi is not None else size
    if upper<lo:break
    k=upper if hi is not None else min(upper,max(lo,cap))
    for _ in range(20):
     yes,w,nodes,_=search(oracle,y,aa,bb,s,k,limit)
     if yes is None:break
     if yes:lo=k+1
     else:
      assert gap(y,aa,bb,w)<0
      hi=len(w);f.update(witness_deleted=w,exact_witness_margin=str(gap(y,aa,bb,w)))
     if hi==lo or lo>size:break
     k=(lo+(hi-1 if hi is not None else size))//2
    if lo>size or lo==hi:break
   if lo>size:lo=hi=None
   f.update(after=[lo,hi],status='bounded' if lo!=hi else 'exact_finite' if hi is not None else 'certified_no_strict_reversal')
  r['proof']=f
 r['seconds']=time.perf_counter()-t;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path)
if __name__=='__main__':
 metric=sys.argv[1];items=list(jobs(metric))
 if metric!='linear':items=[t for t in items if t[0]=='expanded']
 # Start narrow scopes first; schedule larger panels across independent processes.
 items.sort(key=lambda t:(['S1','S2','S3','all'].index(t[4]),t[2],t[3],t[1]))
 with ProcessPoolExecutor(int(sys.argv[2])) as ex:
  for _ in ex.map(one,items,chunksize=1):pass
