from landscape import *
from collections import Counter
out=W.parent/'results/suite_cde_calculus';p=out/'expanded_modern_kappa_landscape.json';d=json.loads(p.read_bytes());totals=Counter();audit={}
for r in d['pairs']:
 ds,scope=r['dataset'],r['scope'];z=dataset(ds,'expanded');y=z['y'].astype(int);s=z[scope];names=z['models'].tolist();i,j=[names.index(r[x]) for x in ['a','b']]
 v=r['metrics']['F1'];f=v['proof'];a,b=(z['p'][[i,j]]>=.5).astype(int);nom=gap(y,a,b);assert Q(f['exact_nominal'])==nom
 fields=f['after'];assert fields is None or fields[0]==fields[1]
 if v['kappa']=='tie':assert nom==0
 elif v['kappa'] is not None:
  w=f['witness_deleted'];assert len(set(w))==len(w)==v['kappa'] and s[w].all() and gap(y,a,b,w)*nom<0;totals['exact_f1_witnesses']+=1
 af=W/'f1_audit'/f'expanded_{ds}_{i}_{j}_{scope}_F1.json'
 if f.get('unresolved_allocations') or f.get('nodes',0)>40000:
  assert af.exists(),af
  proof=json.loads(af.read_bytes());assert proof['status'] is True
  f['affine_exclusion_replay']=proof;totals['affine_exclusions']+=1
 av=r['metrics']['AUROC'];h=auc(ds,'expanded',i)-auc(ds,'expanded',j)
 if av['kappa']=='tie':assert h.sum()==0
 else:
  ex=av['exclusion'];assert ex['integer_lower_bound']>=0
  w=av['witness'];assert ex['budget']==(int(s.sum()) if w is None else len(w)-1)
  if w is not None:
   assert score_mask(h*int(np.sign(h.sum())),y,s,w)==av['witness_numerator']<0;totals['integer_auc_witnesses']+=1
 for m in ['BA','Brier','F1','AUROC']:totals['queries_'+m]+=1
assert len(d['pairs'])==780 and len(d['orders'])==48 and all(r['complete'] for r in d['orders'])
d['verified_counts']=dict(totals);p.write_text(json.dumps(d,separators=(',',':')));print(totals)
