from landscape import *
from collections import Counter
out=W.parent/'results/suite_cde_calculus';stage=W/'cstage';z=W/'v2_calculus/minimax_kappa'
def read(p):return json.loads(p.read_bytes())
def save(n,v):(out/n).write_text(json.dumps(v,separators=(',',':')))
af=read(z/'r2_auroc_recertification.json')['cells'];au={(r['a'],r['b'],r['scope']):r for r in af}
f1={(r['dataset'],r['a'],r['b'],r['scope']):r for r in read(stage/'f1_final.json')['rows']}
queries=[]
for p in sorted(O.glob('canonical*linear.json')):
 d=read(p);key=d['dataset'],d['a'],d['b'],d['scope'];m=dict(d['metrics']);f=f1[key];assert f['status']!='bounded';m['F1']=dict(kappa='tie' if f['after'] is None else f['after'][0],proof=f)
 if key[0]=='inspec':
  a=au[key[1:]];m['AUROC']=dict(kappa=a['kappa'][0],proof=a)
 queries.append(dict(dataset=key[0],a=key[1],b=key[2],scope=key[3],metrics=m,linear_seconds=d['seconds']))
counts=Counter()
for r in queries:counts[r['dataset']]+=len(r['metrics'])
assert counts=={'inspec':688,'MPDD':90,'AeBAD':90}
save('canonical_queries.json',dict(counts=counts,rows=queries))
g=read(z/'fresh_graphs.json');c=read(z/'exp_inspecsafe_kappa_landscape.json');ext=read(z/'exp_mpdd_aebad_kappa.json');assert c['graph_components']==g
stats=Counter();per=Counter();mx=0
for ds,data in [('inspec',c),*ext['datasets'].items()]:
 for r in list(data['single_models'].values())+data['pairs']:
  for family in ('exclusion','merge','missing'):
   for scope,tab in r[family].items():
    for m,val in tab.items():
     if m not in ('BA','F1','Brier','AUROC','F1_by_seed'):continue
     for rec in (val if m=='F1_by_seed' else [val]):
      prev=None
      for k,b in sorted(rec['budgets'].items(),key=lambda kv:int(kv[0])):
       l,h=map(Q,b['outer']);al,ah=map(Q,b['attained_exact'])
       stats['rows']+=1;per[ds]+=1
       stats['inversions']+=l>h;stats['attainment_violations']+=not l<=al<=ah<=h
       if prev is not None:stats['nesting_violations']+=l>prev[0] or h<prev[1]
       if not int(k):
        stats['nominal_rows']+=1;stats['nominal_missed']+=not l<=Q(b['exact_b0'])<=h
       prev=l,h
assert stats['rows']==19020 and not any(stats[k] for k in ('inversions','attainment_violations','nesting_violations','nominal_missed')),stats
v=read(z/'exp_minimax_verification.json');assert sum(t['worlds'] for t in v['instances'])==201322
save('canonical_gates.json',dict(exact_queries=counts,interval_audit=stats,by_dataset=per,independently_enumerated_worlds=sum(t['worlds'] for t in v['instances']),max_discrepancy=v['max_abs_diff'],graphs={k:len(g[k]) for k in g},f1_zero_budget_gap=len(f1),auroc_zero_budget_gap=len(au)))
