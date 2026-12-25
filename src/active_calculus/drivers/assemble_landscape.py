from landscape import *
from collections import Counter
from fractions import Fraction as Q
def present():
 rows={};tables=[];canonical=[]
 for f in sorted(O.glob('*.json')):
  d=json.loads(f.read_bytes())
  if d['panel']=='canonical':canonical.append(d);continue
  key=(d['dataset'],d['scope'],d['a'],d['b'])
  r=rows.setdefault(key,dict(dataset=key[0],scope=key[1],a=key[2],b=key[3],metrics={}))
  vals=r['metrics'];m=d['metric']
  if m=='linear':
   vals.update(d['metrics']);r['linear_seconds']=d['seconds']
  elif m=='F1':
   p=d['proof'];vals[m]=dict(nominal=p['exact_nominal'],kappa=('tie' if p['after'] is None else p['after'][0]) if p['status']!='bounded' else 'unresolved',proof=p,seconds=d['seconds'])
  else:
   yy=dataset(key[0],'expanded')['y'];vals[m]=dict(nominal=str(Q(d['nominal_numerator'],10*int(yy.sum())*int((1-yy).sum()))),**{k:v for k,v in d.items() if k in ('kappa','witness','witness_numerator','exclusion','seconds','status')})
 for ds in ('inspec','MPDD','AeBAD'):
  z=dataset(ds,'expanded');names=[str(n) for n in z['models'] if 'metadata' not in n and not n.startswith('Leaked')]
  for scope in ('S1','S2','S3','all'):
   rr=[v for v in rows.values() if v['dataset']==ds and v['scope']==scope]
   assert len(rr)==len(names)*(len(names)-1)//2
   for m in ('BA','Brier','F1','AUROC'):
    signs={};edges=set();strict=set();unresolved=[];cross={}
    for d in rr:
     a,b=d['a'],d['b']
     if m not in d['metrics']:unresolved.append([a,b]);continue
     p=d['metrics'][m];nom=Q(p['nominal']);sg=(nom>0)-(nom<0);signs[a,b]=sg;signs[b,a]=-sg
     if sg<0:a,b=b,a
     k=p['kappa']
     if k=='unresolved':unresolved.append([a,b]);continue
     cross[frozenset((a,b))]=k
     if k is None and sg:edges.add((a,b))
     if m in ('BA','Brier') and sg and p['first_loss_of_strict_order'] is None:strict.add((a,b))
    def hasse(e):
     assert all((a,c) in e for a,b in e for bb,c in e if b==bb) if not unresolved else True
     return sorted([a,b] for a,b in e if not any((a,c) in e and (c,b) in e for c in names))
    y=z['y'].astype(int)
    def score(name):
     idx=z['models'].tolist().index(name);p=z['p'][idx];h=(p>=.5).astype(int)
     if m=='F1':return sum(Q(2*int(hh@y),int(hh.sum()+y.sum())) for hh in h)/5
     if m=='BA':return sum(Q(int((h[:,y==c]==c).sum()),10*int((y==c).sum())) for c in (0,1))
     if m=='Brier':
      v,den=loss(ds,'expanded',idx);return -Q(sum(v),5*len(y)*den)
     return Q(int(auc(ds,'expanded',idx).sum()),10*int(y.sum())*int((1-y).sum()))
    scores={n:score(n) for n in names}
    for (a,b),val in signs.items():assert val==((scores[a]>scores[b])-(scores[a]<scores[b])),(ds,scope,m,a,b,val,scores[a],scores[b])
    ranking=sorted(names,key=lambda a:-scores[a])
    top={}
    for t in [1,3]:
     inside,out=ranking[:t],ranking[t:];seams=[(a,b) for a in inside for b in out]
     if any((a,b) not in signs or frozenset((a,b)) not in cross for a,b in seams):
      top[str(t)]=dict(status='unresolved');continue
     if any(signs[a,b]==0 for a,b in seams):
      top[str(t)]=dict(status='nonunique_nominal_boundary',tied_boundary=[[a,b] for a,b in seams if signs[a,b]==0]);continue
     assert all(signs[a,b]>0 for a,b in seams)
     v=[cross[frozenset((a,b))] for a,b in seams];k=min((x for x in v if type(x)==int),default=None)
     top[str(t)]=dict(nominal_set=inside,kappa=k,first_reversal_pairs=[[a,b] for (a,b),v0 in zip(seams,v) if k is not None and v0==k])
    row=dict(dataset=ds,scope=scope,metric=m,pairs=len(rr),complete=not unresolved,unresolved_pairs=unresolved,weak_dominance_edges=len(edges),hasse_covers=hasse(edges),top_breakdown=top,nominal_order=ranking)
    if m in ('BA','Brier'):row.update(strict_edges=len(strict),strict_hasse_covers=hasse(strict))
    tables.append(row)
 return dict(semantics='Five-seed scores maximize BA, F1, AUROC and negative Brier. Kappa is the first strict reversal under at-most deletions retaining both classes. JSON null indicates proved no strict reversal over the entire scope; tie denotes an exact nominal tie. A directed weak edge requires strict nominal order and no opposite strict order in any admissible world. Strict BA/Brier edges require a positive worst-case margin. Top-t budgets preserve membership of the nominal set against outsiders, allowing ties; a tied cutoff is separately identified.',pairs=list(rows.values()),orders=tables,unresolved_cell_count=sum(len(r['unresolved_pairs']) for r in tables)),canonical
if __name__=='__main__':
 result,can=present();out=W.parent/'results/suite_cde_calculus'
 (out/'expanded_modern_kappa_landscape.json').write_text(json.dumps(result,separators=(',',':')))
 (W/'v2_calculus/minimax_kappa/integer_linear_gate.json').write_text(json.dumps([dict(dataset=r['dataset'],a=r['a'],b=r['b'],scope=r['scope'],metric=m,exact=v['kappa']) for r in sorted(can,key=lambda d:(d['dataset'],d['a'],d['b'],d['scope'])) for m,v in r['metrics'].items()]))
 print(len(result['pairs']),result['unresolved_cell_count'])
