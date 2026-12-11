from part_b import *
from single_repair import upgrade
from collect import collect_b
from r1_bounds import propagate
def fix():
 tag='uniform';e=0.;p=ROOT/'work/case_uniform_0.0.json';d=json.loads(p.read_bytes())
 for bundle,file,method in [('BA','compact_uniform_0.0.json','Exact-BA-MarginCover-MILP'),('BA+Brier','joint_strengthened_uniform_0.0.json','Exact-Joint-MILP')]:
  raw=d[bundle][method]
  if raw['solver']['status']=='Optimal' and raw['solver']['gap']==0 and raw['verification']['certified']==raw['verification']['obligations']:continue
  s=json.loads((ROOT/file).read_bytes());v=s['verification'];assert s['status']=='Optimal' and s['gap']==0 and s['bound']==v['cost'] and v['certified']==v['obligations']
  d[bundle][method]=dict(solver=s,verification=v,method_ms=s['runtime_ms'],original_attempt=raw,alternate_equivalent_formulation=file)
 save(p,d)
if __name__=='__main__':
 fix();upgrade();collect_b();p=ROOT/'part_b_margin_repair.json';d=propagate(json.loads(p.read_bytes()));save(ROOT.parent/'part_b_margin_repair.json',d)
