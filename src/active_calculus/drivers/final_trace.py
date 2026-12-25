from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,subprocess,sys,os
w=Path(__file__).resolve().parents[1];out=w.parent/'results/suite_cde_calculus';z=w/'v2_calculus';e=z/'active_voi_robots/study4';sys.path.insert(0,str(e))
from support import exact,pack,init,units,models,ids
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
v=json.loads(subprocess.check_output([sys.executable,str(z/'demo_end_to_end_trace.py')]))
n=[models.index(name) for name in v['pair']];ob=(*n,'BA')
cf=out/'canonical_queries.json';row=next(r for r in read(cf)['rows'] if r['dataset']=='inspec' and [r['a'],r['b']]==v['pair'] and r['scope']=='S3')['metrics']['BA'];assert row['kappa']==v['quantify']['kappa'] and [row[k] for k in ('lower','upper')]==v['quantify']['outer']
df=z/'margin_repair/study4/work/repair'/('uniform_0.0_single_%d-%d-BA.json'%tuple(n));sol=read(df);assert sol['status']=='Optimal' and sol['gap']==0 and round(sol['bound'])==sol['verification']['cost']==v['repair']['minimum_unit_locks']
st=init();lo=exact(ob,1,pack(st));hi=-exact(ob,-1,pack(st))
assert [str(lo),str(hi)]==v['quantify']['outer'];st[units.index(v['act']['top_unit'])]=-1
l,h=exact(ob,1,pack(st)),-exact(ob,-1,pack(st));assert [str(l),str(h)]==v['act']['outer']
re=e/'trajectory_replay.json';d=read(re);assert d['mismatches']==0 and d['count']>0
v['cross_stage_verification']=dict(input_sha256={p.name:sha(p) for p in [w.parent/'results/suite_b_vision/panels/canonical/inspec.npz',cf,df,re]},exact_certified_uniform_repair_cost=sol['verification']['cost'],active_engine_pre_observation=[str(lo),str(hi)],active_engine_post_observation=[str(l),str(h)],replayed_active_trajectories=d['count'],field_response='simulated')
(out/'demo_trace_output.json').write_text(json.dumps(v,indent=2))
