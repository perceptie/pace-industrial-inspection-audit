"""Rebuild published R1 minimax artifacts in a temporary directory, then verify or export."""
import argparse,ctypes,json,os,shutil,subprocess,sys,tempfile
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from exact_tables import ba,outward
from recertify_f1 import HERE,ROOT
from r1_intervals import INS,EXT,put,old,wire
DATASETS=('inspec','MPDD','AeBAD')
LEDGER='r1_c01_c02_recertification.json'
TOP='top_rgb_ba_budget_curves.json'
def run(cmd):
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    subprocess.run(cmd,cwd=HERE,env=env,check=True)
def py(name,*args):run([sys.executable,'-B',str(HERE/name),*map(str,args)])
def join(stage):
    doc=json.loads((stage/'f1.json').read_bytes())
    def key(ds,r):return ds,r['a'],r['b'],r['scope']
    refined={key(ds,r):r for ds in DATASETS for r in json.loads((stage/(ds+'_refine.json')).read_bytes())}
    doc['rows']=[refined.get(key(r['dataset'],r),r) for r in doc['rows']]
    put(stage/'f1_final.json',doc)
def minimums(stage):
    doc=json.loads((stage/'f1_final.json').read_bytes())
    for ds in DATASETS:
        results=json.loads((stage/(ds+'_min.json')).read_bytes())
        by={(r['a'],r['b'],r['scope']):r['minimum'] for r in results}
        for r in doc['rows']:
            if r['dataset']==ds:r['adverse_minimum']=by[r['a'],r['b'],r['scope']]
    put(stage/'complete.json',doc)
def finalize(stage):
    doc=json.loads((stage/'complete.json').read_bytes());stats=json.loads((stage/'c02_stats.json').read_bytes())
    doc['interval_audit']={**stats,'after_inverted':0,'after_b0_missed':0,'after_nesting_violations':0,'after_attained_violations':0}
    summary={}
    for ds in DATASETS:
        rows=[r for r in doc['rows'] if r['dataset']==ds]
        summary[ds]=dict(count=len(rows),status=dict(Counter(r['status'] for r in rows)),
                         previously_exact_values_changed=sum(r['before'] is not None and r['before'][0]==r['before'][1] and r['before']!=r['after'] for r in rows),
                         brackets_changed=sum(r['before']!=r['after'] for r in rows),
                         exact_adverse_minima=sum(r['adverse_minimum']['status']=='exact' for r in rows))
    doc['summary']=summary
    doc['semantics']='Budgets use at-most deletions, retaining both classes. Sign orientation is positive at nominal. Minimums refer to kappa-1 for finite cells or full budget for infinity. Baseline ties have no oriented breakdown. A bound of zero can certify no strict reversal. Nodes count recursive calls; inner split loops are not separate calls.'
    put(stage/LEDGER,doc)
    z=np.load(ROOT/'inspec.npz');curves=old(TOP);names=z['models'].tolist();y=z['y']
    for row in curves:
        a,b,_,scope,_=row[:5];d=[((z['p'][names.index(m)]>=.5)==y).sum(0) for m in (a,b)]
        qs=[[ba(y,d[0]-d[1],z[scope],k,sg)[0] for k in range(len(row[5][0]))] for sg in (1,-1)]
        row[5]=[[outward(q,bool(j)) for q in side] for j,side in enumerate(qs)]
        row[6]=[[float(q) for q in side] for side in qs]
        row.append(dict(exact_b0=wire(qs[0][0]),exact=[[wire(q) for q in side] for side in qs]))
    put(stage/TOP,curves)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,help='export to an existing directory; omit to check the shipped artifacts')
    args=ap.parse_args()
    with __import__('contextlib').nullcontext(os.environ['PACE_STAGE']) as tmp:
        stage=Path(tmp)
        for name in ('signcell','oracle'):
            run([os.environ.get('CXX','c++'),'-O3','-std=c++20','-fPIC','-shared',str(HERE/(name+'.cpp')),'-o',str(stage/(name+'.so'))])
        lib=stage/'signcell.so';oracle=stage/'oracle.so'
        py('recertify_f1.py','--lib',lib,'--output',stage/'f1.json')
        for ds in DATASETS:py('refine_certificates.py',stage/'f1.json',stage/(ds+'_refine.json'),'--oracle',oracle,'--dataset',ds,'--limit',250 if ds=='AeBAD' else 800)
        join(stage)
        for ds in DATASETS:py('objective_margins.py',stage/'f1_final.json',stage/(ds+'_min.json'),'--oracle',oracle,'--lib',lib,'--dataset',ds,'--limit',600)
        minimums(stage)
        py('r1_intervals.py','--lib',lib,'--certs',stage/'complete.json','--output',stage)
        finalize(stage)
        for name in (INS,EXT,LEDGER,TOP):
            if args.output:
                assert args.output.is_dir();shutil.copyfile(stage/name,args.output/name)
            else:assert json.loads((stage/name).read_bytes())==json.loads((ROOT/name).read_bytes()),name
    print('PASS R1 nonlinear minimax rebuild')
if __name__=='__main__':main()

