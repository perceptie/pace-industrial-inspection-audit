import json,gzip,itertools
from pathlib import Path
import numpy as np
from prepare import read
from solvers import f1curve
def dump(f,z):f.write(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
def enrich(ds,obj):
    u,y,m,ss=read(ds);data={(v['a'],v['b']):v for v in list(obj['single_models'].values())+obj['pairs']}
    from precise import tables
    exact=tables(ds,obj)
    count=0
    with gzip.open(ds+'_budget_curves.jsonl.gz','rt') as fin,gzip.open(ds+'_certified_curves.jsonl.gz','wt',compresslevel=4) as fout:
        def emit(a,b,kind,sc,met,outer,inner):
            nonlocal count
            r=data[a,b][kind][sc][met];B=len(outer[0])-1
            for budget,point in r['budgets'].items():
                i=int(budget);l,h=point['outer'];v,w=point['attained']
                outer[0,i]=max(outer[0,i],l);outer[1,i]=min(outer[1,i],h)
                inner[0,i]=min(inner[0,i],v);inner[1,i]=max(inner[1,i],w)
            if r.get('kappa') is not None:
                lo,hi=r['kappa'];stop=B+1 if lo is None else lo
                if r['baseline']>0:outer[0,:stop]=np.maximum(outer[0,:stop],-1e-12)
                if r['baseline']<0:outer[1,:stop]=np.minimum(outer[1,:stop],1e-12)
            outer[0]=np.maximum.accumulate(outer[0,::-1])[::-1];outer[1]=np.minimum.accumulate(outer[1,::-1])[::-1]
            inner[0]=np.minimum.accumulate(inner[0]);inner[1]=np.maximum.accumulate(inner[1])
            assert np.max(outer[0]-inner[0])<2e-10 and np.max(inner[1]-outer[1])<2e-10,(a,b,kind,sc,met)
            assert np.all(outer[0]<=outer[1]+2e-10) and np.all(inner[0]<=inner[1]+2e-10)
            dump(fout,[a,b,kind,sc,met,outer.tolist(),None if np.array_equal(outer,inner) else inner.tolist()]);count+=1
        for line in fin:
            a,b,kind,sc,metric,o,i=json.loads(line);outer=np.asarray(o);inner=np.array(o if i is None else i)
            if kind=='exclusion' and metric in ('BA','Brier'):outer=exact[a,b,sc,metric].copy();inner=outer.copy()
            emit(a,b,kind,sc,metric,outer,inner)
        for (a,b),r in data.items():
            A=(m[a]>=.5).astype(int);C=(m[b]>=.5).astype(int) if b else np.zeros_like(A)
            for sc,s in ss.items():
                for i,(x,z) in enumerate(zip(A,C)):
                    v=f1curve(y,x,z,s);dump(fout,[a,b,'exclusion',sc,'F1_seed_'+str(42+i),v.tolist(),None]);count+=1
                    ref=r['exclusion'][sc]['F1_by_seed'][i]
                    for k,point in ref['budgets'].items():assert np.max(np.abs(v[:,int(k)]-point['outer']))<2e-10
            for sc,v in r['merge'].items():
                for metric in ('F1','AUROC'):
                    vv=v[metric];B=max(map(int,vv['budgets']))
                    outer=np.repeat(np.array([[-1.],[1.]]),B+1,1);inner=np.full((2,B+1),vv['baseline'])
                    emit(a,b,'merge',sc,metric,outer,inner)
    return count
if __name__=='__main__':
    d=json.load(open('exp_inspecsafe_kappa_landscape.json'));iad=json.load(open('exp_mpdd_aebad_kappa.json'))['datasets']
    ref=json.load(open('../forensics_distortion/exp_b_multimetric_distortion.json'))['five_seed_means']['official']
    maxerr=max(abs(ref[a]['unit_mean'][k]-v) for a,vals in d['baseline'].items() for k,v in vals.items());assert maxerr<1e-12
    counts={ds:enrich(ds,x) for ds,x in [('inspec',d),*iad.items()]}
    Path('curve_validation.json').write_text(json.dumps(dict(records=counts,probe1_baseline_max_abs_diff=maxerr)))

