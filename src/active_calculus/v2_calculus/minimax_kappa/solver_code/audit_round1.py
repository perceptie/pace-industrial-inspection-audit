"""Independent row-by-row validation of outward endpoints, nesting and concrete worlds."""
import json,os,subprocess,tempfile
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from recertify_f1 import HERE,ROOT,gap,regression,library
from exact_tables import hasse,ba
from r1_intervals import INS,EXT,Pair,model,quot

from r2_auroc_certs import verified as verified_auroc

def audit_auroc_cell(a,b,scope,cell):
    proof=verified_auroc()[a,b,scope]
    if (cell['kappa'],cell['status'])!=(proof['kappa'],proof['status']):
        raise ValueError(f"AUROC mismatch {a} versus {b} {scope}: {cell['kappa']} != {proof['kappa']}")

def counterexample():
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'signcell.so'
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2','-shared','-fPIC',str(HERE/'signcell.cpp'),'-o',str(so)],check=True)
        return regression(library(so))

def checks(full=True):
    ledger=json.loads((ROOT/'r1_c01_c02_recertification.json').read_bytes())
    cert={(r['dataset'],r['a'],r['b'],r['scope']):r for r in ledger['rows']}
    count=Counter();pairzero=Counter();rows=0
    for ds,data in [('inspec',json.loads((ROOT/INS).read_bytes())),*json.loads((ROOT/EXT).read_bytes())['datasets'].items()]:
        z=np.load(ROOT/(ds+'.npz'));y=z['y'].astype(int);models={k:model(p,y) for k,p in zip(z['models'],z['p'])}
        if ds=='inspec':assert hasse(z)==data['dominance']['S1']['BA']['rgb_complete']
        for r in list(data['single_models'].values())+data['pairs']:
            a,b=r['a'],r['b'];pair=Pair(y,models[a],models[b] if b else None)
            for kind in ('exclusion','merge','missing'):
                for scope,tab in r[kind].items():
                    cache={}
                    for name,value in tab.items():
                        seedwise=name=='F1_by_seed';m='F1' if seedwise else name
                        seq=value if seedwise else [value]
                        for j,cell in enumerate(seq):
                            hh,zz=(pair.h[j:j+1],pair.z[j:j+1]) if seedwise else (pair.h,pair.z)
                            nom=gap(y,hh,zz) if seedwise else pair.nom[m]
                            if kind=='exclusion' and b and not seedwise:
                                pairzero[ds]+=1
                                if ds=='inspec' and m=='AUROC':audit_auroc_cell(a,b,scope,cell)
                                if m=='F1':
                                    c=cert[ds,a,b,scope];count[ds]+=1
                                    assert Q(c['exact_nominal'])==nom and c['after']==cell['kappa'] and c['status']==cell['status']
                                    adverse=c['adverse_minimum']
                                    if adverse['status']=='exact':
                                        w=adverse['deleted'];assert len(w)==len(set(w))<=adverse['budget'] and z[scope][w].all()
                                        assert Q(adverse['exact_minimum'])==gap(y,hh,zz,w)*(1 if nom>0 else -1)
                                    if c['status']=='exact_finite':
                                        w=c['witness_deleted'];v=gap(y,hh,zz,w)*(1 if nom>0 else -1)
                                        assert len(w)==len(set(w))==c['after'][1] and z[scope][w].all() and v==Q(c['exact_witness_margin'])<0
                            prev=None
                            for k0 in sorted(cell['budgets'],key=int):
                                k=int(k0);rec=cell['budgets'][k0];l,u=map(Q,rec['outer']);v,t=map(Q,rec['attained_exact']);rows+=1
                                assert l<=v<=t<=u and rec['outer'][0]<=rec['attained'][0]<=rec['attained'][1]<=rec['outer'][1]
                                assert rec['attained']==[float(v),float(t)] and l<=u
                                if prev:assert l<=prev[0]<=prev[1]<=u
                                prev=l,u
                                if k==0:assert l<=Q(rec['exact_b0'])==nom==v==t<=u
                                if not full:continue
                                for key,q in zip(rec['worlds'],(v,t)):
                                    ww=[] if key=='nominal' else data['r1_worlds'][key]
                                    if not ww:actual=nom
                                    elif kind=='merge':
                                        assert len(ww)==len(set(ww))<=k
                                        if key not in cache:cache[key]=pair.weighted([data['graph_components'][scope][i] for i in ww])
                                        actual=cache[key][m]
                                    elif kind=='missing':
                                        i,n,ok=ww;assert min(i,n)>=0 and i+n<=k and (scope!='all_normal' or i==0) and ok in (0,1)
                                        if key not in cache:cache[key]=pair.added(i,n,ok)
                                        actual=cache[key][m]
                                    else:
                                        assert len(ww)==len(set(ww))<=k and z[scope][ww].all()
                                        keep=np.ones(len(y),bool);keep[ww]=False;cc=[keep&(y==c) for c in (0,1)];assert all(t.any() for t in cc)
                                        if m=='BA':actual=sum(quot(pair.d[mask].sum(),10*mask.sum()) for mask in cc)
                                        elif m=='Brier':actual=Q(sum(pair.loss[i] for i in np.flatnonzero(keep)),5*pair.den*int(keep.sum()))
                                        elif m=='F1':actual=gap(y,hh,zz,ww)
                                        else:actual=quot(pair.K[np.ix_(keep[y==1],keep[y==0])].sum(),10*cc[0].sum()*cc[1].sum())
                                    assert q==actual,(ds,kind,scope,a,b,m,k,key,q,actual)
    assert count=={'inspec':172,'MPDD':30,'AeBAD':30} and pairzero=={'inspec':688,'MPDD':90,'AeBAD':90}
    assert rows==ledger['interval_audit']['rows']
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mutate-auroc',action='store_true')
    args=parser.parse_args()
    if args.mutate_auroc:
        first=json.loads((ROOT/INS).read_bytes())['pairs'][0]
        cell=first['exclusion']['S3']['AUROC']
        assert cell['kappa']==[43,43]
        cell['kappa']=[0,0]
        audit_auroc_cell(first['a'],first['b'],'S3',cell)
    else:
        print('PASS',checks(),'rows')
