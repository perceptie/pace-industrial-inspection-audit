"""Fresh native enclosure checks against the independent rational F1 optimizer and saved trajectories."""
import argparse
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE.parents[2]
ARCHIVE=SOURCE.parent/'r2_active_f1_recert.json'


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def replay(traces):
    from common import eng,hard,init,models,pairs,y,sus
    from support import linear
    from r1_global import minimum
    from recertify_f1 import gap
    import numpy as np
    state=init(); rows=[]
    for a,b in pairs:
        values,masks,_=eng[a,b,'F1'].solve(state)
        for side,(i,j) in enumerate(((a,b),(b,a))):
            sg=1-2*side
            q,w,_=minimum(y,hard[i],hard[j],~sus)
            world=np.flatnonzero(masks[side])
            assert np.all(sus[world]) and gap(y,hard[i].astype(int),hard[j].astype(int),world)==q
            f=float(values[side])
            assert sg*Fraction.from_float(f)<=q,(a,b,side,f,q)
            rows.append(dict(a=models[a],b=models[b],side=['lower','upper'][side],
                             endpoint_hex=f.hex(),exact=str(sg*q),deleted=world.tolist(),
                             reference_mask_identical=w==world.tolist()))
    assert len(rows)==68 and all(r["reference_mask_identical"] for r in rows)
    result=dict(initial=rows,inward_violations=0,global_value_matches=len(rows))
    # Compare base and both child extrema on all active metrics with a separately
    # enumerated rational world family. Leave four real S3 units unresolved.
    st=state.copy();ids=np.flatnonzero(sus)
    st[ids]=np.where(np.arange(len(ids))%3==0,-1,1)
    free=ids[[0,30,121,-1]];st[free]=0; linear_checks=0
    from itertools import product
    for a,b in pairs:
        for metric in ('BA','Brier','F1'):
            o=(a,b,metric);bounds,_,children=eng[o].solve(st,True)
            v,d=linear(o) if metric!='F1' else (None,None)
            cases=[]
            for choice in product((0,1),repeat=len(free)):
                keep=st==1;keep[free]=choice
                if metric=='F1':q=gap(y,hard[a].astype(int),hard[b].astype(int),np.flatnonzero(~keep))
                elif metric=='Brier':q=Fraction(int(v[keep].sum()),d*int(keep.sum()))
                else:q=sum(Fraction(int(v[keep&(y==c)].sum()),2*d*int((keep&(y==c)).sum())) for c in (0,1))
                cases.append((choice,q))
            def check(interval,qs):
                lo,hi=map(Fraction.from_float,interval)
                assert lo<=min(qs)<=max(qs)<=hi,(o,interval,qs)
                # Directed conversion only widens a few ulps of the original score.
                assert float(min(qs)-lo)<1e-14 and float(hi-max(qs))<1e-14
            check(bounds,[q for _,q in cases]);linear_checks+=2
            for ix,unit in enumerate(free):
                for action in range(2):
                    check(children[action,:,unit],[q for c,q in cases if c[ix]==1-action]);linear_checks+=2
    result['enumerated_parent_child_endpoints']=linear_checks
    if traces:
        from part_a import one,policies
        with gzip.open(SOURCE.parent/'part_a_eps_active_certification.json.gz','rt') as f:
            reference=json.load(f)['runs']
        records=[]
        for reg,pi in [('G3',0),('G3',1),('G1',0),('G2',1),('G4',0)]:
            actual=json.loads(json.dumps(one(reg,0,pi,2,.01)))
            expected=next(r.copy() for r in reference if (r['regime'],r['seed'],r['policy'],r['objective'],r['eps'])==(reg,0,policies[pi],'joint',.01))
            actual.pop('latency_ms');expected.pop('latency_ms')
            differences=[key for key in sorted(actual.keys()|expected.keys()) if actual.get(key)!=expected.get(key)]
            assert not differences,(reg,pi,differences)
            records.append(dict(regime=reg,seed=0,policy=policies[pi],objective='joint',eps=.01,
                                states=len(actual['audits'])+1,stops=actual['events'],
                                false=actual['false'],pair_state_checks=actual['pair_state_checks'],top_state_checks=actual['top_state_checks'],
                                compared_fields=sorted(actual),changed_fields=differences,
                                saved_sha256=digest(expected),replay_sha256=digest(actual)))
        result['trajectories']=records
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--traces',action='store_true')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        for file in ('common.py','support.py','part_a.py'):shutil.copy(SOURCE/file,d)
        subprocess.run([os.getenv('CXX','c++'),'-O3','-std=c++20','-shared','-fPIC',str(SOURCE/'active.cpp'),'-o',str(d/'engine.so')],check=True)
        os.environ['PACE_V2_ROOT']=str(ROOT)
        sys.path.insert(0,str(d))
        sys.path.append(str(ROOT/'v2_calculus/margin_repair/study4'))
        result=replay(args.traces or args.write)
    if args.write:ARCHIVE.write_text(json.dumps(result,separators=(',',':')))
    else:
        archive=json.loads(ARCHIVE.read_bytes())
        assert all(value==archive[k] for k,value in result.items())
    print('PASS R2 active: 68/68 exact F1 extrema, 0 inward endpoints;',
          result['enumerated_parent_child_endpoints'],'enumerated conditional endpoints;',
          len(result.get('trajectories',[])),'whole trajectory comparisons',flush=True)
