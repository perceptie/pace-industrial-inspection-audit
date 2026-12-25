import json,csv,sys,subprocess,copy,itertools,gzip
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
import pace_core as pc,pace_sql as sq
from pace_incremental import ClaimIndex
from delta import Delta
from fixtures import cases
from audit_studies import E,releases,stats,prepare
from metrics import theory
from contract import semantic
import baseline_flat,baseline_tabular,shape_claims
from pace_core import ROOT,P,U,X,digest
from compare_sql_reference import metric_projection
sys.path.insert(0,str(ROOT/'inputs/code/revision_20261014'))
from ablation_full_suite import run_mode
RES=ROOT/'results'
SYSTEMS={'Flat':baseline_flat.verdict,'Tabular-Deequ':baseline_tabular.verdict,'SHACL-2V':shape_claims.verdict}
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def csvout(path,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows([{k:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x for k,x in r.items()} for r in rr])
def group(rr):
    n=len(rr);allow=sum(r['gold']==P for r in rr);blocked=n-allow
    agree=sum(r['gold']==r['answer'] for r in rr);fa=sum(r['gold']!=P and r['answer']==P for r in rr);fb=sum(r['gold']==P and r['answer']!=P for r in rr)
    er=sum((r['gold']==U)!=(r['answer']==U) for r in rr)
    return dict(n=n,correct=agree,false_allow=fa,false_block=fb,epistemic_state_errors=er,gold_allowed=allow,gold_blocked=blocked,accuracy=agree/n,false_allow_rate=fa/blocked if blocked else None,false_block_rate=fb/allow if allow else None,epistemic_error_rate=er/n)
def projection(rr):
    return [dict(id=r['id'],support=r['support'],scores=r['scores'] if 'scores' in r else metric_projection(r.get('score'))) for r in rr]
def native(b,command='audit'):
    z=subprocess.run([ROOT/'pace_cpp',command],input=json.dumps(b,ensure_ascii=False)+'\n',capture_output=True,text=True,check=True)
    return json.loads(z.stdout)
def diff(b,before=None):
    py=pc.evaluate(b);sql=sq.evaluate(b);cpp=native(b);isnew='audit' in b
    if isnew:
        if before is None and b['digest']==digest(b['audit']):
            before=dict(b['audit'],rows=b['audit']['rows'][:-1])
        if before is not None:
            base=dict(b,audit=before,digest=digest(before));engine=Delta(base);after=b['audit']
            old={r['u']:r for r in before['rows']};changes=[r for r in after['rows'] if r!=old.get(r['u'])]
            adds=[[scope,u,g] for scope,pairs in after.get('crosswalk',{}).items() for u,g in pairs if (u,g) not in {tuple(z) for z in before.get('crosswalk',{}).get(scope,[])}]
            inc=engine.patch(copy.deepcopy(changes),{k:v for k,v in after.items() if k not in ('rows','crosswalk') and before.get(k)!=v},crosswalk_add=adds)
            cpp_inc=native(dict(before=base,patch=dict(rows=changes,crosswalk_add=adds)),'delta')
        else:
            engine=Delta(b);inc=engine.result();cpp_inc=native(dict(before=b,patch={}), 'delta')
        assert engine.report()==py, ('incremental report binding',b['claims'][0]['id'])
    else:
        cache=ClaimIndex(b,pc.evaluate);inc=cache.update(copy.deepcopy(b['evidence']))
    rr={'python':projection(py['claims']),'sql':projection(sql['claims']),'cpp':cpp,'incremental':projection(inc)}
    if isnew:rr['cpp_incremental']=cpp_inc
    semantics = {'python':[semantic(r) for r in py['claims']],
                 'sql':[semantic(r) for r in sql['claims']], 'incremental':[semantic(r) for r in inc]}
    assert semantics['python']==semantics['sql']==semantics['incremental'], (b['claims'][0]['id'],semantics)
    # Compare the historical seven scores to the native backend.
    for backend in ('python','sql','incremental'):
        for row in rr[backend]:
            if row['scores'] is not None:
                row['scores']={k:v for k,v in row['scores'].items() if k not in ('supplied_ba','supplied_auroc')}
    return rr,sq.replay(b,sql),py,semantics
def ablate(b,mode):
    if 'audit' in b:return pc.evaluate(b,mode)['claims'][0]['support']
    old={'scope':'no_scope','digest':'no_provenance','lineage':'no_lineage','mass':'no_scoring_mass_constraint','counterexample':'no_partial_crosswalk_counterexample'}
    if mode in old:return run_mode(b,old[mode])[0]['claims'][0]['support']
    r=pc.evaluate(b)['claims'][0]
    if mode=='classes':
        checks=[c for c in r['checks'] if c['applicable'] and c['id']!='scoring.classes'];ss=[c['status'] for c in checks]
        return X if 'FAIL' in ss else U if 'UNKNOWN' in ss or not ss else P
    return r['support']
def exhaustive():
    out=[]
    for m in [2,3,4,5,6,7,8,11,15,32]:
        for t in [0,1]:
            gaps=[]
            for n0,n1 in itertools.product(range(m+1),repeat=2):
                majority=lambda k:int(2*k>m or 2*k==m and t)
                maj=F(1-majority(n0)+majority(n1),2);soft=F(m-n0+n1,2*m);gaps.append((abs(maj-soft),n0,n1))
            gap,n0,n1=max(gaps);out.append(dict(m=m,tie=t,maximum=str(gap),formula=str(F(m-1,2*m)),negative_positive_votes=n0,positive_positive_votes=n1,combinations=len(gaps),residual=str(gap-F(m-1,2*m))))
    return out
def exp3():
    legacy=[]
    for p in [E/'revision_20261010/contract/fixtures.json',E/'revision_20261011/core/fixtures_v3.json']:legacy+=json.load(p.open())
    controlled=legacy+cases();results=[];raw=[];inv={};assert len(controlled)==160
    for c in controlled:
        b=c['bundle'];q=b['claims'][0];id=c['id'];gold=c['expected_support']
        print('case',id,flush=True)
        rr,replay,report,semantics=diff(b,c.get('before'));ans=rr['python'][0]
        output={name:fn(b,q) for name,fn in SYSTEMS.items()};output['PACE']=ans['support']
        for ab in ('scope','digest','lineage','mass','counterexample','drift','classes'):output['without_'+ab]=ablate(b,ab)
        results.extend(dict(case=id,gold=gold,system=name,answer=v) for name,v in output.items())
        rec=dict(id=id,profile=q['kind'],oracle=gold,bundle_sha256=digest(b),backends=rr,semantic_records=semantics,witness_replay=replay,systems=output,exact=all(v==rr['python'] for v in rr.values()),oracle_match=ans['support']==gold)
        if 'tamper' in c:
            altered=copy.deepcopy(report);altered['claims'][0]['id']+='rebound';rec['edited_report_rejected']=not pc.verify(b,altered)
        if 'gap' in c or 'inversion_model_' in id:
            terms=Counter((r['y'],tuple(sorted(Counter(r['scores']).items()))) for r in b['audit']['rows']);th=theory(terms,ans['scores'],tie=q.get('tie',0));rec['theory']=th
            if 'gap' in c:rec['attainment']=abs(F(th['majority_gap']))==F(c['gap'])
            if 'inversion_model_' in id:inv[id]=ans['scores']
        raw.append(rec)
    summary=[dict(system=s,**group([r for r in results if r['system']==s])) for s in sorted({r['system'] for r in results})]
    m0,m1=inv.values();inversion={k:(F(m0['unit_'+k])>F(m1['unit_'+k]) and F(m0['frame_'+k])<F(m1['frame_'+k])) for k in ('ba','auroc')}
    result=dict(cases=raw,summary=summary,sharp_bounds=exhaustive(),ranking_inversions=inversion)
    dump(RES/'exp3_ablations_160.json',result);csvout(RES/'exp3_summary.csv',summary)
    print('bad',[(r['id'],r['exact'],r['oracle_match']) for r in raw if not r['exact'] or not r['oracle_match']]);print('legacy/new',len(legacy),len(controlled)-len(legacy))
def exp1():
    gs,src=releases();table=[];raw=[];queries=[];systems=[]
    for name,rows in gs.items():
        b,gold=prepare(name,rows,src[name]);rr,replay,report,semantics=diff(b);rec=stats(name,rows);rec['source_hashes']=b['audit']['sources']
        if name=='InspecSafe-V1':
            av=E/'revision_20261010/metadata/modality_availability.csv'
            with av.open() as f:rec['sensor_header_coverage']=list(csv.DictReader(f))
        table.append(rec)
        for j,q in enumerate(b['claims']):
            outputs={s:fn(b,q) for s,fn in SYSTEMS.items()};outputs['PACE']=rr['python'][j]['support']
            test={s:v[j] for s,v in rr.items()};queries.append(dict(release=name,claim=q,oracle=gold[q['id']],systems=outputs,backends=test,semantic_records={s:v[j] for s,v in semantics.items()},witness_replay=replay,exact=all(v==rr['python'][j] for v in test.values())))
            systems.extend(dict(release=name,system=s,gold=gold[q['id']],answer=v) for s,v in outputs.items())
        print(name,len(rows),len(b['claims']),flush=True)
    for name in [*gs,'OVERALL']:
        for s in [*SYSTEMS,'PACE']:
            raw.append(dict(release=name,system=s,**group([r for r in systems if r['system']==s and (name=='OVERALL' or r['release']==name)])))
    dump(RES/'exp1_ecosystem_audit.json',dict(releases=table,claims=queries,systems=raw))
    csvout(RES/'exp1_summary.csv',[{**next((d for d in table if d['release']==r['release']),{}),**r} for r in raw])
if __name__=='__main__':(exp1 if sys.argv[1]=='1' else exp3)()

