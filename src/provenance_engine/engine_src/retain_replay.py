"""Reopen the retained ledger, execute its bound SQL, and check all claim digests."""
from copy import deepcopy
from collections import Counter
from unittest.mock import patch
import gzip, hashlib, json

from audit_studies import releases,prepare,E
from fixtures import cases
import adversarial
from contract import semantic
from pace_core import ROOT,evaluate,verify,digest
import pace_sql
from verify_suites import dump


def main():
    legacy=[]
    for path in (E/'revision_20261010/contract/fixtures.json',E/'revision_20261011/core/fixtures_v3.json'):
        legacy+=json.loads(path.read_text())
    datasets,sources=releases()
    bundles=[('controlled',c['id'],c['bundle']) for c in legacy+cases()]
    bundles += [('ecosystem',n,prepare(n,rr,sources[n])[0]) for n,rr in datasets.items()]
    bundles += [('adversarial',c['id'],c['bundle']) for c in adversarial.cases()]
    path=ROOT/'results/replay_witnesses.jsonl.gz'
    tmp=path.with_suffix('.pending')
    with tmp.open('wb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:
        for suite,name,b in bundles:
            rec=dict(suite=suite,name=name,bundle=b,python=evaluate(b),sql=pace_sql.evaluate(b))
            f.write((json.dumps(rec,separators=(',',':'),ensure_ascii=False)+'\n').encode())
    ledger=[];samples={}
    with gzip.open(tmp,'rt') as f,patch.object(pace_sql,'evaluate',side_effect=AssertionError('recomputed report')),patch.object(pace_sql.legacy,'evaluate',side_effect=AssertionError('recomputed legacy report')):
        for rec in map(json.loads,f):
            b,sql,py=rec['bundle'],rec['sql'],rec['python']
            new='audit' in b
            rows=[semantic(r) for r in py['claims']]
            assert py['report_sha256']==digest({k:v for k,v in py.items() if k!='report_sha256'})
            executed=Counter()
            def observe(tag):
                executed[tag]+=1
            valid=pace_sql.replay(b,sql,observe)
            statements=sum(len(r['witness' if new else 'checks']) for r in sql['claims'])
            assert valid and sum(executed.values())==statements>0,(rec['name'],executed,statements)
            assert digest(rows)==sql['semantic_sha256'] and rows==[semantic(r) for r in sql['claims']],rec['name']
            forged = deepcopy(sql)
            claim = forged['claims'][0]
            first = claim['witness'][0] if new else claim['checks'][0]['replay']
            first['result_sha256'] = '0'*64
            del forged['report_sha256']
            forged['report_sha256'] = digest(forged)
            attempted = []
            rejected = not pace_sql.replay(b, forged, attempted.append)
            assert rejected and attempted, ('re-sealed SQL result tamper', rec['name'])
            ledger.append(dict(suite=rec['suite'],id=rec['name'],schema='audit' if new else 'legacy',
                               bundle_sha256=digest(b),python_report_sha256=digest(py),sql_report_sha256=digest(sql),
                               semantic_sha256=digest(rows),claims_matched=len(rows),sql_replay=valid,
                               executed_statements=statements,tamper_rejected=rejected))
            if rec['name'] in ('majority_m3_tie1','unit_ba_equal_unit_mass','W3b'):
                samples[rec['name']]=rec
    manifest=dict(records=ledger,ledger_sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
                  replay_statements=sum(r['executed_statements'] for r in ledger))
    rec=samples['majority_m3_tie1'];q=rec['bundle'];py=rec['python'];sql=rec['sql'];checks={}
    for kind in ('evidence_value','policy_threshold','target_scope','source_identity','membership','score','sql_query_witness','report_seal'):
        b=deepcopy(q);r=deepcopy(py);s=deepcopy(sql)
        if kind=='evidence_value':b['audit']['rows'][0]['scores'][0]=99
        elif kind=='policy_threshold':b['claims'][0]['threshold']=99
        elif kind=='target_scope':b['claims'][0]['target']='test'
        elif kind=='source_identity':b['audit']['sources']={'source':'relabelled'}
        elif kind=='membership':b['audit']['rows'].pop()
        elif kind=='score':r['claims'][0]['scores']['frame_ba']='1/999'
        elif kind=='sql_query_witness':s['claims'][0]['witness'][-1]['result_sha256']='0'*64
        else:r['report_sha256']='0'*64
        checks[kind]=not (pace_sql.replay(b,s) if kind=='sql_query_witness' else verify(b,r))
    for name in ('W3b','unit_ba_equal_unit_mass'):
        rec=samples[name]
        for mutation in ('wrong_select','wrong_rows','wrong_action','wrong_snapshot'):
            b=deepcopy(rec['bundle']);s=deepcopy(rec['sql'])
            new='audit' in b
            row=s['claims'][0]
            w=row['witness'][0] if new else row['checks'][0]['replay']
            if mutation=='wrong_select':w['sql']='SELECT 123456'
            elif mutation=='wrong_rows':w['result_sha256']='0'*64
            elif mutation=='wrong_snapshot':b['claims'][0]['scope']='other'
            else:row['action']='BLOCKED' if row['action']!='BLOCKED' else 'ALLOWED'
            s.pop('report_sha256');s['report_sha256']=digest(s)
            checks[name+'_'+mutation]=not pace_sql.replay(b,s)
    approved=samples['W3b'];b=deepcopy(approved['bundle']);b['approvals']=[]
    checks['changed_approval_policy']=not pace_sql.replay(b,approved['sql']) and not verify(b,approved['python'])
    assert all(checks.values()),checks
    manifest['tamper_challenges']=checks
    manifest['claims_matched'] = sum(r['claims_matched'] for r in ledger)
    manifest['bundle_tamper_rejections'] = sum(r['tamper_rejected'] for r in ledger)
    manifest['total_tamper_rejections'] = manifest['bundle_tamper_rejections'] + sum(checks.values())
    tmp.replace(path)
    dump(ROOT/'results/replay_manifest.json',manifest)
    print('replayed',len(ledger),'bundles;',manifest['replay_statements'],'saved statements')
if __name__=='__main__':main()
