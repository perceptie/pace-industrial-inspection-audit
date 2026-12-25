"""Round 1 assertions and historical trial provenance, separate from current timings."""
from collections import Counter
import hashlib
import json
import os
import platform
import sqlite3
import sys

from adversarial import verify, incremental_closure, incremental_drift, incremental_dual_failure, boundary_checks
from contract import FIELDS
from pace_core import ROOT,digest

PRESERVED = {
    'exp4_scalability.json':'c3fdbee8d5f09f1e793aad8f2898642da5ac59402a9eec0eb8499a6e51c7b829',
    'exp4_summary.csv':'0654fefb8fb7cb0a0b6122d4dcfbbf4a80cd8ae0d6318f995c3267abbd4b6598',
    'exp5_incremental.json':'416b495aae058caceb3b0fb3db3c894ed51a24ed391a6bc83565fb4c510d9208',
    'exp5_summary.csv':'98b18ce691c6ac3aa68a10c3d514383548e202dd077a71bcd94de2d1a2064cbd',
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def historical_build(backend,base):
    if backend=='cpp':return sha(ROOT/'pace_cpp')
    files={'sql':['pace_sql.py','pace_core.py','metrics.py'],'python':['pace_core.py','pace_incremental.py','metrics.py'],
           'shacl':['baseline_shacl.py']}[backend]
    return hashlib.sha256(''.join(base['source_sha256']['src/'+f] for f in files).encode()).hexdigest()

def report(a,c,replay,base,check):
    results=verify()
    w_cases=[r for r in results if r['id'].startswith('W')]
    r2_cases=[r for r in results if r['id'].startswith('R2-')]
    r3_cases=[r for r in results if r['id'].startswith('R3-')]
    r4_cases=[r for r in results if r['id'].startswith('R4-')]
    assert len(w_cases)==13 and sum(r['claims'] for r in w_cases)==18
    assert len(r2_cases)==7 and sum(r['claims'] for r in r2_cases)==7
    assert len(r3_cases)==5 and sum(r['claims'] for r in r3_cases)==5
    assert len(r4_cases)==1 and r4_cases[0]['id']=='R4-dual-failure' and r4_cases[0]['claims']==1
    dual_steps=incremental_dual_failure()
    check('r4_resident_dual_failure',(s['six_field_parity'] and s['sql_replay'] for s in dual_steps))
    drift_steps=incremental_drift()
    check('r3_incremental_drift',(s['six_field_parity'] and s['sql_replay'] for s in drift_steps))
    steps=incremental_closure()
    check('r2_incremental_closure',(s['six_field_parity'] and s['sql_replay'] for s in steps))
    boundaries=boundary_checks()
    check('r2_additional_boundary_cases',boundaries.values())
    ablations={r['system'][8:]:r['correct'] for r in c['summary'] if r['system'].startswith('without_')}
    expected={'scope':147,'digest':151,'lineage':149,'mass':156,'counterexample':153,'drift':153,'classes':154}
    assert set(ablations)==set(expected)
    check('historical_seven_ablation_counts',(ablations[k]==v for k,v in expected.items()))
    def compare(row):
        r,s=row['python'],row['sql']
        return set(r)==set(FIELDS) and digest(r)==digest(s)
    check('ecosystem_full_python_sql_contract',(compare(q['semantic_records']) for q in a['claims']))
    controlled=[]
    for row in c['cases']:
        records=row['semantic_records']
        assert len(records['python'])==len(records['sql'])==1
        controlled.append({k:v[0] for k,v in records.items()})
    check('controlled_full_python_sql_contract',(compare(r) for r in controlled))
    check('ecosystem_full_incremental_contract',(r['semantic_records']['incremental']==r['semantic_records']['python'] for r in a['claims']))
    check('controlled_full_incremental_contract',(r['incremental']==r['python'] for r in controlled))
    current=[[q['release'],q['claim']['id'],q['systems']['PACE']] for q in a['claims']]
    assert len(current)==len(base['ecosystem'])==164
    check('ecosystem_original_support',(r==s for r,s in zip(current,base['ecosystem'])))
    current=[[q['id'],q['backends']['python'][0]['support']] for q in c['cases']]
    assert len(current)==len(base['controlled'])==160
    check('controlled_original_support',(r==s for r,s in zip(current,base['controlled'])))
    check('semantic_sql_replay_in_suites',(q['witness_replay'] for q in a['claims']+c['cases']))
    check('round1_adversarial_cases',(q['sql_replay'] for q in w_cases))
    check('round2_adversarial_cases',(q['sql_replay'] for q in r2_cases))
    check('round3_adversarial_cases',(q['sql_replay'] for q in r3_cases))
    check('round4_adversarial_cases',(q['sql_replay'] for q in r4_cases))
    check('historical_artifacts_intact',(sha(ROOT/'results'/n)==base['hashes'][n]==v for n,v in PRESERVED.items()))
    records=replay['records']
    original_w=[[r['id'],r['bundle_sha256'],r['semantic_sha256']] for r in records
                if r['suite']=='adversarial' and r['id'].startswith('W')]
    # Digest of the 13 ordered W1-W4 fixture identities and six-field outputs from the R1 ledger.
    check('round1_adversarial_identity_and_contract',
          [digest(original_w)=='5aaf3d873ee823b453535da059f8228c9f5b4bdb9bdb9d924ecb661e94d2d851'])
    originals=[[q['suite'],q['id'],q['bundle_sha256']] for q in records if q['suite']!='adversarial']
    prior=[[r['suite'],r['id'],r['bundle_sha256'],r['semantic_sha256']] for r in records
           if not (r['suite']=='adversarial' and r['id'].startswith(('R3-', 'R4-')))]
    # Ordered 189 bundle identities and all 349 six-field verdicts from the R2 ledger.
    check('round2_ledger_identity_and_contract',
          [len(prior)==189 and digest(prior)=='f5bd8f2e67bc7694026fc37ec74d0c6e3f6232c4dc3526ed94c3ddbb1e874845'])
    previous=[[r['suite'],r['id'],r['bundle_sha256'],r['semantic_sha256']] for r in records
              if r['id']!='R4-dual-failure' or r['suite']!='adversarial']
    check('prior_194_bundle_identities_and_contracts',
          [len(previous)==194 and digest(previous)=='9da52c82f82c95c1867bc2b381b2d1b7542995bb69695fa6a7691fb55ca343da'])
    assert len(originals)==len(base['bundles'])==169
    check('original_bound_bundle_identities',(r==s for r,s in zip(originals,base['bundles'])))
    extra=[r for r in records if r['suite']=='adversarial']
    assert len(extra)==len(results) and {r['id'] for r in extra}=={r['id'] for r in results}
    check('adversarial_saved_digest_parity',(r['semantic_sha256']==next(x['semantic_sha256'] for x in results if x['id']==r['id']) for r in extra))
    check('all_saved_sql_executions',(q['sql_replay'] and q['executed_statements']>0 for q in records))
    check('all_saved_bundle_tamper_rejections',(r['tamper_rejected'] for r in records))
    assert replay['claims_matched']==sum(r['claims_matched'] for r in records)==164+160+18+7+5+1
    assert len(records)==195 and len(replay['tamper_challenges'])==17
    assert replay['total_tamper_rejections']==len(records)+len(replay['tamper_challenges'])
    env={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}
    assert set(env.values())=={'1'} and len(os.sched_getaffinity(0))==1 and os.nice(0)>=10
    def actions(rows):
        n=Counter(r['action'] for r in rows);return {k:n[k] for k in ('ALLOWED','BLOCKED','RECLASSIFY')}
    return dict(host=platform.node(),python=sys.version,sqlite=sqlite3.sqlite_version,
                runtime=dict(threads=env,logical_cpus=sorted(os.sched_getaffinity(0)),nice=os.nice(0),
                             dont_write_bytecode=sys.dont_write_bytecode),
                contract_fields=FIELDS,original_support_preserved=dict(ecosystem=164,controlled=160),
                seven_ablation_modes=ablations, r2_additional_boundary_cases=boundaries,
                actions=dict(ecosystem=actions(q['semantic_records']['python'] for q in a['claims']),
                             controlled=actions(r['python'] for r in controlled),
                             adversarial_originals=actions(r['contract'] for r in results)),
                adversarial=results,adversarial_claims=sum(r['claims'] for r in results),
                r2_incremental_closure=steps, round1=dict(bundles=len(w_cases),claims=18),
                round2=dict(bundles=len(r2_cases),claims=7),
                round3=dict(bundles=len(r3_cases),claims=5),
                r3_incremental_drift=drift_steps,
                round4=dict(bundles=len(r4_cases),claims=1),
                r4_incremental_dual_failure=dual_steps,
                family_witness_sha256={family:digest({r['id']:r['contract']['canonical_witness'] for r in results if r['id'].startswith(family)}) for family in ('W1','W2','W3','W4')},
                replay=dict(bundles=len(records),legacy=sum(r['schema']=='legacy' for r in records),
                            original_audit=sum(r['schema']=='audit' and r['suite']!='adversarial' for r in records),
                            adversarial=len(extra),executed_statements=replay['replay_statements'],
                            claims_matched=replay['claims_matched'],tamper_rejections=replay['total_tamper_rejections'],
                            bundle_tamper_rejections=replay['bundle_tamper_rejections'],
                            named_tamper_rejections=sum(replay['tamper_challenges'].values()),
                            ledger_sha256=replay['ledger_sha256']),
                unchanged_historical_artifacts=PRESERVED,historical_builds={b:historical_build(b,base) for b in ('python','sql','cpp','shacl')},
                original_result_hashes=base['hashes'],
                source_sha256={p.name:sha(p) for p in sorted((ROOT/'src').glob('*.py'))})
