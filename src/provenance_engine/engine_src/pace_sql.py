"""SQLite recursive-CTE and exact-rational scoring backend. Returned witnesses are reproducible queries."""
import sqlite3
from contextlib import closing
from fractions import Fraction as F

from pace_core import ROOT, P, U, X, digest
import sql_evidence_reference as legacy
from contract import semantic, legacy_semantic, rational
from sql_contract import AUTH, snapshot, bind_claim, plan, scores_from_bins


def sealed(report, rows):
    report['semantic_sha256'] = digest(rows)
    report['report_sha256'] = digest(report)
    return report


def claim_run(db, q, a, bound, saved=None, on_execute=None):
    bind_claim(db, q)
    issues, scores, records = [], None, []
    ready = False
    for tag, template, args in plan(q, a, bound):
        if tag not in ('issues','score_ready') and not ready:
            continue
        if saved is None:
            sql, params = template, args
        else:
            entry = saved[len(records)]
            sql, params = entry['sql'], entry['parameters']
            if (tag,template,args) != (entry['type'],sql,params):
                raise ValueError('saved query binding')
        result = [list(row) for row in db.execute(sql,params)]
        if on_execute is not None:
            on_execute(tag)
        record = dict(type=tag, sql=sql, parameters=params, result_sha256=digest(result))
        if saved is not None and record != entry:
            raise ValueError('saved result digest')
        records.append(record)
        if tag == 'issues':
            issues.extend(result)
        elif tag == 'score_ready':
            ready = bool(result[0][0])
            if ready: scores = {}
        else:
            scores.update(scores_from_bins(tag,result,rational(q.get('threshold',4))))
    if saved is not None and len(saved) != len(records):
        raise ValueError('saved statement count')
    # Issue rows are (failure=0 or unknown=1, obligation, witness_key, detail).
    winner = min(issues, default=None)
    return dict(id=q['id'],claim_id=q['id'],support=(X if winner[0]==0 else U) if winner else P,
                canonical_witness=winner[1:] if winner else None,scores=scores,witness=records)


def run_audit(b, saved=None, on_execute=None):
    actual = digest(b['audit'])
    with closing(snapshot(b,actual)) as db:
        rows = []
        for i,q in enumerate(b['claims']):
            previous = None if saved is None else saved[i]['witness'][:-1]
            r = claim_run(db,q,b['audit'],b.get('digest')==actual,previous,on_execute)
            db.execute('insert into verdict values(?,?)',(q['id'],r['support']))
            rows.append(r)
        for i,r in enumerate(rows):
            sql,args = AUTH,[r['id']]
            if saved is not None:
                entry = saved[i]['witness'][-1]
                if (sql,args)!= (entry['sql'],entry['parameters']):
                    raise ValueError('saved authorization binding')
                sql,args = entry['sql'],entry['parameters']
            result = [list(row) for row in db.execute(sql,args)]
            if on_execute is not None:
                on_execute('authorization')
            r['action'],r['selected_alternative'] = result[0]
            r['witness'].append(dict(type='authorization',sql=sql,parameters=args,result_sha256=digest(result)))
    return sealed(dict(bundle_sha256=digest(b),claims=rows),[semantic(r) for r in rows])


def evaluate(b):
    if 'audit' in b:
        return run_audit(b)
    report = legacy.evaluate(b)
    qs = {q['id']:q for q in b['claims']}
    for r in report['claims']:
        r.update(legacy_semantic(qs[r['id']],r))
    return sealed(report,[semantic(r) for r in report['claims']])


class SavedLegacyReference(legacy.Reference):
    """Use the legacy planner for statement/binding validation, executing the retained SELECT."""
    def __init__(self, b, report, on_execute):
        super().__init__(b,version=report.get('rule_semantics','v0.3'))
        self.saved = {r['id']:r['checks'] for r in report['claims']}
        self.on_execute = on_execute

    def query(self, check_id, sql, parameters=(), refs=()):
        check = self.saved[self.claim['id']][len(self.checks)]
        w = check['replay']
        if (check_id != check['id'] or sql != w['sql'] or list(parameters) != w['parameters']
                or digest(self.claim) != w['claim_sha256'] or digest(self.snapshot) != w['snapshot_sha256']
                or digest(self.tasks.get(self.claim.get('task_id'))) != w['task_sha256']):
            raise ValueError('legacy saved statement or claim binding')
        evidence = []
        for eid in sorted(set(refs)):
            if eid in self.evidence:
                obj = self.evidence[eid]
                evidence.append(dict(id=eid,scope=obj.get('scope'),snapshot_id=obj.get('snapshot_id'),
                                     payload_sha256=obj.get('payload_sha256'),record_sha256=digest(obj)))
        if evidence != w['evidence']:
            raise ValueError('legacy evidence binding')
        rows = [dict(r) for r in self.db.execute(w['sql'],w['parameters'])]
        if self.on_execute is not None:
            self.on_execute(check_id)
        if not rows or rows != check['rows'] or digest(rows) != w['result_sha256']:
            raise ValueError('legacy saved result digest')
        self.db.executemany('insert into verdict values(?,?,?)',
                            [(self.claim['id'],check_id,row['status']) for row in rows])
        self.checks.append(check)
        return rows


def replay_legacy(b, report, on_execute=None):
    ref = SavedLegacyReference(b,report,on_execute)
    try:
        reconstructed = ref.run()
    finally:
        ref.db.close()
    if 'semantic_sha256' in report:
        qs = {q['id']:q for q in b['claims']}
        for row in reconstructed['claims']:
            row.update(legacy_semantic(qs[row['id']],row))
        sealed(reconstructed,[semantic(r) for r in reconstructed['claims']])
    return reconstructed == report


def query(q, a):
    """Compatibility entry point for a single audit claim."""
    bundle = dict(audit=a,claims=[q],digest=digest(a))
    row = evaluate(bundle)['claims'][0]
    return row['support'],row['scores'],row['witness']


def replay(b, report, on_execute=None):
    try:
        if digest(b)!=report['bundle_sha256']:
            return False
        if 'report_sha256' in report and report['report_sha256'] != digest({k:v for k,v in report.items() if k!='report_sha256'}):
            return False
        if 'audit' in b:
            return run_audit(b,report['claims'],on_execute) == report
        return replay_legacy(b,report,on_execute)
    except (KeyError, IndexError, TypeError, ValueError, sqlite3.Error):
        return False


def scale(u,s,d,k):
    # Fast grouped SQL for a declared constant-within-unit workload, reading every view row.
    from workload import lineage
    import numpy as np
    db=sqlite3.connect(':memory:'); db.execute('create table u(id integer primary key,y,m,g,sp)')
    db.executemany('insert into u values(?,?,?,?,?)',((i,int(r['y']),int(r['m']),int(r['group']),int(r['split'])) for i,r in enumerate(u)))
    db.execute('create table v(u integer,s integer)');owners=np.repeat(np.arange(len(u)),u['m'])
    db.executemany('insert into v values(?,?)',((int(i),int(p)) for i,p in zip(owners,s)))
    db.execute('create temp table h as select u.id,y,m,min(s) s,max(s) mx,count(*) n from v join u on v.u=u.id group by u.id')
    if db.execute('select count(*) from h where s!=mx or n!=m').fetchone()[0]:raise ValueError('violated unit-constant workload')
    out={}
    for name,w in [('unit','1'),('frame','m')]:
        vals=db.execute(f"""with a as(select s,sum(case when y=0 then {w} else 0 end) n,sum(case when y=1 then {w} else 0 end) p from h group by s),b as(select *,sum(n) over(order by s)-n prior from a)
        select sum(n),sum(p),sum(n*(s<4)),sum(p*(s>=4)),sum(p*(2*prior+n)) from b""").fetchone()
        n,p,tn,tp,twice=vals;out[name+'_ba']=str((F(tn,n)+F(tp,p))/2);out[name+'_auroc']=str(F(twice,2*n*p))
    out.update(ub_frame_ba=out['unit_ba'],majority_unit_ba=out['unit_ba'],ub_frame_auroc=out['unit_auroc'])
    parents,claims=lineage(d,k);db.execute('create table e(c primary key,p)');db.executemany('insert into e values(?,?)',parents.items())
    db.execute('create table q(id,f)');db.executemany('insert into q values(?,?)',claims.items())
    cnt=db.execute("with recursive t(id,f) as(select * from q union select id,p from t join e on c=f) select count(*) from t where f='rgb'").fetchone()[0]
    miss=db.execute('select count(*) from u where g<0').fetchone()[0];conf=db.execute('select count(*) from(select g from u where g>=0 group by g having min(sp)!=max(sp))').fetchone()[0]
    batch=[r[0] for r in db.execute("""with recursive walk(id,f) as(select id,f from q union select id,p from walk join e on c=f),
    decisions as(select cast(substr(id,6) as int) i,max(f='rgb') valid from walk group by id)
    select case i%8 when 0 then case when (i/8)%2=1 then 'SUPPORTED' when ?>0 then 'UNSUPPORTED' when ?>0 then 'NOT_EVALUABLE' else 'SUPPORTED' end
    when 2 then case when valid then 'SUPPORTED' else 'UNSUPPORTED' end
    when 6 then case when ? then 'SUPPORTED' else 'NOT_EVALUABLE' end
    when 7 then case when (select count(distinct y) from h)=2 then 'SUPPORTED' else 'NOT_EVALUABLE' end
    else 'NOT_EVALUABLE' end from decisions order by i""",(conf,miss,int(bool(out['frame_ba']))))]
    return dict(scores=out,lineage=cnt,unmapped=miss,conflicts=conf,claim_verdicts=batch)

