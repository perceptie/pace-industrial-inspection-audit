"""Definition 4/6 and authorization counterexamples from Round 1."""
from copy import deepcopy
from fractions import Fraction
from statistics import median
from time import perf_counter_ns

from contract import P,U,X,semantic
from delta import Delta
from pace_core import digest
import pace_core
import pace_sql


def cases():
    rows = [dict(u='p',y=1,split='test',scores=[2],weights=[2]),
            dict(u='n',y=0,split='test',scores=[0],weights=[1])]
    scoring = dict(kind='scoring_protocol',scope='release_unit',threshold=1,mass='unit')
    mass_witness = ['scoring.mass','unit','[["n",0,"1"],["p",0,"2"]]']
    out=[]
    def emit(name,a,q,support,witness,alternatives=(),approvals=(),selected=None):
        q = {'id': name, **q}
        b=dict(audit=a,digest=digest(a),claims=[q,*alternatives])
        if approvals:
            b['approvals']=[[name,i] for i in approvals]
        out.append(dict(id=name,bundle=b,expected_support=support,expected_witness=witness,
                        expected_action='RECLASSIFY' if selected else 'ALLOWED' if support==P else 'BLOCKED',
                        expected_alternative=selected))
    emit('W1',dict(rows=deepcopy(rows),complete=True),dict(scoring,required_scope='site_episode'),X,mass_witness)
    mapping=dict(rows=[dict(u='u',split='train'),dict(u='v',split='test')],complete=True,
                 scope_paths={'site_episode':['unit_to_asset','asset_to_episode']},
                 crosswalk={'unit_to_asset':[['u','a'],['v','b']], 'asset_to_episode':[['a','E'],['b','F']],
                            'site_episode':[['u','Z'],['v','F']]})
    split=dict(kind='split_separation',scope='site_episode')
    conflict=['scope.agreement','u','["E","Z"]']
    emit('W2',mapping,split,X,conflict)
    for name, alternatives, approvals, selected in (
        ('W3a',['narrow'],['narrow'],'narrow'),('W3b',['zeta','alpha'],['zeta','alpha'],'alpha'),
        ('W3c',['narrow'],[],None),('W3d',['narrow'],['narrow'],None)):
        a=dict(rows=deepcopy(rows),complete=True)
        alts=[dict(id=i,kind='target_class_support',target='train' if name=='W3d' else 'all') for i in alternatives]
        emit(name,a,dict(scoring,alternatives=alternatives),X,mass_witness,alts,approvals,selected)
    edges={}; root='join0'
    for i in range(1,26):
        l,r,j=f'left{i}',f'right{i}',f'join{i}'
        edges[root]=[l,r]; edges[l]=[j]; edges[r]=[j];root=j
    edges[root]=['rgb']
    lineage=dict(kind='declared_inputs_lineage',fields=['join0'],allow=['rgb'])
    diamond=dict(rows=[dict(u='u',split='test')],complete=True,parents=edges,terminals=['rgb'])
    emit('W4-diamond',diamond,lineage,P,None)
    weighted=deepcopy(rows)
    weighted[0].update(scores=[2,0],weights=['1/4','3/4'])
    weighted[1].update(scores=[1])
    emit('W4-weights',dict(rows=weighted,complete=True),scoring,P,None)
    # Fail-first with missing scores or class support on additional closed/observed rows.
    emit('W1-partial',dict(rows=[*deepcopy(rows),dict(u='z',y=0,split='test')],complete=True),scoring,X,mass_witness)
    cycle=deepcopy(diamond);cycle['parents']['left25'].append('join24')
    emit('W4-cycle',cycle,lineage,X,['lineage.cycle','join24','reachable cycle'])
    weight_pairs=deepcopy(weighted)
    weight_pairs[0]['weights']=[[1,4],[3,4]]
    emit('W4-weight-pairs',dict(rows=weight_pairs,complete=True),scoring,P,None)
    explicit=deepcopy(mapping)
    explicit['scope_paths']['site_episode']=[['path3'],['unit_to_asset','asset_to_episode']]
    explicit['crosswalk']['path3']=[['u','Y'],['v','F']]
    emit('W2-three-paths',explicit,split,X,['scope.agreement','u','["E","Y"]'])
    non_split=deepcopy(mapping)
    non_split['rows'][0]['y']=0;non_split['rows'][1]['y']=1
    emit('W2-required-scope',non_split,dict(kind='target_class_support',required_scope='site_episode'),X,conflict)
    missing = dict(u='u', orig='train')
    incomplete = dict(rows=[missing], complete=True)
    drift = dict(kind='cross_release_split_drift', target='all')
    endpoint = ['drift.endpoint', 'u', 'missing split endpoint']
    emit('R2-drift-unfiltered', incomplete, drift, U, endpoint)
    emit('R2-drift-filtered', incomplete, dict(drift, direction=['train','test']), U, endpoint)
    failing = dict(rows=[missing, dict(u='v',orig='test',split='train')], complete=True)
    emit('R2-drift-failfirst', failing, drift, X, ['split.drift','v','["test","train"]'])

    low, high = 9223372036854775808, 9223372036854775809
    singleton = [dict(u='p', y=1, m=1, split='test', scores=[high], weights=[1]),
                 dict(u='n', y=0, m=1, split='test', scores=[low], weights=[1])]
    emit('R2-bigint-score', dict(rows=singleton,complete=True), dict(scoring,threshold=high), P, None)
    unequal = deepcopy(singleton)
    unequal[0].update(scores=[2],weights=[high])
    unequal[1].update(scores=[1],weights=[low])
    emit('R2-bigint-weight', dict(rows=unequal,complete=True), dict(scoring,threshold=2), X,
         ['scoring.mass','unit','[["n",0,"9223372036854775808"],["p",0,"9223372036854775809"]]'])
    zero = deepcopy(singleton)
    zero[0].update(m=0,scores=[],weights=[])
    zero[1].update(scores=[1])
    emit('R2-zero-view', dict(rows=zero,complete=True), scoring, U, ['scoring.views','p','zero views'])
    malformed = deepcopy(zero)
    malformed[0]['scores'] = [1]
    emit('R2-zero-view-malformed', dict(rows=malformed,complete=True), scoring, X,
         ['scoring.views','p','length mismatch'])

    stable = dict(u='v', orig='test', split='test')
    split_claim = dict(drift, id='no_train_to_test', target='test', direction=['train','test'])
    for suffix, current, state, witness in (
        ('unknown', None, U, endpoint),
        ('train-pass', 'train', P, None),
        ('test-fail', 'test', X, ['split.drift','u','["train","test"]']),
    ):
        audit = dict(complete=True, rows=[stable, dict(u='u', orig='train', split=current)])
        emit('R3-drift-split-' + suffix, audit, split_claim, state, witness)
    emit('R3-drift-open-inventory', dict(complete=False, rows=[stable]),
         dict(drift, id='no_drift'), U, ['drift.coverage','all','open inventory'])
    mixed = dict(complete=True, rows=[stable, dict(u='u', orig='train', split=None),
                                      dict(u='w', orig='train', split='test')])
    emit('R3-drift-split-mixed-fail', mixed, split_claim, X, ['split.drift','w','["train","test"]'])
    dual = dict(complete=True, rows=[stable, dict(u='u', orig='train', split='test')],
                scope_paths={'site_episode': ['unit_to_asset', 'asset_to_episode']},
                crosswalk={'site_episode': [['v','Z'], ['u','Q']],
                           'unit_to_asset': [['v','a'], ['u','b']],
                           'asset_to_episode': [['a','E'], ['b','Q']]})
    emit('R4-dual-failure', dual, dict(split_claim, scope='site_episode'), X,
         ['scope.agreement', 'v', '["E","Z"]'])
    return out


def verify():
    results=[]
    for c in cases():
        b=c['bundle']
        py=pace_core.evaluate(b); sql=pace_sql.evaluate(b)
        p=[semantic(r) for r in py['claims']];s=[semantic(r) for r in sql['claims']]
        assert p==s and pace_sql.replay(b,sql),c['id']
        assert Delta(b).report()==py,c['id']
        r=p[0]
        assert (r['support'],r['action'],r['selected_alternative'],r['canonical_witness'])==(
            c['expected_support'],c['expected_action'],c['expected_alternative'],c['expected_witness']),(c['id'],r)
        if c['id'].startswith('W3'):
            assert all(row['support']==(U if c['id']=='W3d' else P) for row in p[1:])
        if c['id'] in ('W4-weights','W4-weight-pairs'):
            assert Fraction(r['scores']['supplied_auroc'])==Fraction(1,4)
            assert Fraction(r['scores']['supplied_ba'])==Fraction(1,8)
            assert Fraction(r['scores']['ub_frame_auroc'])==Fraction(1,2)
        if c['id'] == 'R2-bigint-score':
            assert r['scores']['supplied_auroc'] == r['scores']['supplied_ba'] == '1'
        if c['id'].startswith('R2-zero-view'):
            assert r['scores'] is None
        entry=dict(id=c['id'],contract=r,claims=len(p),canonical_witness_sha256=digest(r['canonical_witness']),
                   semantic_sha256=digest(p),sql_replay=True)
        if c['id']=='W4-diamond':
            parents=b['audit']['parents']
            assert len(set(parents)|{v for ps in parents.values() for v in ps})==77
            paths={'rgb':1}
            for n,ps in reversed(list(parents.items())): paths[n]=sum(paths[v] for v in ps)
            assert paths['join0']==2**25
            times={}
            for name,fn in [('python',pace_core.evaluate),('sqlite',pace_sql.evaluate)]:
                samples=[]
                for _ in range(9):
                    start=perf_counter_ns();fn(b);samples.append((perf_counter_ns()-start)/1e6)
                times[name]=dict(median_ms=median(samples),samples_ms=samples)
            entry.update(vertices=77,edges=sum(map(len,parents.values())),paths=paths['join0'],timings=times)
        results.append(entry)
    return results


def incremental_closure():
    w2 = next(c for c in cases() if c['id'] == 'W2')
    shipped = w2['bundle']
    base = deepcopy(shipped)
    del base['audit']['crosswalk']['site_episode']
    base['digest'] = digest(base['audit'])
    inserted = deepcopy(base)
    inserted['audit']['crosswalk']['site_episode'] = [['u','Z']]
    inserted['digest'] = digest(inserted['audit'])
    edge = [('site_episode','u','Z')]
    engine = Delta(base)
    steps = []
    def compare(name, resident, expected, state, witness):
        py = pace_core.evaluate(expected)
        sql = pace_sql.evaluate(expected)
        full = [semantic(r) for r in py['claims']]
        actual = [semantic(r) for r in resident.result()]
        assert actual == full == [semantic(r) for r in sql['claims']], name
        assert py == resident.report() and pace_sql.replay(expected, sql), name
        assert (actual[0]['support'], actual[0]['action'], actual[0]['canonical_witness']) == (
            state, 'ALLOWED' if state == P else 'BLOCKED', witness), name
        steps.append(dict(step=name, bundle_sha256=digest(expected), contract=actual[0],
                          six_field_parity=True, sql_replay=True))
    compare('composed_only', engine, base, P, None)
    engine.patch(crosswalk_add=edge)
    compare('insert_direct', engine, inserted, X, w2['expected_witness'])
    engine.patch(crosswalk_del=edge)
    compare('remove_direct', engine, base, P, None)
    compare('initialize_shipped_W2', Delta(shipped), shipped, X, w2['expected_witness'])
    return steps


def incremental_drift():
    """Patch the same policy and compare against independently bound snapshots."""
    fixtures = {c['id']: c for c in cases() if c['id'].startswith('R3-')}
    steps = []

    def compare(name, engine, expected, support, witness, action=None, selected=None):
        py = pace_core.evaluate(expected)
        sql = pace_sql.evaluate(expected)
        actual = [semantic(r) for r in engine.result()]
        assert actual == [semantic(r) for r in py['claims']] == [semantic(r) for r in sql['claims']], name
        assert engine.report() == py and pace_sql.replay(expected, sql), name
        first = actual[0]
        assert (first['support'], first['action'], first['selected_alternative'], first['canonical_witness']) == (
            support, action or ('ALLOWED' if support == P else 'BLOCKED'), selected, witness), name
        steps.append(dict(step=name, bundle_sha256=digest(expected), contract=first,
                          six_field_parity=True, sql_replay=True))

    def edit(base, **facts):
        bundle = deepcopy(base)
        bundle['audit'].update(facts)
        bundle['digest'] = digest(bundle['audit'])
        return bundle

    unknown = fixtures['R3-drift-split-unknown']
    base = unknown['bundle']
    compare('initialize_split_unknown', Delta(base), base, U, unknown['expected_witness'])
    for suffix in ('train-pass', 'test-fail', 'mixed-fail'):
        case = fixtures['R3-drift-split-' + suffix]
        completed = case['bundle']
        engine = Delta(base)
        engine.patch(rows=[completed['audit']['rows'][-1]])
        compare('split_unknown_to_' + suffix, engine, completed, case['expected_support'], case['expected_witness'])

    case = fixtures['R3-drift-open-inventory']
    opened = case['bundle']
    engine = Delta(opened)
    compare('initialize_open_inventory', engine, opened, U, case['expected_witness'])
    engine.patch(relations={'complete': True})
    compare('close_inventory', engine, edit(opened, complete=True), P, None)
    engine.patch(relations={'complete': False})
    compare('reopen_inventory', engine, opened, U, case['expected_witness'])

    split = edit(fixtures['R3-drift-split-train-pass']['bundle'], complete=False)
    split['claims'].extend([dict(id='train',kind='cross_release_split_drift',target='train'),
                            dict(id='release',kind='cross_release_split_drift',target='all')])
    engine = Delta(split)
    engine.patch(relations={'closed_targets': ['test']})
    local = edit(split, closed_targets=['test'])
    compare('close_only_test', engine, local, P, None)
    assert [r['canonical_witness'] for r in engine.result()[1:]] == [
        ['drift.coverage','train','open inventory'], ['drift.coverage','all','open inventory']]
    engine.patch(relations={'closed_targets': []})
    compare('reopen_test', engine, edit(split,closed_targets=[]), U, ['drift.coverage','test','open inventory'])

    partial = edit(base, complete=False, closed_targets=['test'])
    compare('endpoint_before_local_closure', Delta(partial), partial, U, unknown['expected_witness'])
    open_unknown = edit(base, complete=False)
    compare('endpoint_before_open_inventory', Delta(open_unknown), open_unknown, U, unknown['expected_witness'])
    fixed_rows = [r for r in base['audit']['rows'] if r.get('split') == 'test']
    fixed = edit(base, rows=fixed_rows, complete=True)
    compare('frozen_list_of_observed_test_rows', Delta(fixed), fixed, P, None)
    empty = edit(base, rows=[dict(u='u',orig=None,split='train')])
    compare('closed_empty_test_target', Delta(empty), empty, P, None)
    # The same open inventory can certify an approved narrower split.
    alternative = edit(fixtures['R3-drift-split-test-fail']['bundle'], complete=False, closed_targets=['train'])
    primary = alternative['claims'][0]
    primary['alternatives'] = ['clean']
    alternative['claims'].append(dict(id='clean', kind='cross_release_split_drift', target='train'))
    alternative['approvals'] = [[primary['id'], 'clean']]
    compare('open_failure_with_approved_alternative', Delta(alternative), alternative, X,
            ['split.drift','u','["train","test"]'], 'RECLASSIFY', 'clean')
    return steps


def incremental_dual_failure():
    case = next(c for c in cases() if c['id'] == 'R4-dual-failure')
    dual = case['bundle']
    control = deepcopy(dual)
    next(r for r in control['audit']['rows'] if r['u'] == 'u')['orig'] = 'test'
    control['digest'] = digest(control['audit'])
    engine = Delta(control)
    expected = dict(claim_id='no_train_to_test', support=X, action='BLOCKED',
                    selected_alternative=None, canonical_witness=case['expected_witness'], scores=None)

    def check(name, bundle):
        py = pace_core.evaluate(bundle)
        sql = pace_sql.evaluate(bundle)
        resident = engine.report()
        assert all([semantic(r) for r in report['claims']] == [expected]
                   for report in (py, sql, resident)), name
        assert resident == py and pace_sql.replay(bundle, sql), name
        return dict(step=name, bundle_sha256=digest(bundle), contract=semantic(resident['claims'][0]),
                    six_field_parity=True, sql_replay=True)

    before = check('scope_only', control)
    engine.patch(rows=[dict(u='u', orig='train', split='test')])
    return [before, check('patch_to_dual_failure', dual)]


def boundary_checks():
    """Mixed failure/unknown precedence and subscriptions for routes introduced by a patch."""
    from unittest.mock import patch
    checks = {}
    def compare(name, bundle, engine, state, witness, action='BLOCKED', selected=None):
        py = pace_core.evaluate(bundle)
        sql = pace_sql.evaluate(bundle)
        rows = [semantic(r) for r in py['claims']]
        assert rows == [semantic(r) for r in sql['claims']] and py == engine.report(), name
        assert pace_sql.replay(bundle, sql), name
        first = rows[0]
        assert (first['support'],first['canonical_witness'],first['action'],first['selected_alternative']) == (
            state,witness,action,selected), name
        checks[name] = True

    fixtures = {c['id']: c['bundle'] for c in cases()}
    drift = deepcopy(fixtures['R2-drift-failfirst'])
    drift['audit']['rows'][0]['split'] = None
    drift['claims'][0]['direction'] = None
    drift['digest'] = digest(drift['audit'])
    compare('null_endpoint_and_null_direction',drift,Delta(drift),X,['split.drift','v','["test","train"]'])
    zero = fixtures['R2-zero-view']
    for name, added, expected in (
        ('zero_with_invalid_weight', dict(u='z',y=0,m=1,scores=[0],weights=[0]),
         ['scoring.weights','z','invalid']),
        ('zero_with_unequal_masses', dict(u='z',y=0,m=1,scores=[0],weights=[2]),
         ['scoring.mass','unit','[["n",0,"1"],["z",0,"2"]]']),
        ('zero_with_wrong_nonempty_lengths', dict(u='z',y=0,m=2,scores=[0],weights=[1]),
         ['scoring.views','z','length mismatch'])):
        b = deepcopy(zero)
        b['audit']['rows'].append(added)
        b['digest'] = digest(b['audit'])
        compare(name,b,Delta(b),X,expected)
    b = deepcopy(zero)
    b['claims'][0]['alternatives'] = ['classes']
    b['claims'].append(dict(id='classes',kind='target_class_support'))
    b['approvals'] = [[b['claims'][0]['id'],'classes']]
    compare('zero_with_approved_alternative',b,Delta(b),U,['scoring.views','p','zero views'],'RECLASSIFY','classes')

    audit = dict(complete=True,rows=[dict(u='u',split='train',y=0),dict(u='v',split='test',y=1)],
                 crosswalk={'unit_to_asset':[['u','a'],['v','b']], 'site_episode':[['u','E'],['v','F']]})
    claims = [dict(id='path',kind='target_class_support',scope='site_episode'),
              dict(id='plain',kind='target_class_support')]
    base = dict(audit=audit,digest=digest(audit),claims=claims)
    engine = Delta(base)
    edge = [('asset_to_episode','a','Z')]
    edited = deepcopy(base)
    edited['audit']['crosswalk']['asset_to_episode'] = [['a','Z']]
    edited['digest'] = digest(edited['audit'])
    with patch.object(engine,'_eval',wraps=engine._eval) as evaluated:
        engine.patch(crosswalk_add=edge)
        compare('new_composed_route',edited,engine,X,['scope.agreement','u','["E","Z"]'])
        engine.patch(crosswalk_del=edge)
        compare('removed_composed_route',base,engine,P,None,'ALLOWED')
        assert [call.args[0]['id'] for call in evaluated.call_args_list] == ['path','path']
    return checks
