#!/usr/bin/env python3
"""Recompute the populations, paired BA thresholds and joint certificates."""
from collections import Counter
import csv
from fractions import Fraction as Q
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIG = ROOT / 'supplementary' / 'figures'
sys.dont_write_bytecode = True
sys.path.insert(0, str(FIG))
from paired_budgets import calculate as paired
from shortlist import calculate as select
from replay_case import UNSTAGED, LEDGER_SHA, require


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def populations():
    vision = RES / 'suite_b_vision'
    design_path = vision / 'causal/design.json.gz'
    design = read(design_path)
    retrain = read(vision / 'causal/exp10_causal_retrain_expanded.json')
    require(hashlib.sha256(design_path.read_bytes()).hexdigest() == retrain['design_sha256']
            and design['inputs'] == retrain['input_sha256']
            and design['inputs']['ledger_sha256'] == LEDGER_SHA, 'Training design provenance')
    snapshot = read(RES / 'suite_a_engine/a2/datasets/InspecSafe-V1/snapshot.json.gz')
    original = {r['u']: r for r in snapshot['audit']['rows']}
    with gzip.open(vision / 'causal/staged_views.csv.gz', 'rt', newline='') as f:
        staged = list(csv.DictReader(f))
    available = {row['unit']: row for row in staged}
    require(len(original) == 3234 and len(staged) == len(available) == 3151
            and set(available) <= original.keys(), 'Staged population')
    missing = set(original) - set(available)
    require({int(u.split('-')[-1]) for u in missing} == UNSTAGED and len(missing) == 83
            and sum(original[u]['m'] for u in missing) == 170, 'Whole units missing from staging')
    deficit = Counter()
    for u, row in original.items():
        obs = available.get(u)
        if obs:
            require(obs['split'] == row['split'] and int(obs['label']) == row['y']
                    and obs['fit_eligible'] in ('0','1') and 0 < int(obs['views']) <= row['m'],
                    'Staged metadata differ for '+u)
        d = row['m'] - (int(obs['views']) if obs else 0)
        if d:
            require(row['split'] == 'train' and row['y'] == 0, 'Unexpected missing view')
            deficit[u] = d
    require(sum(deficit.values()) == 171 and {i for i in deficit if i not in missing}
            == {'power-Level04-Wheeled-001875'}, 'Staging deficit')
    test = {u for u,r in available.items() if r['split'] == 'test'}
    train = set(available) - test
    fit = {u for u,r in available.items() if r['fit_eligible'] == '1'}
    forensic = read(vision / 'forensics/exp_a_visual_forensics.json')['datasets']['inspec']
    matches = forensic['cross_split']['exact_raw_pairs']
    require(fit <= train and len(fit) == len(design['fit_units']) == 2334
            and fit == set(design['fit_units']) and len(test) == 810 and len(train) == 2341,
            'Site audit and fitting units')
    require(train-fit == {Path(a).parent.name for a,b in matches}
            and len({Path(b).parent.name for a,b in matches} & test) == 7,
            'Byte-identical training units were excluded from fitting')
    def views(units):
        return sum(int(available[u]['views']) for u in units)
    require((views(train),views(fit),views(test)) == (3592,3585,1250)
            and views(fit) == design['full_counts']['views'], 'View inventories')
    print('[PASS] 2,424 published training units, 2,341 in the site audit, 2,334 for fitting')
    with np.load(vision / 'panels/expanded/inspec.npz') as p:
        require(p['units'].tolist() == design['units'] and set(design['units']) == test
                and p['y'].tolist() == design['labels'] == [original[u]['y'] for u in design['units']]
                and design['test_view_counts'] == [original[u]['m'] for u in design['units']],
                'Training intervention and original test identities')
        require({k for k in p['models'] if not k.startswith('Leaked')} == set(retrain['models'])
                and len(retrain['models']) == 15 and retrain['seeds'] == list(range(42,47)),
                'Fifteen RGB configurations, five seeds')
        rows = {(r['arm'],r['seed'],r['model']):r for r in retrain['receipts']}
        require(len(rows) == len(retrain['receipts']) == 450, 'Intervention receipts')
        def strata(ids):
            return Counter((original[u]['scene'],original[u]['y']) for u in ids)
        levels = [(84,91,172), (149,195,460), (383,698,4809)]
        prev = set()
        for i,(nt,nf,npairs) in enumerate(levels,1):
            sc = f'S{i}'
            reg = design['regimes'][sc]
            near = set(reg['test_near'])
            targeted = set(reg['train_near'])
            require(near == set(p['units'][p[sc]]) and prev <= near and set(reg['test_far']) == test-near
                    and targeted <= fit and (len(near),len(targeted),reg['pairs']) == (nt,nf,npairs),
                    'Candidate populations '+sc)
            prev = near
            for seed in retrain['seeds']:
                control = set(reg['random_drop'][str(seed)])
                require(control <= fit and strata(control) == strata(targeted)
                        and len(targeted & control) == reg['random_summary'][str(seed)]['overlap_with_purge']['units'],
                        f'Matched removal at {sc}, seed {seed}')
                for policy,removed in [('Purge',targeted), ('RandMatch',control)]:
                    retained = fit-removed
                    count = views(retained)
                    for model in retrain['models']:
                        r = rows[policy+'-'+sc,seed,model]
                        require(r['train_units'] == len(retained) and r['train_views'] == count,
                                'Training receipt for '+model)
    print('[PASS] Screening masks, matched scene and class counts, 450 training receipts')


def plans():
    results = paired(RES)
    with (FIG/'paired_budgets.csv').open(newline='') as src:
        saved = csv.DictReader(src)
        require(saved.fieldnames == list(results[0]) and list(saved) ==
                [{k: '' if v is None else str(v) for k,v in row.items()} for row in results],
                'Every entry in paired_budgets.csv')
    scores = []
    for sc in ['S1','S2','S3']:
        rows = [r for r in results if r['dataset']=='inspec' and r['scope']==sc]
        require(len(rows)==105, 'All RGB pairs')
        scores.append(tuple(sum(r[k]>0 for r in rows) for k in ('separate','unrestricted')))
    require(scores == [(78,96),(59,90),(31,71)], 'Separate and shared strict comparisons')
    print('[PASS] 700 BA leads, separate and shared bounds, weak and strict thresholds and protection costs')
    obj = select(RES)
    require(json.dumps(obj,sort_keys=True)==json.dumps(read(FIG/'shortlist.json'),sort_keys=True),
            'Every comparison, proposal, witness and lower bound in shortlist.json')
    count = 0
    for key,sizes in [('S1',[0,57,64]),('S2',[0,122,129]),('S3',[2,349,357])]:
        sol = obj if key=='S3' else obj['tighter_screens'][key]
        for decision,n,minimum in zip(('top1','top3','ordered3'),(14,36,39),sizes):
            row = sol[decision]
            floors = list(map(Q,row['exact_floors'].values()))
            require(len(floors)==n and min(floors)>0 and row['minimum']==minimum
                    and len(set(row['proposals']))==minimum, 'Common plan for '+key+' '+decision)
            count += n
    require(count==267 and [obj[k]['first_defeat'] for k in ('top1','top3','ordered3')]==[99,1,1]
            and [z['total'] for z in obj['top3']['bounds']]==[349,352,355,358]
            and [z['total'] for z in obj['ordered3']['bounds']]==[357,360,363,366],
            'Joint cardinality bounds')
    first=obj['leader_witness']
    cases=first['feasible_normal_anomaly_positive_zero_negative']
    require(Q(first['prior'])>0>Q(first['gap']) and min(x[3] for x in cases)==85
            and len(set(first['removed']))==99 and Q(first['best_other_two'])<0, 'First defeat and unique pair')
    agree=obj['unanimity']
    require(agree['candidates']==159 and all(agree[k]['required']==n and
            min(map(Q,agree[k]['alternative_floors'].values()))>0 and agree['illustration'] in agree[k]['remove']
            for k,n in [('top3',150),('ordered3',157)]),'Unanimity and exchange')
    require(agree["omission_gaps_2_4"] == {"0":"352/701545","9":"19/690250","10":"-2/76555"},
            "Ten unanimously correct omissions can reverse ranks 2 and 4")
    tol=obj['tolerance']
    require(Q(tol['epsilon'])==Q(1,100) and tol['minimum']==[0,170,170] and
            tol['unanimous_lower_bound']==tol['unanimous_in_list']==11 and
            [row['total'] for row in tol['bounds']]==[170,171,173,175] and tol['strict_losses']==6 and
            len(tol['exact_floors'])==39 and min(map(Q,tol['exact_floors'].values()))==Q(-1708,171935) and
            min(map(Q,tol['leader_unconfirmed'].values()))==Q(-2603,383520),'One percentage point allowance')
    print('[PASS] First defeat, unanimous cases, exchangeable lists and 0/170/170 at one percentage point')
    joint = tol['common']
    cond = joint['conditions']
    upper = [Q(row['ratio']) for row in cond.values() if row['ratio_test']=='<=']
    lower = [Q(row['ratio']) for row in cond.values() if row['ratio_test']=='>=']
    require((len(cond),len(upper),len(lower))==(5,2,3)
            and max(upper)==Q(81,37) and min(lower)==Q(89,37)
            and joint['maximum_nonpositive']==3 and joint['minimum_original_members']==2,
            'Disjoint class ratios for the 170-unit plan')
    for name,n,order,loss in [('unanimous_normals',148,[1,4,3],{'2>4','3>4'}),
                              ('remaining_anomalies',58,[1,6,2],{'2>6','3>5','3>6'})]:
        w = joint['witnesses'][name]
        require(len(set(w['excluded']))==n and not set(w['excluded']).intersection(tol['proposals'])
                and w['top_three']==order and set(w['losses'])==loss
                and max(map(Q,w['losses'].values()))<0, 'Shared exclusion witness '+name)
    print('[PASS] Five comparisons individually reversible, at most three together, two places retained')
    alt = obj['alternative']
    require(Q(alt['single_gap_2_3'])<0 and alt['confirmations_for_order']==358
            and len(obj['ordered3']['extra'])==8, 'Plan-dependent extension cost')
    print('[PASS] Nine decisions, 267 strictly positive floors and two extension costs (8 and 9)')
    other = obj['byte_sensitivity']
    require((other['test'],other['candidates'])==(803,378)
            and [(other[k]['first_defeat'],other[k]['minimum']) for k in ('top1','top3')]==[(92,6),(1,367)]
            and other['order'][:3]==obj['order'][:3], 'Byte-matched test counterparts excluded')
    feedback = obj['feedback']
    require(feedback['leader_confirmations']==5 and Q(feedback['updated_gap_3_4'])==Q(-7,349375)
            and Q(feedback['previous'])<0<Q(feedback['lower']) and feedback['top_ranks']==[1,2,4],
            'Revised leader and changed membership')
    print('[PASS] The 803-unit sensitivity analysis and the separate simulated site match')
    return obj


if __name__ == '__main__':
    populations()
    values = plans()
    for key in ('top1','top3','ordered3'):
        s = values[key]
        print(key, 'first defeat', s['first_defeat'], 'confirmations', s['minimum'],
              'smallest floor',min(map(Q,s['exact_floors'].values())))
