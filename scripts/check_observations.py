"""Check the published observation counts and paired patrol summaries."""
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import mean
from fractions import Fraction as Q
import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / 'results/suite_cde_calculus/E'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check_truth(data, rows):
    """Recreate the simulated worlds and score every first issue against that world."""
    base = RESULTS.parents[1]/'suite_b_vision'
    with np.load(base/'panels/canonical/inspec.npz') as p:
        y, pred, ids = p['y'], p['p'], np.flatnonzero(p['S3'])
        require(p['units'].tolist()==data['unit_index'] and p['models'].tolist()==data['models']
                and ids.tolist()==data['S3'], 'Active population')
        fixed = {'G1':p['S1'], 'G2':p['S2']}
    x = json.loads((base/'forensics/exp_a_visual_forensics.json').read_text())
    prox = x['datasets']['inspec']['cross_split']['per_test_unit_proximity']['all_train']
    cos = np.array([prox[u]['max_cos'] for u in data['unit_index']])
    prior = 1/(1+np.exp(-((cos[ids]-.98)/.008)))
    require(np.array_equal(np.flatnonzero(cos>=.97),ids), 'Active screen')
    # Exact dyadic sums avoid rounding at tiny Brier differences.
    losses = [[sum((Q(float(v))-int(y[i]))**2 for v in col) for i,col in enumerate(model.T)]
              for model in pred]
    cache = {}
    def scores(regime,j):
        key = (regime, j if regime not in fixed else None)
        if key in cache:
            return cache[key]
        rng = np.random.default_rng(616100+j)
        keep = np.ones(len(y),dtype=bool)
        if regime in fixed:
            keep &= ~fixed[regime]
        elif regime=='G3':
            keep[ids] = rng.random(len(ids))>=prior
        elif regime=='G4':
            keep[rng.choice(ids,size=192,replace=False)] = False
        else:
            raise ValueError(regime)
        hard = pred[:,:,keep]>=.5
        positive = y[keep]==1
        n1,n0 = int(positive.sum()),int((~positive).sum())
        values = {}
        for model,h in enumerate(hard):
            t = h[:,positive].sum(1).tolist()
            f = h[:,~positive].sum(1).tolist()
            values[model,'BA'] = (Q(sum(t),n1)+Q(5*n0-sum(f),n0))/10
            values[model,'F1'] = sum(Q(2*a,n1+a+b) for a,b in zip(t,f))/5
            values[model,'Brier'] = -sum(losses[model][k] for k in np.flatnonzero(keep))/(5*(n1+n0))
        delta = []
        for key_ in data['obligation_index']:
            a,b,m = key_.split('/')
            delta.append(values[int(a),m]-values[int(b),m])
        cache[key] = values,delta
        return cache[key]
    pair_checks = top_checks = 0
    for r in rows:
        values,delta = scores(r['regime'],r['seed'])
        eps = Q(str(r['eps']))
        for _,idx,verdict in r['pair_issuance']:
            gap = delta[idx]
            require((verdict==2 and eps>0 and abs(gap)<=eps) or
                    (verdict in (-1,1) and verdict*gap>0), 'First pair decision disagrees with truth')
            pair_checks += 1
        for _,champ in r['top_issuance']:
            gap = min(values[champ,'BA']-values[j,'BA'] for j in range(1,10) if j!=champ)
            require(gap>=-eps if eps else gap>0, 'Leader disagrees with truth')
            top_checks += 1
    print(f'[PASS] Exact simulated scores for {pair_checks:,} initial pair and {top_checks:,} leader decisions')


def route_costs(rail):
    """Reconstruct travel and service from each recorded route in thousandths."""
    with gzip.open(RESULTS/f'robot_traces_rho_{rail}.json.gz','rt') as src:
        trace = json.load(src)
    with gzip.open(RESULTS.parents[1]/'suite_a_engine/a2/datasets/InspecSafe-V1/snapshot.json.gz','rt') as src:
        rec = {r['u']:r for r in json.load(src)['audit']['rows']}
    with np.load(RESULTS.parents[1]/'suite_b_vision/panels/canonical/inspec.npz') as p:
        candidates = set(p['units'][p['S3']])
    sites = trace['sites']
    n = len(sites)
    require(n==len(rec)==3234 and set(sites)==rec.keys(), 'Patrol site inventory')
    robot = np.array([trace['platforms'].index(rec[u]['platform']) for u in sites])
    scene = np.array([trace['scenes'].index(rec[u]['scene']) for u in sites])
    sequence = np.array([int(u.split('-')[-1]) for u in sites])
    suite = np.array(trace['observed_platform_capabilities'])
    service = (1000+suite@np.array([800,700,500,1400,300]))[robot] + 650*np.isin(sites,list(candidates))
    home = [np.flatnonzero((robot==j)&(scene==j))[0] for j in range(2)]
    out = {}
    for t in trace['runs']:
        platform, idx = np.divmod(t['visit_trace_robot_times_N_plus_site'],n)
        require(np.array_equal(platform,robot[idx]) and len(idx)==t['visits'], 'Platform assignment')
        total = 0
        for j in range(2):
            route = idx[platform==j]
            prev = np.r_[home[j],route[:-1]]
            between = abs(scene[prev]-scene[route])
            dist = np.minimum(250,abs(sequence[prev]-sequence[route]))*4
            travel = np.where(between==0,1000+2*dist,10000+1000*between+dist)
            twice = int(2*rail) if j==0 else 2
            parts = [int(travel.sum())*twice//2,int(service[route].sum())*twice//2]
            require(parts==[round(z*1000) for z in t['robot_cost'][j]], 'Platform costs')
            total += sum(parts)
        require(total==round(t['total_cost']*1000), 'Integer route cost')
        out[t['policy'],t['retry'],t['seed']] = t['total_cost']
    return out


def active():
    with gzip.open(RESULTS/'active_trajectories.json.gz', 'rt') as source:
        data = json.load(source)
    rows = data['runs']
    check_truth(data,rows)
    keys = {(r['regime'], r['seed'], r['eps'], r['objective'], r['policy']) for r in rows}
    require(len(keys)==len(rows)==5220, 'Distinct active trajectories')
    for name,target in [('pair_state_checks',75266638),('top_state_checks',451342),('false',0)]:
        require(sum(r[name] for r in rows) == data['checks'][name] == target, name)
    require((data['models'][1], data['models'][5]) ==
            ('MV-AttnMIL-R50 / bag', 'ResNet-18-Frozen-LP / frame'), 'Comparison in smaller panel')
    pair = data['obligation_index'].index('1/5/BA')
    selected = defaultdict(list)
    for row in rows:
        if row['eps']!=0.01 or row['objective']!='joint' or row['policy']!='PACE-VoI-Minimax-eps':
            continue
        group = row['regime']
        if group not in ('G3','G4'):
            continue
        t = next(t for t,*counts in row['curve_changes'] if sum(counts)>=92)
        ((s, label),) = ((s,v) for s,i,v in row['pair_issuance'] if i==pair)
        require(t==row['events']['joint90'] and t<s and sum(row['initial'])==80,
                'Aggregate and pair milestones')
        selected[group].append((t,s,label))
    for group,t1,t2,labels in [('G3',43.90,262.70,{-1:18,2:2}),('G4',44.65,266.45,{2:20})]:
        x = selected[group]
        require(len(x)==20 and mean(t for t,_,_ in x)==t1 and mean(s for _,s,_ in x)==t2
                and Counter(v for _,_,v in x)==labels, 'First issuance in '+group)
    print('[PASS] 5,220 active histories, including all 40 paired milestones')
    return sum(data['checks'][k] for k in ('pair_state_checks','top_state_checks'))


def patrols():
    all_savings = defaultdict(list)
    n = pair = sets = errors = 0
    for rail in (0.5,1.0,2.0):
        d = json.loads((RESULTS/f'robot_pareto_rho_{rail}.json').read_text())
        rows = d['rows']
        raw_costs = route_costs(rail)
        n += len(rows)
        styles = set(r['policy'] for r in rows)
        obs = {(r['policy'],r['retry'],r['seed']): r for r in rows}
        require(len(styles)==7 and len(obs)==len(rows)==420 and
                set(obs)==set(product(styles, (0.,.15,.3), range(20))), 'Paired patrol design')
        for row in rows:
            ref = raw_costs['PACE-OpenLoop-NoPrune',row['retry'],row['seed']]
            own = raw_costs[row['policy'],row['retry'],row['seed']]
            require(abs(own-row['cost']) == row['max_cost_error'] < 1e-7, 'Route total vs cumulative event costs')
            require(ref>0 and row['ref_openloop_cost']==ref and len(row['epsilon'])==6,
                    'Missing paired cost or tolerance')
            for entry in row['epsilon'].values():
                pair += entry['pair_state_checks']
                sets += entry['rank_set_state_checks']
                errors += entry['false']
        for rate in (0.,.15,.3):
            for style in styles:
                group = [obs[style,rate,j] for j in range(20)]
                saving = mean(1-r['cost']/r['ref_openloop_cost'] for r in group)
                all_savings[style].append(round(saving*100,2))
                if rail==1 and rate==.15 and style in ('PACE-VoI-ClosedLoop','PACE-ClosedLoop-NoRankVoI'):
                    pos = d['relative'].index(.2)
                    early = mean(r['epsilon']['0.01']['relative'][pos][0] for r in group)
                    aim = (36.53,60) if style=='PACE-VoI-ClosedLoop' else (36.78,0)
                    require((round(saving*100,2),early)==aim,'Savings and early leader comparison')
    for name,lo,hi in [('PACE-VoI-ClosedLoop',32.91,38.83), ('PACE-Static-Prune',30.38,34.62)]:
        values = all_savings[name]
        require((len(values),min(values),max(values)) == (9,lo,hi), name)
    require((n,pair,sets,errors)==(1260,851748503,62887204,0),'Patrol decision totals')
    print('[PASS] 1,260 missions and paired mean savings in all nine operating conditions')
    return pair+sets


def verify():
    count = active()+patrols()
    require(count==990353687, 'Combined decision count')
    print(f'[PASS] {count:,} recorded comparisons with simulated truth, zero false decisions')


if __name__=='__main__':
    verify()
