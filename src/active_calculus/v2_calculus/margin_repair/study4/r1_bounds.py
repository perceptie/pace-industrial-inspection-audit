"""Propagate lower bounds in the obligation subset lattice; keep raw HiGHS records."""
import json,math
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'part_b_margin_repair.json'
def propagate(data):
    rows=data['cases'];lookup={(r['cost_model'],r['eps'],r['bundle']):r for r in rows}
    for r in sorted(rows,key=lambda r:r['bundle'].count('+')):
        prefix=(r['cost_model'],r['eps']);methods=r['methods'];obs=set(r['bundle'].split('+'))
        solver=next((m['solver'] for m in methods.values() if 'solver' in m),None)
        own=solver['bound'] if solver else methods['Iterative-1Hit-Benders']['lower_bound']
        feasible=[m['verification']['cost'] for m in methods.values() if m['verification']['certified']==m['verification']['obligations']]
        incumbent=min(feasible);raw=math.ceil(own-1e-6);base=incumbent if solver and solver['status']=='Optimal' else raw
        subset=[v['tightest_valid_lower_bound'] for (c,e,b),v in lookup.items() if (c,e)==prefix and set(b.split('+'))<obs]
        lb=max([base]+subset);assert lb<=incumbent
        r.update(raw_solver_status=solver['status'] if solver else None,raw_solver_dual_bound=solver['bound'] if solver else None,
                 tightest_valid_lower_bound=lb,feasible_upper_bound=incumbent,proven_optimal=lb==incumbent,
                 optimality_by_inclusion=lb==incumbent and base<lb)
        for item in methods.values():
            z=item['verification'];item.update(reference_cost=lb,reference_type='OPT' if lb==incumbent else 'valid_lower_bound',
                    feasible_cost_ratio=(z['cost']/lb if lb else 1.) if z['certified']==z['obligations'] else None)
    return data
if __name__=='__main__':
    data=json.loads(P.read_bytes());P.write_text(json.dumps(propagate(data),separators=(',',':')))

