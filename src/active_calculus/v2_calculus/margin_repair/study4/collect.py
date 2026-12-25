from support import *
def collect_b():
    from part_b import ob,sg,full,checked,src,onehit,greedy
    cases=[];synt=[];sums=[]
    sdir=ROOT/'work'/'synthetic'
    for f in sorted(sdir.glob('*.json')):synt.append(json.loads(f.read_text()))
    assert len(synt)==50
    for k,m in itertools.product((10,25,50),(100,383)):
        rr=[x for x in synt if (x['K'],x['M'])==(k,m)];pro=[r for r in rr if r['exact']['status']=='Optimal']
        p=dict(K=k,M=m,n=len(rr),proven=len(pro),exact_ms=stats(r['exact']['runtime_ms'] for r in rr))
        for name in ('greedy','union'):
            p[name+'_ms']=stats(r[name+'_ms'] for r in rr)
            ratios=[r[name]/r['exact']['incumbent'] for r in pro]
            p[name+'_proven_ratio_mean']=np.mean(ratios).item() if ratios else None;p[name+'_proven_ratio_max']=max(ratios,default=None)
            bounds=[r[name]/r['exact']['bound'] for r in rr if r['exact']['bound'] and r['exact']['bound']>0]
            p[name+'_ratio_bound_max']=max(bounds,default=None)
        sums.append(p)
    uniform=onehit(np.ones(len(ids),'i'),src['witnesses'])
    for e in EPS:
        for tag in ('realistic','uniform'):
            rows=json.loads((ROOT/'work'/f'case_{tag}_{e}.json').read_text())
            cost=np.array(src['costs'] if tag=='realistic' else [1]*len(ids));tau=Fraction(1,10**9)-frac(e)
            fullbundle=rows['BA+Brier+F1'];by_single={}
            for o in ob:
                xx=greedy([o],cost,float(tau));z=checked([o],xx,cost,tau);assert z['certified']==1;by_single[key(o)]=z
            union=sorted(set().union(*(z['x'] for z in by_single.values())));assert union==fullbundle['Uncoupled-Greedy-Union']['verification']['x']
            fullbundle['Uncoupled-Greedy-Union']['greedy_components']=by_single
            for step in fullbundle['Iterative-1Hit-Benders']['history']:
                step['repair_audit']=checked(ob,step['x'],cost,tau)
            for b,rec in rows.items():
                exact_solver=next((v for k,v in rec.items() if k.startswith('Exact-')),None)
                if exact_solver:
                    d=exact_solver['solver'];feas=exact_solver['verification']
                    proven=d['status']=='Optimal' and feas is not None and feas['certified']==feas['obligations']
                    ref=feas['cost'] if proven else d['bound'];kind='OPT' if proven else 'dual_bound'
                else:
                    joint=rows['BA+Brier']['Exact-Joint-MILP']['solver']['bound']
                    ref=max(joint or 0,rec['Iterative-1Hit-Benders']['lower_bound']);kind='dual_bound'
                for method,v in rec.items():
                    if method=='Naive-1Hit-SetCover' and tag=='uniform':
                        assert v['verification']['x']==uniform['x'];v['method_ms']=uniform['runtime_ms']
                    z=v['verification'];ok=z and z['certified']==z['obligations']
                    v['reference_type']=kind;v['reference_cost']=ref
                    v['feasible_cost_ratio']=((z['cost']/ref if ref else (1. if z['cost']==0 else None)) if ok and ref is not None else None)
                cases.append(dict(eps=e,cost_model=tag,bundle=b,methods=rec))
    nom={key(o):str(exact(o,sg[o],full)) for o in ob}
    save('part_b_margin_repair.json',dict(obligations=[key(o) for o in ob],winner_direction={key(o):sg[o] for o in ob},positive_nominal_rational=nom,suspect_indices=ids.tolist(),suspect_units=[units[i] for i in ids],realistic_costs=src['costs'],data='One-sided nominal winner preservation. tau=-eps+1e-9. Report actual certification counts for every solution. Negative dual gaps are not clipped.',cases=cases,synthetic=synt,synthetic_summary=sums,synthetic_design='strictly positive background 1, with regional and sparse long-range positive increments; 9,9,8,8,8,8 instances in lexicographic K,M order. 11% regional weighted-sum quota. 600 s joint solver budget. Proven ratios conditional on exact status. Full generators and seeds in synthetic.py.'))

if __name__=='__main__':
    collect_b()
    from r1_bounds import propagate
    out=ROOT/'part_b_margin_repair.json'
    save(out,propagate(json.loads(out.read_bytes())))
