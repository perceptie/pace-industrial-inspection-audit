from support import *
def enrich():
    p=ROOT/('part_c_anytime_robot_pareto_'+os.environ['RHO']+'.json');c=json.loads(p.read_text());rows=c['rows'];pol=sorted({r['policy'] for r in rows});closed='PACE-VoI-ClosedLoop'
    comparisons=[];frontiers=[]
    for rt,e in itertools.product((0.,.15,.30),list(map(str,EPS))):
        rr={(r['policy'],r['seed']):r for r in rows if r['retry']==rt}
        means={}
        for model in pol:
            costs=np.array([rr[model,i]['cost'] for i in range(20)])
            b=np.array([rr[model,i]['epsilon'][e]['BA_auc_pct'] for i in range(20)])
            sc=np.array([rr[model,i]['epsilon'][e]['scene_auc_pct'] for i in range(20)])
            means[model]=np.array([-costs.mean(),b.mean(),sc.mean()])
            if model==closed:continue
            main=[rr[closed,i] for i in range(20)];cb=np.array([r['epsilon'][e]['BA_auc_pct'] for r in main]);cs=np.array([r['epsilon'][e]['scene_auc_pct'] for r in main]);cc=np.array([r['cost'] for r in main])
            comparisons.append(dict(retry=rt,eps=float(e),reference=model,full_minus_reference=dict(total_cost=stats(cc-costs),BA_auc_pp=stats(cb-b),scene_auc_pp=stats(cs-sc)),seeds_full_weakly_dominates_strict_some=int(sum((cc<=costs+1e-8)&(cb>=b-1e-10)&(cs>=sc-1e-10)&((cc<costs-1e-8)|(cb>b+1e-10)|(cs>sc+1e-10))))))
        front=[p for p in pol if not any(np.all(v>=means[p]-1e-9) and np.any(v>means[p]+1e-9) for q,v in means.items() if q!=p)]
        frontiers.append(dict(retry=rt,eps=float(e),nondominated_on_mean_cost_BA_auc_scene_auc=front))
    c['paired_comparisons']=comparisons;c['pareto_frontiers']=frontiers;save(p,c)
if __name__=='__main__':enrich()
