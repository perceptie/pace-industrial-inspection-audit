from part_b import *
tag='uniform';e=0.;c=np.ones(len(ids),'i');obs=bundles['BA+Brier'];ft=Fraction(1,10**9);ta=float(ft)
s=json.loads((ROOT/'compact_uniform_0.0.json').read_text())
assert s['status']=='Optimal' and s['gap']==0 and s['verification']['certified']==s['verification']['obligations']
lb=s['verification']['cost'];model=build(constraint_rows(obs),c,ta);model.row(lb,np.inf,[(i,1.) for i in range(len(c))]);x=greedy(obs,c,ta)
ans=solve(model,len(c),600,x);ans['verification']=checked(obs,ans['x'],c,ft);ans['valid_objective_cut_from_optimal_BA_subset']=lb
save('joint_strengthened_uniform_0.0.json',ans)
