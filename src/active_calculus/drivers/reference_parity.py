from ship import *
r=read(B/'v2_artifact_ref/v2_calculus/active_voi_robots/part_a_eps_active_certification.json.gz')
f=read(O/'E/active_trajectories.json.gz');key=lambda x:(x['regime'],x['seed'],x['objective'],x['eps'],x['policy'])
actual={key(t):t for t in f['runs']};mismatch=[];counts=collections.Counter()
for y in r['runs']:
 k=key(y);x=actual[k]
 wrong=[s for s in set(x)|set(y) if s!='latency_ms' and x.get(s)!=y.get(s)]
 if wrong:mismatch.append(dict(key=k,fields=wrong));counts.update(wrong)
save(O/'E/archived_trajectory_comparison.json',dict(comparison='Original frozen canonical grid compared to freshly recomputed Suite B/C/D/E results. All fields except wall clock latency.',overlap=len(r['runs']),matched=len(r['runs'])-len(mismatch),differing_fields=counts,differences=mismatch))
