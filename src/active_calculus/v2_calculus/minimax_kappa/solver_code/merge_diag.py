from prepare import read
import json,numpy as np
u,y,m,sets=read('inspec');d=json.load(open('inspec_final.json'));groups=[g for g in d['graph_components']['cos97'] if len(g)>1]
for p in d['pairs']:
 if p['merge']['cos97']['F1']['status']=='bounded':
    h=np.r_[m[p['a']]>=.5,m[p['b']]>=.5];cc=[g for g in groups if not np.all(h[:,g]==h[0:1,g])]
    nc=[g for g in groups if np.all(h[:,g]==h[0:1,g]) and not np.all(h[0,g]==y[g])];print(p['a'],p['b'],len(cc),[len(g) for g in nc],flush=True)

