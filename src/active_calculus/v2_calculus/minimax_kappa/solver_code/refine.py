import json,sys,time
from pathlib import Path
import numpy as np
from prepare import read
from fworld import FWorld,tighten
from milp import kappa_auc
from auc import kernel
from analyze import status
def refine(ds):
    u,y,mm,ss=read(ds);res=json.loads(Path(ds+'_results.json').read_text())
    for j,rec in enumerate(list(res['single_models'].values())+res['pairs']):
        a,b=rec['a'],rec['b'];A=mm[a];B=mm[b] if b else np.zeros_like(A)
        h=(A>=.5).astype(int);g=(B>=.5).astype(int)
        for key,s in ss.items():
            old=rec['exclusion'][key]['F1']
            world=FWorld(y,h,g,s,False)
            r=tighten(world,old.get('kappa'),old['budgets'],node_budget=50000)
            if not b:r={k:v for k,v in r.items() if k not in ('kappa','status')}
            rec['exclusion'][key]['F1']=r
            auc=rec['exclusion'][key].get('AUROC',{})
            if auc.get('status')=='bounded':
                H=kernel(y,A)-kernel(y,B)
                k,info=kappa_auc(H if H.sum()>0 else -H,s[y==1],s[y==0],auc['kappa'],12.)
                status(auc,k);auc['milp_refine']=info
        for key,gg in res['graph_components'].items():
            world=FWorld(y,h,g,gg,True);r=tighten(world,None,{},True,node_budget=50000)
            if not b:r={k:v for k,v in r.items() if k not in ('kappa','status')}
            rec['merge'][key]['F1']=r
        print(ds,j,flush=True)
    Path(ds+'_refined.json').write_text(json.dumps(res,separators=(',',':'),allow_nan=False))
if __name__=='__main__':refine(sys.argv[1])

