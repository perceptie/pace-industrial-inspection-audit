import json,sys,itertools,time,gzip,collections
from pathlib import Path
import numpy as np
from prepare import read
from solvers import *
from worlds import metrics,merge,missing
from shared_f1 import sharpen
from auc import kernel,cert,exact_enum_rows
from bootstrap import bootstrap
from milp import kappa_auc
def status(r,k):
    r['kappa']=k;r['status']='certified_no_strict_reversal' if k[0] is None else 'exact_finite' if k[0]==k[1] else 'bounded'
def main(ds):
    u,y,models,masks=read(ds);ins=ds=='inspec'
    groups=json.loads(Path('graphs.json').read_text()) if ins else {}
    w=np.ones(len(y))
    for gg in groups.values():assert all(len(set(y[g]))==1 for g in gg)
    res={'units':u,'sets':{k:[u[i] for i in np.flatnonzero(s)] for k,s in masks.items()},'models':list(models),'labels':y.tolist(),'baseline':{m:metrics(y,p,w) for m,p in models.items()},'pairs':[],'single_models':{},'collapse':{},'graph_components':groups}
    for key,gg in groups.items():
        weights=w.copy()
        for g in gg:weights[g]=1/len(g)
        res['collapse'][key]={m:metrics(y,p,weights) for m,p in models.items()}
    boot=bootstrap(y,models) if ins else {}
    hk={m:kernel(y,p) for m,p in models.items()} if ins else {}
    pairs=[(a,b) for a,b in itertools.combinations(models,2) if a.split(' / ')[0]!=b.split(' / ')[0]]
    assert len(pairs)==(43 if ins else 10)
    output=gzip.open(f'{ds}_budget_curves.jsonl.gz','wt',compresslevel=3)
    def curve(rec,metric,scope,outer,inner,kind):
        output.write(json.dumps([rec['a'],rec['b'],kind,scope,metric,outer.tolist(),None if np.array_equal(outer,inner) else inner.tolist()],separators=(',',':'))+'\n')
        return result(outer,inner,rec['b'] is None)
    total_time=collections.Counter()
    for a,b in [(m,None) for m in models]+pairs:
        single=b is None
        A=models[a];B=np.zeros_like(A) if single else models[b]
        ha=(A>=.5).astype(int);hb=(B>=.5).astype(int)
        rec={'a':a,'b':b,'rgb':all(not m.startswith(('Leaked-Meta','Origin-Shortcut')) for m in (a,b) if m),'exclusion':{},'merge':{},'missing':{}}
        if not single and ins:rec['bootstrap']={k:np.quantile(boot[a][k]-boot[b][k],[.025,.975]).tolist() for k in boot[a]}
        contrib={'BA':(ha==y).mean(0)-(0 if single else (hb==y).mean(0)),'Brier':((A-y)**2).mean(0)-(0 if single else ((B-y)**2).mean(0))}
        for key,s in masks.items():
            tab=rec['exclusion'][key]={}
            for met,d in contrib.items():
                tic=time.perf_counter();v=linear(y,d,s,met);total_time[met]+=time.perf_counter()-tic
                tab[met]=curve(rec,met,key,v,v,'exclusion')
            tic=time.perf_counter()
            per=[f1curve(y,x,z,s) for x,z in zip(ha,hb)]
            tab['F1_by_seed']=[result(v,v,single) for v in per]
            outer=np.mean(per,axis=0);inner=f1greedy(y,ha,hb,s)
            if np.all(ha==ha[0]) and np.all(hb==hb[0]):inner=outer.copy()
            else:sharpen(y,ha,hb,s,outer,inner)
            tab['F1']=curve(rec,'F1',key,outer,inner,'exclusion');total_time['F1']+=time.perf_counter()-tic
            if ins:
                tic=time.perf_counter()
                h=hk[a]-(0 if single else hk[b]);r=s[y==1];c=s[y==0];scale=2*len(A)
                out,att=cert(h,r,c,scale);auc=tab['AUROC']=curve(rec,'AUROC',key,out,att,'exclusion')
                if not single and auc['status']=='bounded':
                    k,info=kappa_auc(h if h.sum()>0 else -h,r,c,auc['kappa'],1.)
                    status(auc,k);auc['milp']=info
                if key=='S1':
                    ex,vis,tm=exact_enum_rows(h,r,c,2);auc['exact_budget_2']={'interval':(np.array(ex)/scale).tolist(),'seconds':tm,'subsets_one_class':vis}
                total_time['AUROC']+=time.perf_counter()-tic
        for key,gg in groups.items():
            tab=rec['merge'][key]={}
            for met,d in contrib.items():
                v=merge(y,d,gg,met);tab[met]=curve(rec,met,key,v,v,'merge')
        if ins:
            for setting,positive in [('arbitrary_labels',None),('all_normal',False)]:
                rec['missing'][setting]={}
                for met,v in missing(y,A,None if single else B,171,positive).items():
                    rec['missing'][setting][met]=curve(rec,met,setting,v,v,'missing')
        if single:res['single_models'][a]=rec
        else:res['pairs'].append(rec)
        print(ds,len(res['pairs']),a,b,flush=True)
    res['measured_seconds_all_sets_models_and_pairs']=dict(total_time);output.close()
    Path(ds+'_results.json').write_text(json.dumps(res,separators=(',',':'),allow_nan=False))
if __name__=='__main__':main(sys.argv[1])

