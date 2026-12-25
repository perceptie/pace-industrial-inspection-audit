import collections
import ctypes
import itertools
from numpy.ctypeslib import ndpointer
from runtime import *
import metrics as mt
import bootstrap as bs

def ci(x):
    finite=np.isfinite(x)
    return dict(n_defined=int(finite.sum()),ci95=np.quantile(x[finite],[.025,.975]).tolist() if finite.any() else None)

def mean_safe(x):
    return float(np.mean(x)) if all(k is not None for k in x) else None

def analyze():
    so=OUT/'code'/'ranks.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(OUT/'code'/'ranks.cpp'),'-o',str(so)],check=True)
    bs.lib=ctypes.CDLL(str(so))
    bs.lib.ranks.argtypes=[ctypes.c_int]*3+[ndpointer(dtype=x,flags='C_CONTIGUOUS') for x in ['u2','i4','u1','f8','u1','f8']]
    bs.lib.ranks.restype=None
    panel=OUT/'panels'/'expanded'/'exp2a_per_view_predictions.jsonl.gz'
    groups=collections.defaultdict(dict)
    ref={}
    with gzip.open(panel,'rt') as fp:
        for r in map(json.loads,fp):
            model=r['model']+' / '+r['loss']
            pr=r['protocol']
            g=groups[pr,model,r['seed']]
            assert r['path'] not in g
            g[r['path']]=r['prob']
            assert ref.setdefault(r['path'],(r['unit'],r['label'],r['scene']))==(r['unit'],r['label'],r['scene'])
            if pr.startswith('loso_'):
                p=groups['loso_pooled',model,r['seed']]
                assert r['path'] not in p
                p[r['path']]=r['prob']
    assert len(ref)==1250 and len(groups)==380
    ident={}
    measures={}
    identities_by_metric={}
    decomposition=collections.defaultdict(lambda:collections.defaultdict(dict))
    decomposition_residual=0.
    per_seed=collections.defaultdict(lambda:collections.defaultdict(dict))
    res=0.
    for (pr,m,s),g in groups.items():
        d=mt.Dataset(g,ref)
        resid=mt.identities(d)
        ident[f'{pr}|{m}|{s}']=resid
        # The measure change from a uniform unit and uniform member view to a
        # uniform frame has density m_u / mean(m). Check per metric on both laws.
        rv=d.w/d.n
        frame=rv*(d.m[d.uid]/d.m.mean())
        direct=mt.stats(d.y,d.p,np.ones(len(d.p)))
        recon=mt.stats(d.y,d.p,frame)
        rr={k:(abs(direct[k]-recon[k]) if direct[k] is not None else None) for k in mt.MET}
        identities_by_metric[f'{pr}|{m}|{s}']=rr
        res=max(res,*[v for v in [*resid.values(),*rr.values()] if v is not None])
        if pr in ('official','loso_pooled'):
            assert set(g)==set(ref)
            per_seed[pr][m][s]={r:mt.metric(d,r) for r in mt.RULES}
            mixtures={}
            for cond,rule in [('unit',mt.R),('frame',mt.E)]:
                y,p,mass,_=d.distribution(rule)
                for prev_name,prev in [('unit',d.yu.mean()),('frame',d.y.mean())]:
                    weighted=mass*np.where(y,prev/mass[y==1].sum(),(1-prev)/mass[y==0].sum())
                    mixtures[cond,prev_name]=mt.stats(y,p,weighted)
            parts={}
            for key in mt.MET:
                v=[mixtures[t][key] for t in [('unit','unit'),('unit','frame'),('frame','unit'),('frame','frame')]]
                pooled=per_seed[pr][m][s][mt.U][key]
                if pooled is None or any(z is None for z in v):
                    parts[key]=None
                    continue
                uu,uf,fu,ff=v
                ag=uu-pooled
                prev_effect=((uf-uu)+(ff-fu))/2
                cond_effect=((fu-uu)+(ff-uf))/2
                parts[key]=dict(aggregation=ag,shapley_prevalence=prev_effect,shapley_conditional=cond_effect,
                                prevalence_first=uf-uu,conditional_after_prevalence=ff-uf,conditional_first=fu-uu,prevalence_after_conditional=ff-fu)
                observed=per_seed[pr][m][s][mt.E][key]-pooled
                decomposition_residual=max(decomposition_residual,abs(observed-ag-prev_effect-cond_effect))
            decomposition[pr][m][s]=parts
    assert max(res,decomposition_residual)<1e-12,(res,decomposition_residual)
    d=mt.Dataset(next(g for (pr,m,s),g in groups.items() if pr=='official'),ref)
    rng=np.random.default_rng(20261201)
    W=np.zeros((10001,d.n),'u2')
    W[0]=1
    for y in (0,1):
        ix=np.flatnonzero(d.yu==y)
        W[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=10000)
    all_inv={};means={};shifts={};profile={};eq=0.
    for pr,ms in per_seed.items():
        samples={}
        means[pr]={}
        shifts[pr]={}
        for m,seeds in ms.items():
            means[pr][m]={}
            for rule in [mt.U,mt.R,mt.E]:
                arr={k:np.zeros(10001) for k in mt.MET}
                for s in SEEDS:
                    dd=mt.Dataset(groups[pr,m,s],ref)
                    assert np.array_equal(dd.units,d.units) and np.array_equal(dd.yu,d.yu)
                    with np.errstate(invalid='ignore',divide='ignore'):
                        z=bs.boot(dd,rule,W,True)
                    for k in mt.MET:
                        v=seeds[s][rule][k]
                        if v is None: assert np.isnan(z[k][0])
                        else: eq=max(eq,abs(v-z[k][0]))
                        arr[k]+=z[k]/5
                means[pr][m][rule]={k:(float(v[0]) if np.isfinite(v[0]) else None) for k,v in arr.items()}
                samples[m,rule]=arr
            shift={}
            for k in mt.MET:
                vec=samples[m,mt.E][k]-samples[m,mt.U][k]
                shift[k]=dict(estimate=float(vec[0]) if np.isfinite(vec[0]) else None,**ci(vec[1:]))
            shifts[pr][m]=shift
        assert eq<1e-12,eq
        inv=[]
        for a,b in itertools.combinations(sorted(ms),2):
            for r1,r2 in [(mt.U,mt.E),(mt.R,mt.E),(mt.U,mt.R)]:
                for k in mt.MET:
                    v=samples[a,r1][k]-samples[b,r1][k]
                    w=samples[a,r2][k]-samples[b,r2][k]
                    if v[0]*w[0]<0 and min(abs(v[0]),abs(w[0]))>1e-12:
                        seeds=[]
                        for s in SEEDS:
                            x,y=ms[a][s],ms[b][s]
                            vals=[x[r1][k],y[r1][k],x[r2][k],y[r2][k]]
                            if all(t is not None for t in vals):
                                seeds.append((vals[0]-vals[1])*np.sign(v[0])>1e-12 and (vals[2]-vals[3])*np.sign(w[0])>1e-12)
                        inv.append(dict(a=a,b=b,metric=k,rule1=r1,rule2=r2,gap1=float(v[0]),gap2=float(w[0]),
                                   gap1_interval=ci(v[1:]),gap2_interval=ci(w[1:]),shift_interval=ci((w-v)[1:]),
                                   same_oriented_seed_reversals=int(sum(seeds)),
                                   canonical_pair=not any(m.startswith(('ConvNeXt','Swin','ViT')) for m in (a,b)),
                                   rgb_only=not any(m.startswith('Leaked-Meta') for m in (a,b)),
                                   distinct_method_names=a.split(' / ')[0]!=b.split(' / ')[0]))
        all_inv[pr]=inv
        profile[pr]=dict(all_models=len(ms),rgb_models=len(ms)-1,
                         rgb_pairs=(len(ms)-1)*(len(ms)-2)//2)
        print('distortion',pr,len(inv),profile[pr],eq,flush=True)
    out=dict(method=dict(bootstrap=10000,seed=20261201,pairing='same label-stratified multinomial draw over release units for every rule, seed and model; mean of five fixed seeds',interval='pointwise percentile 95%; n_defined records draws with defined score',score_rules=mt.RULES,
               identity='uniform frame law = uniform-unit/random-view law tilted by m_u/mean(m); eight metrics checked. Crossmultiplied Brier/confusion/ratio residuals supplied separately.'),
             support=dict(units=d.n,views=len(d.p),unit_prevalence=float(d.yu.mean()),frame_prevalence=float(d.y.mean())),
             panels=profile,identity_max_abs=res,bootstrap_kernel_max_abs=eq,
             metric_decompositions_per_seed=decomposition,metric_decomposition_max_residual=decomposition_residual,
             per_metric_density_residuals=identities_by_metric,covariance_identity_residuals=ident,per_seed_scores=per_seed,
             five_seed_means=means,frame_minus_unit_mean=shifts,strict_inversions=all_inv)
    dump(OUT/'forensics'/'exp_b_multimetric_distortion.json',out)
if __name__=='__main__':
    analyze()
