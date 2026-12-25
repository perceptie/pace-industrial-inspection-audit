from metrics import *
import ctypes,sys,os
from numpy.ctypeslib import ndpointer
B=10000;seed=20261201
def boot(d,rule,W,needrank):
    y,p,w,uid=d.distribution(rule)
    pred=p>=.5
    z=np.stack([w*pred*y,w*pred*(1-y),w*(~pred)*y,w*(~pred)*(1-y),w*(p-y)**2]+
               [w*(p-y)*(np.minimum((bins*p).astype(int),bins-1)==i) for bins in (10,15) for i in range(bins)])
    design=np.stack([np.bincount(uid,weights=row,minlength=d.n) for row in z],axis=1)
    vals=W@design
    t,f,n,s,b=vals[:,:5].T
    sm=t+f+n+s
    out=dict(BA=.5*(t/(t+n)+s/(s+f)),F1=2*t/(2*t+f+n),Precision=t/(t+f),Brier=b/sm,ECE10=np.abs(vals[:,5:15]).sum(1)/sm,ECE15=np.abs(vals[:,15:30]).sum(1)/sm)
    if needrank:
        o=np.argsort(-p,kind='stable');pp=p[o]
        rr=np.empty((len(W),2))
        lib.ranks(len(W),d.n,len(p),W,uid[o].astype('i4'),y[o].astype('u1'),w[o],np.r_[pp[1:]!=pp[:-1],True].astype('u1'),rr)
        out['AUROC'],out['AP']=rr.T
    return out
def interval(v):
    assert np.all(np.isfinite(v))
    return np.quantile(v,[.025,.975]).tolist()
def signci(c):return 1 if c[0]>0 else -1 if c[1]<0 else 0
if __name__=='__main__':
    b=json.load(open('b_base.json'));groups,ref=load();lib=ctypes.CDLL(str(Path('ranks.so').absolute()))
    lib.ranks.argtypes=[ctypes.c_int]*3+[ndpointer(dtype=x,flags='C_CONTIGUOUS') for x in ['u2','i4','u1','f8','u1','f8']]
    lib.ranks.restype=None
    anyd=Dataset(groups[('official',next(iter(b['five_seed_means']['official'])),42)],ref)
    rng=np.random.default_rng(seed)
    W=np.zeros((B+1,anyd.n),'u2');W[0]=1
    for y in [0,1]:
        idx=np.flatnonzero(anyd.yu==y)
        W[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
        assert (W[:,idx].sum(1)==len(idx)).all()
    maxmiss=0.;counts={};allinv={}
    for pr,models in b['five_seed_means'].items():
        inversions=[];counts[pr]={}
        for rule1,rule2 in [(U,E),(R,E),(U,R)]:
            key=rule1+'__to__'+rule2;counts[pr][key]={}
            for k in MET:
                tally=dict(eligible=0,rgb_eligible=0,reversals=0,rgb_reversals=0)
                for a,bb in itertools.combinations(sorted(models),2):
                    if a.split(' / ')[0]==bb.split(' / ')[0]:continue
                    rgb=not any(m.startswith('Leaked-Meta') for m in (a,bb));tally['eligible']+=1;tally['rgb_eligible']+=rgb
                    x=models[a][rule1][k]-models[bb][rule1][k];z=models[a][rule2][k]-models[bb][rule2][k]
                    if x*z<0 and min(abs(x),abs(z))>1e-12:
                        tally['reversals']+=1;tally['rgb_reversals']+=rgb
                        inversions.append(dict(a=a,b=bb,rule1=rule1,rule2=rule2,metric=k,rgb_only=rgb,gap1=x,gap2=z,shift=z-x))
                assert (tally['eligible'],tally['rgb_eligible'])==(43,34)
                counts[pr][key][k]=tally
        result={}
        for model in models:
            for r in [U,R,E]:
                want={v['metric'] for v in inversions if model in (v['a'],v['b']) and r in (v['rule1'],v['rule2'])}
                if not want:continue
                for s in range(42,47):
                    d=Dataset(groups[pr,model,s],ref);assert np.array_equal(d.units,anyd.units) and np.array_equal(d.yu,anyd.yu)
                    z=boot(d,r,W,bool(want&{'AUROC','AP'}))
                    for k in z:
                        maxmiss=max(maxmiss,abs(z[k][0]-b['per_seed_scores'][pr][model][str(s)][r][k]))
                    for k in want:
                        key=(model,r,k)
                        if key not in result:result[key]=np.zeros(B)
                        result[key]+=z[k][1:]/5
        for v in inversions:
            a,bb,k,r,t=(v[x] for x in ['a','b','metric','rule1','rule2'])
            g1=result[a,r,k]-result[bb,r,k];g2=result[a,t,k]-result[bb,t,k]
            v['gap1_CI95']=interval(g1);v['gap2_CI95']=interval(g2);v['shift_CI95']=interval(g2-g1)
            v['opposite_within_rule_CIs_exclude_zero']=signci(v['gap1_CI95'])*signci(v['gap2_CI95'])==-1
            v['shift_CI_excludes_zero']=bool(signci(v['shift_CI95']))
            single=b['per_seed_scores'][pr]
            def same(s):
                x=single[a][str(s)][r][k]-single[bb][str(s)][r][k]
                y=single[a][str(s)][t][k]-single[bb][str(s)][t][k]
                return x*v['gap1']>0 and y*v['gap2']>0 and min(abs(x),abs(y))>1e-12
            v['same_oriented_seed_reversals']=sum(same(s) for s in range(42,47))
        allinv[pr]=inversions
        print(pr,len(inversions),maxmiss,flush=True)
    assert maxmiss<1e-12
    b.update(bootstrap={'draws':B,'rng_seed':seed,'rng':'NumPy default_rng PCG64; multinomial release-unit counts stratified on y with original per-class counts','pairing':'same draw for every model, seed, rule, and both evaluation populations; five seed scores averaged within each draw; all views from each sampled unit kept together','interval':'pointwise paired percentile 2.5%/97.5% with linear quantile, conditional on fixed five fitted seeds; post-screen, no multiplicity adjustment or physical-site reclustering','bootstrap_kernel_point_check_max_residual':maxmiss,'tolerance':1e-12,'gaps':'raw score of model a minus b, both ECE and Brier lower is better. Shift is gap2-gap1.'},inversion_counts=counts,strict_inversions=allinv)
    dump('exp_b_multimetric_distortion.json',b)
