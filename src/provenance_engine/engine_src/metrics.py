"""Exact scoring from multiplicity-weighted unit signatures and independent centered covariance checks."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import sqrt
def auc(hist):
    n0,n1=(sum(h.values()) for h in hist)
    if not n0*n1:return None
    prior=0;twice=0
    for s in sorted(hist[0].keys()|hist[1].keys()):
        a=hist[0][s];b=hist[1][s]
        twice+=b*(2*prior+a);prior+=a
    return F(twice,2*n0*n1)
def ba(hist,thr):
    if not all(sum(h.values()) for h in hist):return None
    return sum(F(sum(w for s,w in h.items() if int(s>=thr)==y),sum(h.values())) for y,h in enumerate(hist))/2
def exact(terms,threshold=4,tie=0):
    # Each row (label, sorted score/count pairs) appears frequency times.
    frames=[Counter(),Counter()];balanced=[Counter(),Counter()];units=[Counter(),Counter()];votes=[Counter(),Counter()]
    for (y,h),freq in terms.items():
        if not freq:continue
        m=sum(c for _,c in h);pos=sum(c for s,c in h if s>=threshold)
        avg=F(sum(s*c for s,c in h),m)
        units[y][avg]+=freq;votes[y][int(2*pos>m or (2*pos==m and tie))]+=freq
        for s,c in h:
            frames[y][s]+=freq*c;balanced[y][s]+=F(freq*c,m)
    scores=dict(unit_ba=ba(units,threshold),frame_ba=ba(frames,threshold),ub_frame_ba=ba(balanced,threshold),majority_unit_ba=ba(votes,1),unit_auroc=auc(units),frame_auroc=auc(frames),ub_frame_auroc=auc(balanced))
    return {k:None if v is None else str(v) for k,v in scores.items()}
def uniform_terms(u,s):
    import numpy as np
    starts=np.cumsum(u['m'],dtype=np.int64)-u['m']
    sample=s[starts]
    if not np.array_equal(s,np.repeat(sample,u['m'])):raise ValueError('scale profile requires unit-constant scores')
    return Counter({(int(y),((int(p),int(m)),)):int(f) for (y,p,m),f in zip(*np.unique(np.column_stack((u['y'],sample,u['m'])),axis=0,return_counts=True))})
def theory(terms,score,threshold=4,tie=0):
    entries=[[],[]]
    for (y,h),f in terms.items():
        if f:entries[y].append((sum(c for s,c in h),h,f))
    ns=[sum(e[2] for e in v) for v in entries];means=[F(sum(m*f for m,h,f in v),n) for v,n in zip(entries,ns)]
    var_m=[sum(f*(m-mean)**2 for m,h,f in v)/n for v,mean,n in zip(entries,means,ns)]
    cov_b=F();env_b=0.;gap=F();ba_cauchy=[]
    # Accumulate squared pair terms by unit score histogram, independently of rank-sum scorer.
    for y,group in enumerate(entries):
        mu=means[y];n=ns[y]
        good=lambda m,h:F(sum(c for s,c in h if int(s>=threshold)==y),m)
        acc=sum(f*good(m,h) for m,h,f in group)/n
        cov=sum(f*(m-mu)*(good(m,h)-acc) for m,h,f in group)/n
        var_z=sum(f*(good(m,h)-acc)**2 for m,h,f in group)/n
        ba_cauchy.append(dict(covariance=str(cov),multiplicity_variance=str(var_m[y]),correctness_variance=str(var_z),squared_inequality=cov**2<=var_m[y]*var_z))
        cov_b+=cov/mu/2;env_b+=sqrt(float(var_m[y]*acc*(1-acc)))/float(mu)/2
        for m,h,f in group:
            pos=sum(c for s,c in h if s>=threshold)
            pred=int(2*pos>m or (2*pos==m and tie))
            gap+=F(f,2*n)*(int(pred==y)-good(m,h))
    norm=means[0]*means[1];pairs=ns[0]*ns[1]
    # Center pair masses via signed score histograms, factorized over the product measure.
    mass_hist=[];unit_hist=[]
    for group in entries:
        mh=Counter();uh=Counter()
        for m,h,f in group:
            for s,c in h:mh[s]+=f*c;uh[s]+=F(f*c,m)
        mass_hist.append(mh);unit_hist.append(uh)
    cov_a=F()
    for p in unit_hist[1]:
        for q in unit_hist[0]:
            kernel=F((p>q)*2+(p==q),2)
            cov_a+=kernel*(mass_hist[1][p]*mass_hist[0][q]-norm*unit_hist[1][p]*unit_hist[0][q])
    cov_a/=pairs*norm
    types=[]
    for group in entries:
        kernels=Counter()
        for m,h,f in group:kernels[tuple((s,F(c,m)) for s,c in h)]+=f
        types.append(kernels)
    second=F();mean_k=F(score['ub_frame_auroc'])
    for pos,npos in types[1].items():
        for neg,nneg in types[0].items():
            mean=sum(w*z*F(2*(p>q)+(p==q),2) for p,w in pos for q,z in neg)
            second+=F(npos*nneg,pairs)*(mean-mean_k)**2
    obs_b=F(score['frame_ba'])-F(score['ub_frame_ba']);obs_a=F(score['frame_auroc'])-F(score['ub_frame_auroc'])
    env_a_sq=((1+var_m[0]/means[0]**2)*(1+var_m[1]/means[1]**2)-1)/4
    return dict(ba_delta=str(obs_b),auc_delta=str(obs_a),ba_residual=str(obs_b-cov_b),auc_residual=str(obs_a-cov_a),
                majority_residual=str(F(score['majority_unit_ba'])-F(score['ub_frame_ba'])-gap),majority_gap=str(gap),
                ba_envelope=env_b,ba_classwise_cauchy=ba_cauchy,auc_pair_kernel_variance=str(second),auc_cauchy_squared=str(4*env_a_sq*second),
                auc_envelope=sqrt(float(env_a_sq)),envelopes_hold=all(x['squared_inequality'] for x in ba_cauchy) and obs_a**2<=4*env_a_sq*second<=env_a_sq)

