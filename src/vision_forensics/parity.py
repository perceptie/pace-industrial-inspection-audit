import collections
from runtime import *
from fits import CANON
def check():
    result={}
    for m,l in CANON:
        f=OUT/'predictions'/'inspec'/'official'/f'{m}_{l}_42.jsonl.gz'
        r=read(f.with_suffix('').with_suffix('.receipt.json'))
        assert sha(f)==r['evidence_sha256']
        ref=collections.defaultdict(list)
        with gzip.open(f,'rt') as fp:
            for v in map(json.loads,fp): ref[v['unit']].append((v['path'],v['prob']))
        expected=np.array([sum(q for _,q in sorted(ref[u]))/len(ref[u]) for u in sorted(ref)])
        observed=np.array(read(OUT/'causal'/'runs'/f'Parity-Full__{m}__{l}__42.json.gz')['p'])
        assert expected.shape==observed.shape==(810,)
        result[m+' / '+l]=dict(max_abs_prob_diff=float(abs(expected-observed).max()),hard_disagreements=int(((expected>=.5)!=(observed>=.5)).sum()))
    print('full-data parity',result,flush=True)
    assert all(v['max_abs_prob_diff']<=1e-6 and v['hard_disagreements']==0 for v in result.values())
    dump(OUT/'causal'/'parity.json',result)
if __name__=='__main__':check()
