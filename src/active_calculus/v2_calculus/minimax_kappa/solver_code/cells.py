import ctypes,itertools,time,json,sys
from pathlib import Path
import numpy as np
from prepare import read
from screen import screen
from fworld import I,ia
from analyze import status
fn=ctypes.CDLL(str(Path(__file__).with_name('signcell.so'))).signcell;fn.argtypes=[I,ia,ia,ia,I,I,I,ia];fn.restype=I
def init(y,A,B,s):
    codes=(4*y+2*A+B).astype('i4');hist=np.stack([np.bincount(x,minlength=8) for x in codes]).astype('i4')
    t,n=np.unique(codes[:,s].T,axis=0,return_counts=True);t=np.ascontiguousarray(t);n=n.astype('i4');nodes=np.zeros(1,'i4')
    def test(i,j,limit):
        r=fn(len(n),t.ravel(),n,hist.ravel(),i,j,limit,nodes)
        return {0:-1,1:1,-1:0}[r],nodes[0]
    return test

def run(ds):
    from recertify_f1 import certify,library
    lib=library(Path(__file__).with_name('signcell.so'));_,y,m,sets=read(ds)
    d=json.loads(Path(ds+'_screened.json').read_bytes())
    for pair in d['pairs']:
        A,B=[(m[pair[k]]>=.5).astype(int) for k in ('a','b')]
        for scope,tab in pair['exclusion'].items():
            row=tab['F1'];result=certify(lib,y,A,B,sets[scope],row['kappa'])
            row.update(kappa=result['after'],status=result['status'])
    Path(ds+'_cells.json').write_text(json.dumps(d,separators=(',',':')))
def verify():
    rng=np.random.default_rng(77)
    for i in range(30):
        y=np.r_[np.zeros(6,int),np.ones(5,int)];A,B=rng.integers(0,2,(2,5,len(y)));s=rng.random(len(y))<.8
        test=init(y,A,B,s)
        for a in range(min(4,sum(y*s))+1):
            for b in range(min(3,sum((1-y)*s))+1):
                flip=False
                for pp in itertools.combinations(np.flatnonzero(y*s),a):
                    for nn in itertools.combinations(np.flatnonzero((1-y)*s),b):
                        z=np.ones(len(y),int);z[list(pp+nn)]=0
                        f=lambda m:2*(m@(y*z))/(z@y+m@z)
                        from recertify_f1 import gap
                        if gap(y,A,B,list(pp+nn))<0:flip=True;break
                    if flip:break
                assert test(a,b,100000)[0]==(-1 if flip else 1)
if __name__=='__main__':
    verify()
    for ds in ('inspec','MPDD','AeBAD'):run(ds)

