from single_repair import *
def main():
    assert len(json.loads((ROOT/'small.json').read_text()))==30
    e=.005;tag='uniform';c=np.ones(len(ids),'i');tau=Fraction(1,10**9)-frac(e)
    root=ROOT/'work/repair';root.mkdir(parents=True,exist_ok=True)
    for o in bundles['BA']:
        path=root/(tag+'_'+str(e)+'_single_'+key(o).replace('/','-')+'.json')
        if path.exists():continue
        x=greedy([o],c,float(tau));s=compact(o,c,tau,x);s['verification']=checked([o],s['x'],c,tau)
        s['formulation']='Single-BA equivalent multiplicity-binary threshold cuts, original site indices restored.'
        assert s['status']=='Optimal' and s['verification']['certified']==1
        save(path,s)
if __name__=='__main__':main()
