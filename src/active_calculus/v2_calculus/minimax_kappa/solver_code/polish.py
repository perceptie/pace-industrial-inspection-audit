"""Strict replacement for the historical polish pass. Reads staged candidate budgets."""
import json
from pathlib import Path
from recertify_f1 import certify,library
from prepare import read
def run(ds):
    data=json.loads(Path(ds+'_final.json').read_bytes());_,y,m,sets=read(ds)
    lib=library(Path(__file__).with_name('signcell.so'))
    for pair in data['pairs']:
        a,b=[(m[pair[n]]>=.5).astype(int) for n in ('a','b')]
        for sc,table in pair['exclusion'].items():
            row=table['F1'];result=certify(lib,y,a,b,sets[sc],row['kappa'])
            row.update(kappa=result['after'],status=result['status'],rational_sign_search=result)
    Path(ds+'_polished.json').write_text(json.dumps(data,separators=(',',':')))
if __name__=='__main__':
    for dataset in ('inspec','MPDD','AeBAD'):run(dataset)
