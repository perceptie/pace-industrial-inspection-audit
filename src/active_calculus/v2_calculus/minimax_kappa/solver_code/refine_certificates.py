"""Tighten unresolved grid certificates using independent integer affine bounds."""
import argparse,ctypes,json
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from recertify_f1 import ROOT,gap,candidate
from exact_anchor import search
def refine(row,data,lib,limit):
    models=data['models'].tolist();y=data['y'].astype(int);p=(data['p']>=.5).astype(int)
    A,B=[p[models.index(row[k])] for k in ('a','b')];mask=data[row['scope']]
    if Q(row['exact_nominal'])<0:A,B=B,A
    lo,hi=row['after'];old=row['before'][1];calls=[]
    if hi is None:
        for k in (old,old+1):
            v,w,n,_=search(lib,y,A,B,mask,k,limit)
            calls.append(dict(budget=k,decision=v,nodes=n))
            if v is False:
                assert gap(y,A,B,w)<0;row['witness_deleted']=w;hi=len(w);row['exact_witness_margin']=str(gap(y,A,B,w));break
            if v is True:lo=max(lo,k+1)
    if hi is not None:
        target=hi-1
        while lo<hi:
            result,w,n,_=search(lib,y,A,B,mask,target,limit)
            calls.append(dict(budget=target,decision=result,nodes=n))
            if result is None:
                if target==lo:break
                target=(lo+target)//2;continue
            if result:
                lo=max(lo,target+1)
                if target<hi-1:break
            else:
                hi=len(w);row['witness_deleted']=w;row['exact_witness_margin']=str(gap(y,A,B,w))
            target=hi-1
    row.update(after=[lo,hi],anchor_calls=calls,status='exact_finite' if lo==hi else 'bounded',
               minimum_proven_margin='0' if any(c['decision'] is True for c in calls) else row['minimum_proven_margin'])
    return row
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--oracle',required=True);ap.add_argument('--limit',type=int,default=250)
    ap.add_argument('--dataset',required=True);args=ap.parse_args()
    records=json.loads(args.input.read_bytes());data=np.load(ROOT/(args.dataset+'.npz'))
    obj=[];lib=ctypes.CDLL(args.oracle)
    for row in records['rows']:
        if row['dataset']!=args.dataset or row['status']!='bounded':continue
        obj.append(refine(row,data,lib,args.limit));print(row['a'],row['b'],row['after'],flush=True)
        args.output.write_text(json.dumps(obj,separators=(',',':')))

