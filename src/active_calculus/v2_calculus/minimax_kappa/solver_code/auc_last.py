from auc import kernel
from milp import kappa_auc
from prepare import read
import json
u,y,m,sets=read('inspec');a,b=list(m)[-2:];h=kernel(y,m[a])-kernel(y,m[b]);s=sets['all']
k,info=kappa_auc(h if h.sum()>0 else -h,s[y==1],s[y==0],[194,195],100.)
json.dump(dict(a=a,b=b,kappa=k,info=info),open('auc_last.json','w'))

