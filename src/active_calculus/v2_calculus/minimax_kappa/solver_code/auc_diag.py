from prepare import read
from auc import kernel,one_direction
import numpy as np
u,y,m,s=read('inspec');A,B=list(m.values())[-2:];h=kernel(y,A)-kernel(y,B);h*=np.sign(h.sum())
p,n=h.shape;r=np.ones(p,bool);c=np.ones(n,bool)
low=np.maximum(one_direction(h,r,c),one_direction(h.T,c,r).T)
i,j=np.indices(low.shape);possible=(low<0)&(i+j<=194)
print(p,n,int(possible.sum()),np.where(possible)[0].min(),np.where(possible)[0].max(),np.where(possible)[1].min(),np.where(possible)[1].max())

