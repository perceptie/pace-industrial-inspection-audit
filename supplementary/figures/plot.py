"""Rebuild the eight statistical figures from the public evidence."""
from pathlib import Path
import itertools as it
import csv, json, gzip
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from case_frontier import data_root, frontiers

O=Path(__file__).resolve().parent
R=data_root()
A=R/'suite_a_engine'
V=R/'suite_b_vision'
C=R/'suite_cde_calculus'
N,T,X,G,I='#163C59','#00756D','#B54822','#53697B','#172A37'
L='#DCE5EB'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#8395A1','axes.linewidth':.55,'axes.labelcolor':I,
 'text.color':I,'ytick.color':I,'xtick.color':I,'xtick.labelsize':7.6,'ytick.labelsize':7.6,
 'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.width':.6,'ytick.major.width':.6,
 'legend.frameon':False,'legend.fontsize':7.6,'lines.linewidth':1.45,'pdf.fonttype':42,
 'axes.axisbelow':True,'grid.linewidth':.45,'grid.color':L})
def load(p):
    with gzip.open(p,'rt') if p.suffix=='.gz' else p.open() as f:return json.load(f)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t' if p.suffix=='.tsv' else ','))
def require(x):
    if not x:raise ValueError("Evidence mismatch")
def title(a,s):
    a.set_title(s,loc='left',color=N,fontweight='bold',fontsize=9.1,pad=9)
def save(f,name):
    f.savefig(O/(name+'.pdf'),bbox_inches='tight',pad_inches=.042,metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)
def short(m):
    t=m.split(' / ')[0].replace('ResNet-','R').replace('Frozen-','').replace('MobileNetV3-Large','MobileNet').replace('ConvNeXt-Tiny','ConvNeXt').replace('Swin-Tiny','Swin').replace('ViT-B16','ViT').replace('Unsup-Mahalanobis-R50','Mahalanobis').replace('MV-AttnMIL-R50','MIL')
    return t.replace('-FT',' FT').replace('-LP',' LP')+(' (u)' if 'unit-balanced' in m else '')
scores=load(V/'forensics/exp_b_multimetric_distortion.json')['five_seed_means']['official']
models={short(m):m for m in scores if not m.startswith('Leaked')}
require(len(models)==15)
def score(m,key):
    return (1 if key not in ('Brier','ECE10','ECE15') else -1)*100*np.array([scores[models[m]][r][key] for r in ('unit_mean','unit_random_view','equal_frame')])
def scoring():
    f,ax=plt.subplots(1,4,figsize=(7.28,2.04),gridspec_kw={'width_ratios':[1,1,1,1.24],'wspace':.55})
    examples=[('BA','MIL','R18 LP'),('F1','R18 LP (u)','MobileNet FT'),('Brier','ConvNeXt LP','Swin LP')]
    for a,(metric,m,b),l in zip(ax,examples,'abc'):
        d=score(m,metric)-score(b,metric)
        title(a,'('+l+')  '+metric+(' × 100' if l=='c' else ' (pp)'))
        a.axhline(0,color=G,lw=.75,ls='--')
        a.plot(range(3),d,color=G,lw=1)
        for j,v in enumerate(d):
            a.plot(j,v,'o' if v>0 else 's',color=T if v>0 else X,ms=5)
            a.annotate(f'{v:+.2f}',(j,v),xytext=((-3 if j==0 else 2 if j==1 else 2),(-12 if j==0 and l=='a' else 8 if v>=0 else -12)),textcoords='offset points',ha='center',fontsize=7.3,color=T if v>=0 else X)
        a.set_xticks([0,1,2],['U','R','F'])
        a.set(xlim=(-.44,2.44),ylim=[(-.18,1.78),(-9.5,8.4),(-.33,.45)]['abc'.index(l)])
        a.set_xlabel(m+'\nvs '+b,fontsize=7.4,fontweight='bold',color=N)
        a.spines.left.set_visible(False)
        a.set_yticks([])
    a=ax[-1]
    stats=['Brier','F1','ECE15','ECE10','AP','BA','Precision','AUROC']
    rev=rows(V/'tables/distortion_reversals.tsv')
    for j,s in enumerate(stats):
        changes=np.array([score(m,s)-score(b,s) for m,b in it.combinations(models,2)])
        n=sum(changes[:,0]*changes[:,2]<0)
        tab=sum(r['protocol']=='official' and r['rule1']=='unit_mean' and r['rule2']=='equal_frame' and r['metric']==s and r['rgb_only']=='True' for r in rev)
        require(tab==n)
        a.barh(j,n,height=.59,color=N)
        a.text(n+.55,j,str(n),va='center',fontsize=7.3)
    a.set_yticks(range(8),stats);a.invert_yaxis();a.set_xticks([0,5,10,15]);a.set_xlim(0,19)
    title(a,'(d)  U to F');a.set_xlabel('Reversals per 105')
    a.tick_params(axis='y',length=0)
    save(f,'fig3_scoring')

def retraining():
    rec={(r['regime'],r['name']):r for r in rows(V/'tables/did_exact.tsv') if r['metric']=='BA' and r['panel']=='expanded'}
    order=['FT8','LP5','FT8-LP5']+[models[k] for k in ['R18 FT','R18 FT (u)','R34 FT','R50 FT','MobileNet FT','ConvNeXt FT','Swin FT','ViT FT','R18 LP','R18 LP (u)','ConvNeXt LP','Swin LP','ViT LP','MIL','Mahalanobis']]
    f,ax=plt.subplots(1,3,figsize=(6.08,3.7),sharey=True,gridspec_kw={'wspace':.12})
    for a,reg,letter in zip(ax,['S1','S2','S3'],'abc'):
        a.axvline(0,color=G,lw=.8,ls='--')
        a.axhspan(-.5,2.5,color='#EEF4F7',zorder=-4)
        for y in [2.5,10.5,15.5]:a.axhline(y,color='#BCCAD3',lw=.6)
        for j,key in enumerate(order):
            r=rec[reg,key]
            m,lo,hi=(100*float(r[k]) for k in ('estimate','ci95_low','ci95_high'))
            col=X if j==2 else N if j==0 or 3<=j<11 else T if j==1 or 11<=j<16 else G
            a.plot([lo,hi],[j,j],lw=1,color=col)
            a.plot(m,j,'D' if j<3 else 'o',ms=4 if j<3 else 3.4,color=col)
        a.set_yticks(range(len(order)),[('FT8 − LP5' if o=='FT8-LP5' else short(o)) for o in order])
        a.set_ylim(len(order)-.5,-.5);a.tick_params(axis='y',length=0)
        title(a,'('+letter+')  '+reg)
        a.grid(axis='x');a.spines.left.set_visible(False)
        a.set_xlim(-25,15);a.set_xticks([-20,-10,0,10])
    ax[1].set_xlabel('BA interaction (percentage points)')
    save(f,'fig4_retraining')

def ranking():
    orders=load(C/'expanded_modern_kappa_landscape.json')['orders']
    f,ax=plt.subplots(1,2,figsize=(6.06,3.1),gridspec_kw={'wspace':.13})
    for a,s,l in zip(ax,['S1','S3'],'ab'):
        r=next(r for r in orders if r['dataset']=='inspec' and r['metric']=='BA' and r['scope']==s)
        m=r['nominal_order']
        adj=np.zeros((15,15),bool)
        for i,j in r['strict_hasse_covers']:adj[m.index(i),m.index(j)]=1
        for j in range(15):adj|=adj[:,[j]] & adj[[j],:]
        require(adj.sum()==r['strict_edges'] and not np.tril(adj).any())
        grid=np.where(np.triu(np.ones_like(adj),1),adj.astype(float),np.nan)
        a.imshow(grid,cmap=ListedColormap(['#F8E2D5',T]),vmin=0,vmax=1)
        a.set_xticks(np.arange(15),list(range(1,16)))
        a.set_yticks(np.arange(15),[f'{i+1:2}   '+short(t)+({2:'  (A)',5:'  (B)'}.get(i,'')) for i,t in enumerate(m)] if l=='a' else list(range(1,16)))
        a.tick_params(length=0,labelsize=7.3);a.xaxis.tick_top()
        for v in np.arange(-.5,15,1):
            a.axvline(v,color='white',lw=.85);a.axhline(v,color='white',lw=.85)
        for i,j in zip(*np.where(grid==0)):a.plot(j,i,'x',ms=3.2,color=X,mew=.85)
        a.add_patch(Rectangle((4.50,1.5),1,1,fill=False,edgecolor=N,lw=1.15,zorder=8))
        a.spines[:].set_visible(False)
        title(a,f'({l})  {s}     {int(adj.sum())} strict pairs')
        a.text(.05,.16,'■   Strict lead',color=T,transform=a.transAxes,weight='bold')
        a.text(.05,.075,'×   Lead can be lost',color=X,transform=a.transAxes)
    save(f,'fig5_order')

def frontier():
    vals=np.array(frontiers(R),float)
    f,ax=plt.subplots(2,2,figsize=(6.65,3.72),gridspec_kw={'width_ratios':[1.25,1],'hspace':.86,'wspace':.36})
    for idx,(a,b) in enumerate(ax):
        color=[X,T][idx]; x=vals[:,0];y=100*vals[:,idx+1];start=[0,110][idx];s=slice(start,start+6)
        for z in (a,b):z.axhline(0,ls='--',color=G,lw=.75);z.grid(axis='y')
        a.plot(x,y,color=color);a.set_xlim(-5,388);a.set_ylim(-5.15,.92)
        a.set_xticks([0,100,200,300,383]);a.set_ylabel('BA floor (pp)')
        a.set_xlabel(['Deletion budget B','Confirmed retentions r'][idx])
        title(a,['(a)  Most damaging exclusions','(c)  Best protection at each cost'][idx])
        title(b,['(b)  First defeat','(d)  First positive guarantee'][idx])
        b.plot(x[s],y[s],marker='o',ms=3.5,color=color)
        b.set_xticks(x[s].astype(int));b.set_xlim(start-.31,start+5.31)
        b.set_ylim([(-.21,.425),(-.057,.075)][idx])
        b.set_xlabel(['Deletion budget B','Confirmed retentions r'][idx])
        a.axvline(start+2.5,color=G,lw=.6,ls=':')
        a.plot(start+3,y[start+3],'o',color=color,ms=4)
        for j in (start+2,start+3):
            v=y[j];sgn=1 if v>0 else -1
            b.annotate(f'{v:+.4f}',(j,v),xytext=((-11 if sgn>0 else 14) if idx else (16 if sgn>0 else -16),16*sgn),textcoords='offset points',
              color=N,weight='bold',fontsize=7.2,ha='center',va='center',arrowprops=dict(arrowstyle='-',lw=.5,color=G))
        a.text(.69,.54 if idx==0 else .29,['Three deletions\nreverse the lead','113 locks secure\na positive floor'][idx],transform=a.transAxes,ha='center',color=color,weight='bold')
    save(f,'fig6_frontier')

def costs():
    rr=load(C/'D/part_b_margin_repair.json')['synthetic_summary']
    f,(a,b)=plt.subplots(1,2,figsize=(6.16,2.04),gridspec_kw={'width_ratios':[1.4,1],'wspace':.16},sharey=True)
    for j,r in enumerate(rr):
        for pre,dy,c,m in [('greedy',-.13,T,'o'),('union',.13,X,'s')]:
            u,v=[r[pre+'_proven_ratio_'+k] for k in ('mean','max')]
            a.plot([u,v],[j+dy]*2,color=c,lw=1)
            for val,face in [(v,'white'),(u,c)]:a.plot(val,j+dy,m,color=c,ms=3.8,mfc=face,mew=.8)
        z=r['exact_ms']['mean']/r['greedy_ms']['mean']
        b.barh(j,z,color=N,height=.48)
        b.text(z+18,j,f'{z:.0f}×',va='center',fontsize=7.6)
    a.set_yticks(range(6),[f"K={r['K']}, M={r['M']}" for r in rr]);a.invert_yaxis()
    a.axvline(1,color=G,ls='--',lw=.7);a.set_xlim(.92,3.14)
    a.set_xlabel('Cost / optimum');b.set_xlabel('Mean time ratio')
    for t in (a,b):t.grid(axis='x');t.tick_params(axis='y',length=0);t.spines.left.set_visible(False)
    title(a,'(a)  Mean (filled) to maximum (open)');title(b,'(b)  HiGHS / greedy')
    b.set_xlim(0,920);b.set_xticks([0,250,500,750])
    a.legend(handles=[Line2D([],[],marker=m,color=c,label=l,ms=4) for m,c,l in [('o',T,'Greedy'),('s',X,'Union')]],ncol=2,loc='upper left',bbox_to_anchor=(.17,1.02),borderaxespad=0,handlelength=1.1,columnspacing=.9)
    save(f,'fig7_cost')

def robot():
    f,axes=plt.subplots(2,2,figsize=(6.62,3.39),gridspec_kw={'wspace':.33,'hspace':.66})
    for row,policy in enumerate(['PACE-VoI-ClosedLoop','PACE-Static-Prune']):
        grid=np.zeros((2,3,3))
        for j,rho in enumerate([.5,1.,2.]):
            p=load(C/f'E/robot_pareto_rho_{rho}.json')
            for k,rate in enumerate([0,.15,.30]):
                rr=[r for r in p['rows'] if r['retry']==rate and r['policy']==policy]
                require(len(rr)==20 and all(r['ref_openloop_cost']>0 for r in rr))
                grid[0,j,k]=100*np.mean([1-r['cost']/r['ref_openloop_cost'] for r in rr])
                grid[1,j,k]=np.mean([r['epsilon']['0.01']['relative'][p['relative'].index(.2)][0] for r in rr])
        for j,a in enumerate(axes[row]):
            lo,hi=[(30,40),(0,100)][j]
            cmap=LinearSegmentedColormap.from_list('measure',['#FAFCFD',[N,T][j]])
            a.imshow(grid[j],vmin=lo,vmax=hi,cmap=cmap,aspect='auto')
            for i,k in it.product(range(3),repeat=2):
                v=grid[j,i,k]
                a.text(k,i,(f'{v:.2f}' if not j else f'{v:.0f}')+'%',ha='center',va='center',fontsize=9,weight='bold',color='white' if v>lo+.6*(hi-lo) else I)
            a.set_xticks(range(3),['0%','15%','30%']);a.set_yticks(range(3),['0.5','1','2'])
            a.tick_params(length=0);a.spines[:].set_visible(False)
            for h in [.5,1.5]:a.axhline(h,color='white',lw=2);a.axvline(h,color='white',lw=2)
            if row:a.set_xlabel('Failure probability')
            a.set_ylabel('Rail cost factor')
            title(a,'('+'abcd'[row*2+j]+')  '+['Adaptive','Fixed + pruning'][row]+'   '+['Savings','Leader by 20%'][j])
    save(f,'fig9_patrol')

def scaling():
    f,ax=plt.subplots(1,2,figsize=(6.9,2.25),gridspec_kw={'wspace':.29})
    for i,a in enumerate(ax):
        data=rows(A/f'a{i+1}/cell_statistics.csv')
        data=[r for r in data if (r.get('mode')=='cold_full' if i==0 else r['name'].startswith('synthetic-'))]
        for key,c,m,lab in [('cpp',N,'^','C++20'),('sql',X,'s','SQLite'),('pyshacl' if i else 'python',T,'o','pySHACL' if i else 'Python')]:
            sel=[r for r in data if r['backend']==key]
            require(len(sel)==6)
            x,y,lo,hi=np.array([[float(r[k]) for k in ['units' if i else 'N','seconds_median','seconds_q25','seconds_q75']] for r in sel]).T
            a.errorbar(x,y,yerr=[y-lo,hi-y],color=c,marker=m,ms=4,lw=1.15,capsize=2,label=lab)
        a.set_xscale('log');a.set_yscale('log');a.grid()
        a.set_xlabel('Synthetic units');a.set_ylabel('Elapsed time (s)')
        title(a,['(a)  Two views, eight claims','(b)  Five-layer graph audit'][i])
        a.legend(loc='upper left',handlelength=1.25,borderpad=.2)
    save(f,'figS1_scaling')

def active():
    a=load(C/'E/active_trajectories.json.gz')
    idx=a['obligation_index'].index('1/5/BA')
    f,ax=plt.subplots(1,2,figsize=(6.75,2.3),sharey=True)
    for az,reg in zip(ax,['G3','G4']):
        pts=[]
        for r in a['runs']:
            if (r['regime'],r['objective'],r['policy'],r['eps'])!=(reg,'joint','PACE-VoI-Minimax-eps',.01):continue
            t,v=next((t,v) for t,k,v in r['pair_issuance'] if k==idx)
            vals=[r['events']['joint90'],t]
            pts.append(vals)
            az.plot([0,1],vals,lw=.75,color='#ADBDC8')
            az.plot(0,vals[0],'o',ms=3,color=G)
            az.plot(1,t,'s' if v==2 else '^',ms=4,color=T if v==2 else X)
        require(len(pts)==20 and all(x<y for x,y in pts))
        means=np.mean(pts,axis=0)
        az.plot([0,1],means,color=N,lw=2.4)
        for j,v in enumerate(means):az.text(j+(.07 if j else -.07),v,f'{v:.2f}',ha='left' if j else 'right',va='center',color=N,weight='bold')
        az.set_xticks([0,1],['92 of 102','A vs B']);az.set_xlim(-.38,1.44);az.set_ylim(0,383);az.grid(axis='y')
        title(az,'(a)  G3, similarity' if reg=='G3' else '(b)  G4, uniform')
    ax[0].set_ylabel('Cumulative observations')
    save(f,'figS2_active')

if __name__=='__main__':
    for draw in [scoring,retraining,ranking,frontier,costs,robot,scaling,active]:
        draw()
        print(draw.__name__)
