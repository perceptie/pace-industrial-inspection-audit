"""Rebuild all ten PDF plots. PACE_AEI_RESULTS selects the release data directory."""
from collections import Counter
import csv
from fractions import Fraction
import gzip
from itertools import combinations
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
from case_frontier import data_root, frontiers

HERE = Path(__file__).resolve().parent
OUT = Path(os.getenv("PACE_OUTPUT", HERE))
OUT.mkdir(parents=True, exist_ok=True)
ROOT = data_root()
ENGINE, VISION, RANK = [ROOT/x for x in ("suite_a_engine","suite_b_vision","suite_cde_calculus")]
INK, BLUE, RED, TEAL, GREY = "#162C44","#2359AC","#C54920","#007E79","#486076"
GRID, LIGHT, WAKE = "#D5DFE7", "#EFF4F9", "#E4F4F0"
WIDTH = 6.84
mpl.rcParams.update({
    "font.family":"DejaVu Sans","font.size":8,"text.color":INK,"axes.labelcolor":INK,
    "axes.labelsize":8.1,"axes.titlesize":9.1,"axes.titleweight":"bold",
    "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
    "axes.linewidth":.55,"axes.edgecolor":"#93A8B9","grid.color":GRID,"grid.linewidth":.48,
    "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":7.6,"ytick.labelsize":7.6,
    "xtick.major.size":2.4,"ytick.major.size":2.4,"xtick.major.width":.55,"ytick.major.width":.55,
    "xtick.major.pad":3,"ytick.major.pad":3,"legend.frameon":False,"legend.fontsize":7.6,
    "lines.linewidth":1.2,"lines.markersize":4,"pdf.fonttype":42,"ps.fonttype":42,
    "mathtext.fontset":"dejavusans","savefig.facecolor":"white",
})


def obj(file):
    with (gzip.open(file,"rt") if file.suffix==".gz" else file.open()) as fp:
        return json.load(fp)


def records(file):
    with file.open(newline="") as fp:
        return list(csv.DictReader(fp,delimiter="\t" if file.suffix==".tsv" else ","))


def check(value,message):
    if not value:
        raise ValueError(message)


def contrast(rgb):
    # Choose black or white by sRGB luminance for small numbers in a filled cell.
    values=np.array(mpl.colors.to_rgb(rgb))
    light=np.where(values<=.04045,values/12.92,((values+.055)/1.055)**2.4)
    luminance=light @ np.array([.2126,.7152,.0722])
    dark=(luminance+.05)/.05
    white=1.05/(luminance+.05)
    check(max(dark,white)>=4.5,"Unclear text on fill")
    return "black" if dark>=white else "white"


def page(height,width=WIDTH):
    return plt.figure(figsize=(width,height))


def finish(fig,name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    # Check the fixed physical canvas. The output never relies on PDF viewer cropping.
    for item in fig.findobj(mpl.text.Text):
        if item.get_visible() and item.get_text() and not item.get_text().isspace():
            b=item.get_window_extent(renderer)
            if b.xmin < -1 or b.ymin < -1 or b.xmax>fig.bbox.width+1 or b.ymax>fig.bbox.height+1:
                print("Check text bounds",name,item.get_text(),np.round(b.extents,1))
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None,"Creator":"PACE"})
    plt.close(fig)


def panel(fig,x,y,letter,title):
    fig.text(x,y,"("+letter+")  "+title,fontsize=8.8,weight="bold",va="top",color=INK)


def hide(a):
    a.spines[:].set_visible(False)
    a.tick_params(length=0)


def short(text):
    stem,typ=text.split(" / ")
    for a,b in [("MV-AttnMIL-R50","MIL"),("Unsup-Mahalanobis-R50","Mahalanobis"),
                ("ResNet-","R"),("MobileNetV3-Large","MobileNet"),("Frozen-",""),
                ("Swin-Tiny","Swin"),("ConvNeXt-Tiny","ConvNeXt"),("ViT-B16","ViT")]:
        stem=stem.replace(a,b)
    return stem.replace("-LP"," LP").replace("-FT"," FT")+(" (u)" if typ=="unit-balanced" else "")


plan=obj(HERE/"shortlist.json")
order=plan["order"]
models={short(m):m for m in order}
check(len(models)==15,"The figure must contain exactly the RGB configurations")


def measures():
    scores=obj(VISION/"forensics/exp_b_multimetric_distortion.json")["five_seed_means"]["official"]
    def score(m,metric):
        sign=-1 if metric in ("Brier","ECE10","ECE15") else 1
        return 100*sign*np.array([scores[models[m]][k][metric] for k in ("unit_mean","unit_random_view","equal_frame")])
    examples=[("BA","MIL","ConvNeXt FT",[-.02,0,.02,.04],(-.026,.056)),
              ("F1","R18 LP (u)","MobileNet FT",[-6,-3,0,3,6],(-8,7)),
              ("Brier","ConvNeXt LP","Swin LP",[-.2,0,.2],(-.28,.38))]
    fig=page(2.06)
    for k,(metric,m,n,ticks,limits) in enumerate(examples):
        left=(.060,.290,.514)[k]
        a=fig.add_axes([left,.271,.146,.545])
        panel(fig,left-.049,.97,'abc'[k],metric+(" × 100" if k==2 else " (pp)"))
        y=score(m,metric)-score(n,metric)
        a.axhline(0,color=GREY,lw=.85,ls=(0,(3,2)))
        a.plot(range(3),y,color=INK,lw=1.15)
        for j,v in enumerate(y):
            c=TEAL if v>0 else RED
            a.plot(j,v,"o" if v>0 else "s",color=c,ms=5.1,mec="white",mew=.55)
        a.set(xticks=[0,1,2],xticklabels=["U","R","F"],ylim=limits,xlim=(-.25,2.25),yticks=ticks)
        a.grid(axis="y")
        a.spines.left.set_visible(False)
        a.tick_params(axis="y",length=0)
        fig.text(left+.073,.074,m+"\nvs "+n,va="center",ha="center",fontsize=7.6,color=INK)
    rev=records(VISION/"tables/distortion_reversals.tsv")
    labels=["Brier","F1","ECE15","ECE10","AP","BA","Precision","AUROC"]
    counts=Counter(r["metric"] for r in rev if (r["protocol"],r["rule1"],r["rule2"],r["rgb_only"])==
                   ("official","unit_mean","equal_frame","True"))
    a=fig.add_axes([.814,.179,.174,.644])
    panel(fig,.731,.97,"d","Reversals / 105")
    for j,m in enumerate(labels):
        gap=np.array([score(u,m)-score(v,m) for u,v in combinations(models,2)])
        n=int(sum(gap[:,0]*gap[:,2]<0))
        check(n==counts[m],"Pair count mismatch")
        a.barh(j,n,height=.50,color=BLUE)
        a.text(n+.75,j,str(n),va="center",fontsize=7.6)
    a.set(xticks=[0,5,10,15],xlim=(0,19.2),yticks=range(8),yticklabels=labels,ylim=(7.6,-.6))
    a.grid(axis="x")
    a.tick_params(axis="y",length=0)
    a.set_xlabel("U vs F",labelpad=2)
    finish(fig,"fig3_scoring")


def training():
    data={(r["regime"],r["name"]):r for r in records(VISION/"tables/did_exact.tsv")
          if r["metric"]=="BA" and r["panel"]=="expanded"}
    keys=["FT8","LP5","FT8-LP5"]+[models[k] for k in [
        "R18 FT","R18 FT (u)","R34 FT","R50 FT","MobileNet FT","ConvNeXt FT","Swin FT","ViT FT",
        "R18 LP","R18 LP (u)","ConvNeXt LP","Swin LP","ViT LP","MIL","Mahalanobis"]]
    fig=page(3.48)
    for i in range(3):
        x=.163+.282*i
        a=fig.add_axes([x,.148,.260,.774])
        a.axhspan(-.5,2.5,color=LIGHT,zorder=-4)
        a.axvline(0,color=GREY,ls=(0,(3,2)),lw=.84)
        for y in [2.5,10.5,15.5]:
            a.axhline(y,color=GRID,lw=.75)
        with np.load(VISION/"panels/expanded/inspec.npz") as f:
            nflag=int(sum(f["S"+str(i+1)]))
        panel(fig,x,.987,"abc"[i],r"$S_"+str(i+1)+"$  ·  "+str(nflag)+" flagged")
        for j,key in enumerate(keys):
            row=data["S"+str(i+1),key]
            m,lo,hi=(100*float(row[k]) for k in ("estimate","ci95_low","ci95_high"))
            check(-17<lo<=m<=hi<5,"Interaction outside axis")
            c=RED if j==2 else BLUE if j==0 or 3<=j<=10 else TEAL if j==1 or 11<=j<=15 else GREY
            a.plot([lo,hi],[j,j],lw=1.18,color=c,solid_capstyle="round")
            a.plot(m,j,"D" if j<3 else "o",ms=4.4 if j<3 else 3.9,mec="white",mew=.45,color=c)
        a.set(xticks=[-15,-10,-5,0,5],yticks=range(len(keys)),xlim=(-17,5.3),ylim=(17.5,-.5))
        if i==0:
            a.set_yticklabels(["FT8","LP5","FT8 − LP5"]+[short(k) for k in keys[3:]])
            for j,t in enumerate(a.get_yticklabels()):
                if j<3:t.set_weight("bold")
        else:a.set_yticklabels([])
        a.tick_params(axis="y",length=0)
        a.grid(axis="x",lw=.4)
        a.spines.left.set_visible(False)
    fig.text(.568,.022,"BA interaction (percentage points)",ha="center",va="bottom")
    finish(fig,"fig4_retraining")


def ranks():
    data=[r for r in records(HERE/"paired_budgets.csv") if r["dataset"]=="inspec" and r["scope"]=="S3"]
    fig=page(3.00)
    panel(fig,.008,.982,"a","Common test population")
    panel(fig,.577,.982,"b","Reversible comparisons")
    a=fig.add_axes([.198,.072,.333,.764])
    # A strict row-versus-column decision is one upper-triangle entry.
    a.set(xlim=(.45,15.55),ylim=(15.55,.45))
    a.xaxis.tick_top()
    a.set_xticks(range(1,16))
    a.set_yticks(range(1,16),[short(k)+"   "+str(i+1) for i,k in enumerate(order)])
    a.tick_params(labelsize=7.4,pad=2)
    for i,l in enumerate(a.get_yticklabels()):
        if i<3:l.set_weight("bold")
    hide(a)
    full,paired,reversible=0,0,[]
    for r in data:
        i=order.index(r["winner"])+1
        j=order.index(r["other"])+1
        check(i<j,"Changed order")
        if Fraction(r["separate"])>0:
            a.add_patch(Rectangle((j-.42,i-.42),.84,.84,fc=BLUE,ec="none"))
            full+=1
        elif Fraction(r["unrestricted"])>0:
            a.add_patch(Rectangle((j-.42,i-.42),.84,.84,fc="#C0E6DF",ec=TEAL,lw=.5,hatch="///"))
            paired+=1
        else:
            a.plot(j,i,"x",color=RED,ms=4.0,mew=1.15)
            reversible.append((i,j,int(r["kappa"]),int(r["confirmations"])))
    check((full,paired,len(reversible))==(31,40,34),"BA order")
    a.add_patch(Rectangle((3.49,.49),12.02,3.02,fc="none",ec=INK,lw=1.18,clip_on=False))
    for j,(name,mark,col) in enumerate([("Separate bounds (31)","s",BLUE),("Shared only (40)","h",TEAL),("Reversible (34)","x",RED)]):
        y=11.95+j*1.37
        if mark=="h":a.add_patch(Rectangle((.624,y-.39),.78,.78,fc="#C0E6DF",ec=TEAL,lw=.48,hatch="///"))
        else:a.plot(1,y,mark,ms=5.3,color=col,mew=1)
        a.text(1.91,y,name,va="center",fontsize=7.45)
    b=fig.add_axes([.645,.184,.341,.68])
    b.set_xscale("log")
    b.set(ylim=(-8,280),xlim=(.79,308),yticks=[0,50,100,150,200,250])
    b.set_xticks([1,4,10,30,100,250],['1','4','10','30','100','250'])
    b.xaxis.set_minor_locator(NullLocator())
    b.grid()
    b.set_xlabel("Exclusions for defeat (log scale)")
    b.set_ylabel("Minimum confirmations")
    focus={(1,6):(-31,8),(2,4):(12,-4),(3,4):(12,-6),(3,6):(9,13)}
    # Keep the actual logarithmic abscissae, including close pairs. Limit
    # marker diameter by physical separation on the final printed page.
    xy=b.transData.transform([(p[2],p[3]) for p in reversible])*72/fig.dpi
    sep=np.linalg.norm(xy[None,:]-xy[:,None],axis=2)
    np.fill_diagonal(sep,np.inf)
    diam={(i,j):min(3.6 if i<=3<j else 2.95, near-.93)
          for (i,j,_,_),near in zip(reversible,sep.min(axis=1))}
    check(min(diam.values())>=1.56,'Two data symbols are too close')
    for i,j,x,y in sorted(reversible,key=lambda p:-p[0]):
        is_cross=(i<=3<j)
        b.plot(x,y,"o",ms=diam[i,j],mfc=RED if is_cross else "white",
               mec=RED if is_cross else GREY,mew=.55,clip_on=False)
        if (i,j) in focus:
            b.annotate(f"{i} vs {j}",(x,y),xytext=focus[i,j],textcoords="offset points",fontsize=7.55,
                       arrowprops=dict(arrowstyle="-",color=GREY,lw=.6,shrinkA=1.8,shrinkB=3))
    group=sorted(y for i,j,x,y in reversible if x==4)
    check(group==[4,86,91],"Common forward budget")
    for i,y in enumerate(group):
        labelpos=[(2.34,32),(5.9,63),(5.9,111)][i]
        b.annotate(str(y),(4,y),xytext=labelpos,textcoords="data",fontsize=7.1,
                   ha="center",va="center",color=GREY if i==1 else RED,
                   arrowprops=dict(arrowstyle="-",color=GREY,lw=.52,shrinkA=.9,shrinkB=1.85))

    finish(fig,"fig5_ranks")


def budgets():
    sr=frontiers(ROOT)
    n=len(sr)-1
    fig=page(2.79)
    for i,(field,focus,xlab) in enumerate([(1,range(6),"Exclusions"),(2,range(110,116),"Confirmations")]):
        y=np.array([float(r[field])*100 for r in sr])
        base=.585-.471*i
        a=fig.add_axes([.094,base,.415,.31])
        b=fig.add_axes([.668,base,.306,.31])
        panel(fig,.008,base+.405,"ab"[i],xlab)
        a.step(range(n+1),y,color=BLUE if i==0 else TEAL,lw=1.44,where="post")
        a.set(xlim=(0,n),ylim=(-5,.68),xticks=[0,100,200,300,n],yticks=[-4,-2,0])
        a.set_ylabel("BA gap (pp)")
        bounds=[(-.24,.415),(-.052,.063)][i]
        b.set(xticks=list(focus),ylim=bounds,xlim=(min(focus)-.65,max(focus)+.65),
              yticks=[-.2,0,.2,.4] if not i else [-.04,0,.04])
        for k in focus:
            val=y[k]
            check(bounds[0]<val<bounds[1],"Local frontier outside window")
            col=TEAL if val>0 else RED
            b.vlines(k,0,val,color=col,lw=1.7)
            b.plot(k,val,"o" if val>0 else "s",mec="white",mew=.5,ms=4.95,color=col)
        for ax in (a,b):
            ax.axhline(0,color=GREY,ls=(0,(3,2)),lw=.76,zorder=0)
            ax.grid(axis="y")
            ax.spines.left.set_visible(False)
            ax.tick_params(axis="y",length=0)
        cut=next(k for k,v in enumerate(y) if (v<0 if not i else v>0))
        for t in b.get_xticklabels():
            if int(t.get_text())==cut:
                t.set_weight("bold")
                t.set_color(RED if not i else TEAL)
        a.axvspan(min(focus),max(focus),fc=INK,alpha=.12,ec=INK)
        a.annotate(str(cut),xy=(cut,0),xytext=(cut+10,-3.45 if not i else -2.4),
                    color=INK,weight="bold",fontsize=8.3,
                    arrowprops=dict(arrowstyle="-",lw=.72,color=GREY))
        b.text(.49,1.14,"Near zero (pp)",fontsize=8.0,ha="center",transform=b.transAxes)
    finish(fig,"fig6_frontiers")


def conflict():
    fig=page(2.24)
    panel(fig,.009,.975,"a","Correct-count differences")
    panel(fig,.510,.975,"b","Joint lower bound")
    c=plan["top3"]
    with np.load(VISION/"panels/expanded/inspec.npz") as p:
        indices=[list(p["units"]).index(u) for u in c["conflict_ids"]]
        hits=((p["p"]>=.5)==p["y"]).sum(axis=1)
        mat=np.array([hits[list(p["models"]).index(k)] for k in order])[:,indices]
    a=fig.add_axes([.103,.258,.344,.438])
    a.set(xlim=(-.5,2.5),ylim=(1.5,-.5))
    a.set_xticks(range(3),["#"+u[-6:] for u in c["conflict_ids"]])
    a.xaxis.tick_top()
    a.set_yticks([0,1],["2 vs 4","3 vs 6"])
    hide(a)
    for i,row in enumerate([mat[1]-mat[3],mat[2]-mat[5]]):
        for j,v in enumerate(row):
            a.add_patch(Rectangle((j-.47,i-.462),.94,.924,fc="#FAE1D6" if v<0 else "#D3EFE7",ec="none"))
            a.text(j,i,("−" if v<0 else "+")+str(abs(v)),color=RED if v<0 else TEAL,
                   weight="bold",va="center",ha="center",fontsize=11.2)
    for j in range(3):a.add_patch(Rectangle((j-.47,-.462),.94,1.924,ec=GRID,lw=.65,fc="none"))
    b=fig.add_axes([.58,.278,.397,.553])
    b.set(xlim=(-.5,3.5),ylim=(344,361.5),yticks=[346,350,354,358])
    b.axhline(c["quota_bound"],color=GREY,lw=.88,ls=(0,(4,2)))
    b.text(2.83,346.7,"Quota bound",ha="right",va="bottom",fontsize=7.5,color=GREY)
    b.spines[:].set_visible(False)
    b.tick_params(length=0)
    marks=[]
    for r in c["bounds"]:
        x=r["t"]
        v=r["total"]
        marks.append(str(x)+"\n"+str(r["normal"])+" + "+str(r["anomalous"]))
        b.vlines(x,c["quota_bound"],v,color=GRID,lw=1.5)
        b.plot(x,v,"o",ms=6.1,mec=TEAL if x==0 else BLUE,mew=1.15,mfc=TEAL if x==0 else "white")
        b.text(x,v+1.5,str(v),ha="center",va="bottom",weight="bold",fontsize=8.15,color=TEAL if x==0 else BLUE)
    b.set_xticks(range(4),marks,fontsize=7.3)
    fig.text(.783,.017,"Unconfirmed conflicts  /  normal + anomalous",ha="center",va="bottom",fontsize=7.8)
    finish(fig,"fig7_conflict")


def swarm(values,unit,sep,squares=False):
    """Deterministic horizontal offsets in points, never move a measurement."""
    placed=[]
    xx=np.zeros(len(values))
    for h in sorted(range(len(values)),key=lambda j:(values[j],j)):
        y=values[h]*unit
        trials={0.}
        for x0,y0 in placed:
            if abs(y-y0)<sep:
                gap=sep if squares else np.sqrt(sep**2-(y-y0)**2)
                trials.update([x0-gap,x0+gap])
        x=next(x for x in sorted(trials,key=lambda x:(abs(x),x))
               if all((max(abs(y-y0),abs(x-x0)) if squares else np.hypot(y-y0,x-x0))>=sep-1e-7
                      for x0,y0 in placed))
        placed.append((x,y))
        xx[h]=x
    return xx


def timing():
    data=obj(RANK/"E/active_trajectories.json.gz")
    pair=data["obligation_index"].index('1/5/BA')
    fig=page(2.49,3.29)
    for i,reg in enumerate(["G3","G4"]):
        a=fig.add_axes([.167+.428*i,.144,.392,.638])
        panel(fig,.165+.426*i,.987,"ab"[i],"Similarity" if not i else "Uniform")
        rows=[]
        for r in data["runs"]:
            if (r["regime"],r["objective"],r["policy"],r["eps"])!=(reg,"joint","PACE-VoI-Minimax-eps",.01):
                continue
            t,v=next((t,v) for t,k,v in r["pair_issuance"] if k==pair)
            rows.append((r["events"]["joint90"],t,v))
        check(len(rows)==20 and all(x<y for x,y,_ in rows),"Unpaired trajectories")
        left,right,code=np.array(rows).T
        check(Counter(code)==({2:20} if i else {-1:18,2:2}),"Outcome totals")
        height=fig.get_figheight()*72*.638/383
        width=fig.get_figwidth()*72*.392
        x0=22+swarm(left,height,2.64)
        # Spread tied endpoints, separating strict and indifferent outcomes.
        x1=np.empty_like(x0)
        for decision,centre in [(-1,width-24),(2,width-(20 if i else 6))]:
            sel=code==decision
            x1[sel]=centre+swarm(right[sel],height,4.18,squares=(decision==2))
        check(min(x0)>1.4 and min(x1)>max(x0)+1.6 and max(x1)<width-2.3,"Horizontal swarm extent")
        check(all((x1[j]-x1[k])**2+((right[j]-right[k])*height)**2>4.05**2
                  for j,k in combinations(range(20),2)),"Outcome markers overlap")
        edge=width-22
        for x,y,xx,yy in zip(x0,left,x1,right):
            a.plot([x,xx],[y,yy],color="#BACBDB",lw=.55,zorder=1)
        mean=np.mean([left,right],axis=1)
        a.plot([22,edge],mean,color=BLUE,lw=1.78,zorder=2)
        a.plot(x0,left,'o',ms=2.15,mew=.24,mfc=GREY,mec=GREY,zorder=4)
        for target,mk,colour in [(-1,'^',RED),(2,'s',TEAL)]:
            sel=code==target
            a.plot(x1[sel],right[sel],linestyle='none',marker=mk,mew=.65,ms=3.08,
                   mfc='white' if target==2 else RED,mec=colour,zorder=4)
        for x,v in zip([22,edge],mean):
            a.text(x,343,f"{v:.2f}",weight="bold",color=BLUE,ha="center",fontsize=7.75)
        a.set(xlim=(0,width),ylim=(0,383),yticks=[0,100,200,300,383],xticks=[22,edge],xticklabels=["92/102","MIL–LP"])
        a.tick_params(axis="x",length=0,pad=5,labelsize=7.25)
        a.grid(axis="y")
        if i:
            a.spines.left.set_visible(False)
            a.tick_params(axis="y",length=0,labelleft=False)
        else:
            a.set_ylabel("Observations",labelpad=1.4)
        legends=[Line2D([],[],marker="s",linestyle="",ms=3.4,mec=TEAL,mew=.72,mfc="white",label=f"{sum(code==2)} indifferent")]
        if not i:
            legends.insert(0,Line2D([],[],marker="^",linestyle="",ms=3.6,color=RED,label=f"{sum(code==-1)} LP leads"))
        a.legend(handles=legends,loc="center",bbox_to_anchor=(.49,1.106),handletextpad=.33,handlelength=.8,
                 borderaxespad=0,fontsize=7.15,labelspacing=.19)
    finish(fig,"fig9_wait")


def patrol():
    fig=page(2.88)
    policies=[("Adaptive","PACE-VoI-ClosedLoop"),("Fixed, pruned","PACE-Static-Prune"),
              ("No rank term","PACE-ClosedLoop-NoRankVoI")]
    schedules=[obj(RANK/f"E/robot_pareto_rho_{v}.json") for v in (.5,1.,2.)]
    for col,(title,name) in enumerate(policies):
        x=.177+.275*col
        panel(fig,x,.984,"abc"[col],title)
        grid=np.empty((2,3,3))
        for r,experiment in enumerate(schedules):
            for j,retry in enumerate((0,.15,.3)):
                block=[q for q in experiment["rows"] if q["policy"]==name and q["retry"]==retry]
                check(len(block)==20 and all(q["ref_openloop_cost"]>0 for q in block),"Mission count")
                grid[0,r,j]=np.mean([100*(1-q["cost"]/q["ref_openloop_cost"]) for q in block])
                index=experiment["relative"].index(.2)
                grid[1,r,j]=np.mean([q["epsilon"]["0.01"]["relative"][index][0] for q in block])
        for k in (0,1):
            a=fig.add_axes([x,.555-.383*k,.247,.31])
            limits=(30,40) if not k else (0,100)
            cmap=LinearSegmentedColormap.from_list("Condition",["#F1F7FA",BLUE if not k else TEAL])
            for i in range(3):
                for j in range(3):
                    v=grid[k,i,j]
                    frac=(v-limits[0])/(limits[1]-limits[0])
                    check(-1e-6<frac<1+1e-6,"Unexpected cost or rate")
                    a.add_patch(Rectangle((j-.49,i-.484),.98,.968,fc=cmap(frac),ec="none"))
                    a.text(j,i,f"{v:.2f}" if not k else f"{v:.0f}",ha="center",va="center",fontsize=8.25,
                           color=contrast(cmap(frac)),weight="bold" if i==j==1 else "normal")
            a.add_patch(Rectangle((.515,.522),.97,.956,ec=INK,fc="none",lw=1.3))
            a.set(xlim=(-.51,2.51),ylim=(2.52,-.52),xticks=[0,1,2],yticks=[0,1,2])
            a.set_xticklabels(["0","15","30"] if k else [])
            a.set_yticklabels(["0.5","1","2"] if not col else [])
            hide(a)
    for i,s in enumerate(["Saving\n(%)","Early\nleader (%)"]):
        fig.text(.008,.71-.383*i,s,ha="left",va="center",fontsize=8.2,weight="bold")
    fig.text(.572,.008,"Failure probability (%)",va="bottom",ha="center")
    fig.text(.008,.011,"Rows by rail cost factor",fontsize=7.5,color=GREY,va="bottom")
    finish(fig,"fig10_patrol")


def scaling():
    fig=page(2.53)
    fixed=records(ENGINE/"a1/cell_statistics.csv")
    graphs=records(ENGINE/"a2/cell_statistics.csv")
    for i,title in enumerate(("Cold audit","Resident state","Five-layer graph")):
        x=[.091,.437,.757][i]
        a=fig.add_axes([x,.202,.221,.535])
        panel(fig,x,.852,"abc"[i],title)
        a.set_xscale("log")
        a.set_yscale("log")
        for method,c,marker in [("cpp",BLUE,"o"),("sql",RED,"s"),("pyshacl" if i==2 else "python",TEAL,"^" if i==2 else "D")]:
            for mode in (["ivm","rebuild"] if i==1 else ["cold_full"]):
                dat=[r for r in fixed if r["backend"]==method and r["mode"]==mode and
                     (i==0 or r["mutation"]=="crosswalk")] if i<2 else [
                        r for r in graphs if r["backend"]==method and r["name"].startswith("synthetic-")]
                check(len(dat)==6,"Workload count")
                vals=sorted(tuple(float(r[k]) for k in ("N" if i<2 else "units","seconds_median",
                    "seconds_q25","seconds_q75")) for r in dat)
                u,median,lo,hi=np.array(vals).T
                a.errorbar(u,median,yerr=[median-lo,hi-median],color=c,
                    lw=1.1,ms=(3.1 if i==2 else 3.9),marker=marker,mfc="white" if mode=="rebuild" else c,
                    mew=.76,ls=(0,(3,2)) if mode=="rebuild" else "-",capsize=1.6)
        a.grid()
        a.set_ylim([(.004,22),(.000085,6),(.006,160)][i])
        a.set_xlim((630,1450000) if i<2 else (67,14500))
        a.set_xticks([1e3,1e4,1e5,1e6] if i<2 else [100,1000,10000])
        a.set_yticks([[.01,.1,1,10],[.0001,.001,.01,.1,1],[.01,.1,1,10,100]][i])
        a.tick_params(axis="both",labelsize=7.45,pad=2)
        a.set_xticklabels(["1k","10k","100k","1M"] if i<2 else ["100","1k","10k"])
        a.set_yticklabels([["0.01","0.1","1","10"],["0.0001","0.001","0.01","0.1","1"],
                           ["0.01","0.1","1","10","100"]][i])
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_locator(NullLocator())
    fig.text(.013,.469,"Time (s)",rotation=90,ha="center",va="center")
    fig.text(.523,.021,"Synthetic units",ha="center",va="bottom")
    fig.legend(handles=[Line2D([],[],marker=m,color=c,ms=4,mfc=c,label=t) for m,c,t in
        [("o",BLUE,"C++20"),("s",RED,"SQLite"),("D",TEAL,"Python"),("^",TEAL,"pySHACL")]]+
        [Line2D([],[],color=GREY,ls="--",lw=1,marker="o",ms=4,mfc="white",label="Resident rebuild")],
        ncol=5,loc="upper center",bbox_to_anchor=(.517,1.013),handlelength=1.65,columnspacing=1.7,frameon=False)
    finish(fig,"figS1_scaling")


def strata():
    release=obj(VISION/"scenario_asset_forensics.json")["datasets"]
    fig=page(2.47)
    cm=LinearSegmentedColormap.from_list("Incidence",["#F2F7FA","#B0D4EA",BLUE])
    tasks=[
       ("inspec",["coal_conveyor","metallurgy","oil_chemical","power","tunnel"],
         ["Conveyor","Metallurgy","Oil/chemical","Power","Tunnel"],.109,.218,"InspecSafe-V1, S2"),
       ("MPDD",["bracket_black","bracket_brown","bracket_white","connector","metal_plate","tubes"],
         ["Black bracket","Brown bracket","White bracket","Connector","Plate","Tubes"],.47,.168,"MPDD"),
       ("AeBAD",["background","illumination","same","view"],["Background","Lighting","Same domain","Viewpoint"],.801,.159,"AeBAD")]
    for i,(ds,keys,labels,x,w,t) in enumerate(tasks):
        panel(fig,[.006,.382,.718][i],.978,"abc"[i],t)
        a=fig.add_axes([x,.746-.094*len(keys),w,.094*len(keys)])
        for n,k in enumerate(keys):
            for j in range(3 if i else 2):
                cat=k if i else "scene_platform/"+k+"/"+["SuspendedRail","Wheeled"][j]
                entry=release[ds]["strata"][cat]
                total=entry["counts"]["test"]["units"]
                if total:
                    matches=entry["overlap"]["S"+str(j+1) if i else "S2"]["near_units"]
                    val=matches/total
                    a.add_patch(Rectangle((j-.485,n-.485),.97,.97,fc=cm(val),ec="none"))
                    a.text(j,n,str(matches) if i else str(matches)+"/"+str(total),fontsize=7.5,
                           color=contrast(cm(val)),ha="center",va="center")
                else:
                    a.add_patch(Rectangle((j-.48,n-.48),.96,.96,fc="white",ec=GRID,hatch="////",lw=.4))
            if i:
                a.text(2.67,n,str(total),ha="left",va="center",fontsize=7.2,color=GREY)
        if i:a.text(2.81,-1.03,"n",ha="center",va="center",style="italic",color=GREY)
        a.set(yticks=range(len(keys)),yticklabels=labels,xlim=(-.5,2.5 if i else 1.5),ylim=(len(keys)-.5,-.5))
        a.xaxis.tick_top()
        a.set_xticks(range(3) if i else range(2),["S1","S2","S3"] if i else ["Rail","Wheel"])
        a.tick_params(axis="both",labelsize=7.45,pad=2.6)
        hide(a)
    bar=fig.add_axes([.411,.064,.32,.049])
    fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,100),cmap=cm),cax=bar,
                 orientation="horizontal",ticks=[0,25,50,75,100])
    bar.tick_params(length=0,labelsize=7.1)
    fig.text(.389,.088,"Share flagged (%)",ha="right",va="center",fontsize=7.8)
    finish(fig,"figS2_strata")


def synthetic():
    data=obj(RANK/"D/part_b_margin_repair.json")["synthetic_summary"]
    fig=page(2.51)
    a,b=[fig.add_axes(r) for r in [[.112,.217,.439,.582],[.635,.217,.344,.582]]]
    panel(fig,.008,.968,"a","Plan cost / optimum")
    panel(fig,.622,.968,"b","Mean time ratio")
    fig.legend(handles=[Line2D([],[],color=c,marker=m,ms=4,label=l) for m,c,l in
        [("o",BLUE,"Greedy"),("s",RED,"Union")]],ncol=2,loc="upper left",
        bbox_to_anchor=(.315,1.001),handlelength=1.0,columnspacing=.88)
    ids=[]
    for j,r in enumerate(data):
        for col,dy,c,mark in [("greedy",-.15,BLUE,"o"),("union",.15,RED,"s")]:
            lo,hi=[r[col+"_proven_ratio_"+k] for k in ("mean","max")]
            a.plot([lo,hi],[j+dy,j+dy],lw=1.1,color=c)
            for v,fc in [(hi,"white"),(lo,c)]:
                a.plot(v,j+dy,marker=mark,ms=4.2,mfc=fc,mec=c,mew=.78)
        ids.append(f"{r['K']}, {r['M']}")
        z=r["exact_ms"]["mean"]/r["greedy_ms"]["mean"]
        b.barh(j,z,color=TEAL,height=.51)
        b.text(z+12,j,f"{z:.0f}×",va="center",fontsize=7.6)
    a.set(yticks=range(6),yticklabels=ids,xlim=(.86,3.14),xticks=[1,1.5,2,2.5,3],ylabel="Rows, candidates")
    a.axvline(1,color=GREY,ls="--",lw=.83)
    b.set(xlim=(0,915),yticks=[],xticks=[0,250,500,750])
    for ax in [a,b]:
        ax.grid(axis="x")
        ax.set_ylim(5.55,-.55)
        ax.spines.left.set_visible(False)
        ax.tick_params(axis="y",length=0,pad=3)
    a.set_xlabel("Mean (filled) and maximum (open)")
    b.set_xlabel("HiGHS / greedy")
    finish(fig,"figS3_cost")


if __name__=="__main__":
    measures()
    training()
    ranks()
    budgets()
    conflict()
    timing()
    patrol()
    scaling()
    strata()
    synthetic()
