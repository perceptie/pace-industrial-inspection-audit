"""Compare policies at the same model-selection endpoint.

Use exact, integer prefix arithmetic and fixed world masks. The route option
reconstructs the completed-work costs and both first-decision times directly
from the archived visit sequences. Travel is simulated in design cost units.
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
from statistics import mean
import gzip
import json
import numpy as np


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


class Panel:
    def __init__(self,path,ranking=None):
        with np.load(path,allow_pickle=False) as z:
            self.units,self.y,self.s=z["units"],z["y"].astype(int),z["S3"].astype(bool)
            keys=z["models"].tolist()
            control="Leaked-Meta+R18 / frame"
            self.names=[k for k in keys if k!=control] if ranking is None else ranking
            self.vote=z["p"][[keys.index(m) for m in self.names]]>=.5
        self.n=n=len(self.names)
        require(len(keys)==len(set(keys))==n+1 and set(keys)-set(self.names)=={control},"metadata control")
        require(self.vote.shape==(n,5,810) and self.s.sum()==383 and n in (9,15),"input shape")
        require(self.units.tolist()==sorted(set(self.units)),"unique full keys in order")
        self.v=(self.vote==self.y).sum(1)
        self.triples=np.array(list(combinations(range(n),3)))
        self.bits=(1<<np.arange(n))
        self.outside=(1<<n)-1-self.bits[self.triples].sum(1)
        dif=(self.v[:,None,:]-self.v[None,:,:]).reshape(n*n,-1)
        self.frames=[]
        for t in (0,1):
            # A minimizing mean retains a lower level set of free contributions.
            # For each integer cut initialize its numerator and denominator, then
            # record the changes due to a revealed eligible or ineligible unit.
            target=self.y==t
            req=(~self.s)&target
            require(req.any(),"empty retained class")
            options=[]
            for k in range(-6,6):
                free=(dif<=k)&self.s&target
                options.append(((dif*(req|free)).sum(1),(req|free).sum(1),free.T.copy()))
            self.frames.append((target,dif.T.copy(),options))

    def path(self,sequence,eligible):
        seq=np.array(sequence,dtype=int)
        require(len(np.unique(seq))==len(seq) and (seq>=0).all() and self.s[seq].all(),"check sequence")
        table=[]
        for target,diff,options in self.frames:
            use=seq[target[seq]]
            t=np.r_[0,np.cumsum(target[seq])]
            d=diff[use]
            keep=eligible[use,None].astype(np.int32)
            a=b=None
            for ac,bc,free in options:
                change=keep-free[use]
                h=np.vstack((ac,ac+np.cumsum(change*d,axis=0,dtype=np.int32)))
                m=np.vstack((bc,bc+np.cumsum(change,axis=0,dtype=np.int32)))
                if a is None:
                    a,b=h,m
                else:
                    better=(h*b<a*m)
                    a[better]=h[better]
                    b[better]=m[better]
            table.append((a[t],b[t]))
        (a,b),(c,d)=table
        # BA gap = num/(10*den). The inclusive threshold is 10*num+den >= 0.
        # The conservative implementation adds 1e-12, smaller than the least
        # nonzero separation from the boundary, hence the integer strict test.
        num=(a*d+b*c).reshape(-1,self.n,self.n)
        den=(b*d).reshape(-1,self.n,self.n)
        require((den>0).all() and den.max()<=559*251,"denominators")
        return num,den

    def first(self,good,kind="triple",details=False):
        # Encode outsiders beating an insider beyond tolerance as bits.
        bad=(~good)@self.bits
        if kind=="leader":
            passes=bad==0
        else:
            i,j,k=self.triples.T
            passes=((bad[:,i]|bad[:,j]|bad[:,k])&self.outside)==0
        at=np.flatnonzero(passes.any(1))
        if not len(at):
            return None
        t=int(at[0])
        if not details:
            return t
        ids=np.flatnonzero(passes[t])
        return t,([[int(i)+1] for i in ids] if kind=="leader" else (self.triples[ids]+1).tolist())


def choose(z):
    return min(int(x) for x in z)


def fixed(panel,seq):
    a,b=panel.path(seq,np.ones(len(panel.y),bool))
    def event(K,T):
        rows=[(i,j) for i in K for j in range(panel.n) if j not in K]
        i,j=np.array(rows).T
        flag=a[:,i,j]>0 if T==0 else (10*a[:,i,j]+b[:,i,j]>=0)
        t=choose(np.flatnonzero(flag.all(1)))
        def floor(x):
            return str(min(Q(int(a[x,i,j]),int(10*b[x,i,j])) for i,j in rows))
        return [t,floor(t-1) if t else None,floor(t)]
    return dict(leader=event([0],0),members=event([0,1,2],0),
                original=event([0,1,2],1),alternative=event([0,2,3],1))


def masks(cos,ids,regime,seed):
    rng=np.random.Generator(np.random.PCG64(616100+seed))
    c=np.ones(len(cos),bool)
    if regime=="G3":
        c[ids]=rng.random(len(ids))>=1/(1+np.exp((.98-cos[ids])/.008))
    elif regime=="G4":
        c[rng.choice(ids,192,replace=False)]=False
    else:
        raise ValueError("regime")
    return c


def mean_list(a):
    return np.mean(a,axis=0).tolist()


def expanded(p,cos):
    ids=np.flatnonzero(p.s)
    votes=p.vote.sum(axis=(0,1))
    ent=ids[np.argsort(abs(2*votes[ids]-75),kind="stable")]
    sim=ids[np.argsort(-cos[ids],kind="stable")]
    # Reconstruct the set specified in the supplement. Keep the same entropy
    # order within the priority set and its complement.
    priority=p.s&(p.y==0)&(p.v[2]-p.v[5]>=4)
    priority |= np.char.endswith(p.units,"-000123") | np.char.endswith(p.units,"-002314")
    priority[np.flatnonzero(p.s & (p.y==1) & (p.v[3]==p.v[5]))[:61]]=True
    seqs=[ent,ent[np.argsort(~priority[ent],kind="stable")]]
    require(priority.sum()==73 and set(seqs[1][:224])==set(ent[:224]),"priority block")
    fee={"coal_conveyor":2,"metallurgy":4,"oil_chemical":5,"power":3,"tunnel":4}
    cost=np.array([fee[u.split("-")[0]]+(2 if "Wheeled" in u else 1)+int(u[-6:])%3 for u in p.units])
    require(cost[ids].sum()==2151,"design cost")
    counts={str(i+1):[int(p.v[i,p.y==1].sum()),int((5-p.v[i,p.y==0]).sum())] for i in (1,3)}
    result={"true_positive_false_positive":counts,"entropy":fixed(p,ent),"similarity":fixed(p,sim)}
    for reg in ("G3","G4"):
        rows=[]
        for seed in range(20):
            truth=masks(cos,ids,reg,seed)
            data=[]
            for seq in seqs:
                num,den=p.path(seq,truth)
                t=p.first(10*num+den>=0)
                require(73<t<=300,"selection outside schedule")
                data+=[t,int(cost[seq[:t]].sum())]
            rows.append(data)
        result[reg]={"entropy_then_priority":rows,"means":mean_list(rows),
                     "priority_earlier":sum(r[2]<r[0] for r in rows),
                     "tied":sum(r[2]==r[0] for r in rows)}
    return result

def joint(repo,p,cos):
    x=read(repo/"results/suite_cde_calculus/E/active_trajectories.json.gz")
    require(x["models"][1:]==p.names and x["unit_index"]==p.units.tolist(),"canonical order")
    names=x["policies"]
    rows={(reg,k):{} for reg in ["G3","G4"] for k in names}
    ids=np.flatnonzero(p.s)
    for r in x["runs"]:
        if r["regime"] not in ("G3","G4") or r["eps"]!=.01 or r["objective"]!="joint":
            continue
        reg,k,j=r["regime"],r["policy"],r["seed"]
        a,b=p.path(r["audits"],masks(cos,ids,reg,j))
        guard=10*a+b>0
        close=10*a+b>=0
        L=p.first(guard,"leader")
        require(L==r["events"]["top1"],"path leader")
        rows[reg,k][j]=[p.first(guard),p.first(close),L,p.first(close,"leader")]
    out={}
    for reg in ["G3","G4"]:
        data={}
        for k in names:
            require(sorted(rows[reg,k])==list(range(20)),"active seeds")
            arr=[rows[reg,k][i] for i in range(20)]
            data[k]=dict(by_seed=arr,means=mean_list(arr))
        a=np.array(data["PACE-VoI-Minimax-eps"]["by_seed"])
        b=np.array(data["Uncertainty-Sampling"]["by_seed"])
        out[reg]=dict(policies=data,entropy_earlier=(b<a).sum(0).tolist(),ties=(b==a).sum(0).tolist())
    return out


def reconstruct(trace,raw,rho,p,cos):
    """Match both published first decisions and independently test the closed boundary."""
    sites=trace["sites"]
    require(len(set(sites))==len(sites)==3234,"site records")
    meta={row["u"]:row for row in raw["audit"]["rows"]}
    sc=np.array([trace["scenes"].index(meta[x]["scene"]) for x in sites])
    pl=np.array([trace["platforms"].index(meta[x]["platform"]) for x in sites])
    seq=np.array([int(x.split("-")[-1]) for x in sites])
    require(trace["platforms"]==["SuspendedRail","Wheeled"],"platform order")
    require(trace["sensor_families"]==["visible_video","infrared_video","audio","point_cloud_bag","sensor_log"],"sensors")
    price=np.where(pl==0,rho,1.)
    rate=np.asarray(trace["observed_platform_capabilities"])@np.array([.8,.7,.5,1.4,.3])
    idx={x:i for i,x in enumerate(p.units) if p.s[i]}
    unit=np.array([idx.get(u,-1) for u in sites])
    require((unit>=0).sum()==383,"all candidate stops")
    service=price*(1+rate[pl]+.65*(unit>=0))
    home=[np.flatnonzero((sc==i)&(pl==i))[0] for i in (0,1)]
    outputs={}
    for z in trace["runs"]:
        j,retry,style=z["seed"],z["retry"],z["policy"]
        robot,at=np.divmod(z["visit_trace_robot_times_N_plus_site"],len(sites))
        require(np.array_equal(robot,pl[at]),"route identity")
        # Service and movement are charged at a completion, including failed attempts.
        expense=np.empty(len(at))
        for i in range(2):
            stops=at[robot==i]
            prev=np.r_[home[i],stops[:-1]]
            gap=np.abs(sc[stops]-sc[prev])
            distance=np.minimum(1,np.abs(seq[stops]-seq[prev])/250)
            travel=np.where(gap==0,1+2*distance,10+gap+distance)
            expense[robot==i]=price[stops]*travel+service[stops]
        fees=np.r_[0,np.cumsum(expense)]
        require(abs(fees[-1]-z["total_cost"])<1e-7,"full costs")
        count=np.zeros(len(sites),dtype=int)
        ordinal=np.empty(len(at),dtype=int)
        for t,k in enumerate(at):
            ordinal[t]=count[k]
            count[k]+=1
        uniforms=np.random.Generator(np.random.PCG64(490100+j)).random((32,len(sites)))
        success=uniforms[ordinal,at]>=retry
        require(int((~success).sum())==z["transient_failures"],"transient failures")
        stops=np.flatnonzero(success&(unit[at]>=0))
        a,b=p.path(unit[at[stops]],masks(cos,np.flatnonzero(p.s),"G3",j))
        visit=np.r_[0,stops+1]
        record={}
        for mode,valid in [("conservative",10*a+b>0),("inclusive",10*a+b>=0)]:
            record[mode]={}
            for key,kind in [("top1","leader"),("top3","triple")]:
                t,groups=p.first(valid,kind,True)
                record[mode][key]=dict(visits=int(visit[t]),cost=float(fees[visit[t]]),sets=groups)
        outputs[j,retry,style]=record
    require(len(outputs)==420,"patrol traces")
    return outputs


def patrol(repo,p,cos,raw_mode):
    folder=repo/"results/suite_cde_calculus/E"
    if raw_mode:
        raw=read(repo/"results/suite_a_engine/a2/datasets/InspecSafe-V1/snapshot.json.gz")
    data={}
    moved={"top1":0,"top3":0}
    changed_at_budget={"top1":0,"top3":0}
    changes=[]
    adaptive,fixed="PACE-VoI-ClosedLoop","PACE-Static-Prune"
    for rho in (.5,1.,2.):
        stored=read(folder/("robot_pareto_rho_"+str(rho)+".json"))
        evidence=stored["rows"]
        if raw_mode:
            computed=reconstruct(read(folder/("robot_traces_rho_"+str(rho)+".json.gz")),raw,rho,p,cos)
        by_arm={}
        for row in evidence:
            j,retry,arm=row["seed"],row["retry"],row["policy"]
            label=(j,retry,arm)
            first=row["epsilon"]["0.01"]["first"]
            ref=row["ref_openloop_cost"]
            if raw_mode:
                for mode in ["top1","top3"]:
                    current=first[mode]
                    actual=computed[label]["conservative"][mode]
                    require(actual["visits"]==current["visits"] and abs(actual["cost"]-current["cost"])<1e-7
                            and actual["sets"]==current["sets"],"first certificate mismatch")
                    incl=computed[label]["inclusive"][mode]
                    if incl["visits"]!=actual["visits"]:
                        require(incl["visits"]<actual["visits"],"threshold inclusion")
                        moved[mode]+=1
                        changed_at_budget[mode]+=int((incl["cost"]<=ref/5)!=(actual["cost"]<=ref/5))
                        changes.append([rho,retry,arm,j,mode,actual["cost"],incl["cost"]])
            by_arm.setdefault((retry,arm),{})[j]=[row["cost"],first["top1"]["cost"],
                 first["top3"]["cost"],int(first["top1"]["cost"]<=ref/5),int(first["top3"]["cost"]<=ref/5)]
        require(len(by_arm)==21,"policy by failure setting")
        for prob in (0.,.15,.30):
            means={}
            for (retry,arm),a in by_arm.items():
                require(sorted(a)==list(range(20)),"paired patrols")
                if prob==retry:
                    means[arm]=mean_list([a[j] for j in range(20)])
            pairs=[by_arm[prob,adaptive][j][2]-by_arm[prob,fixed][j][2] for j in range(20)]
            data[str(rho)+"/"+str(prob)]=dict(means=means,increment=mean(pairs),
                                               later=sum(t>0 for t in pairs),earlier=sum(t<0 for t in pairs))
    out=dict(by_condition=data,paired_later=sum(x["later"] for x in data.values()),
             mean_increment_range=[g(x["increment"] for x in data.values()) for g in (min,max)])
    if raw_mode:
        out["first_changes"]=dict(totals=moved,at_one_fifth=changed_at_budget,paths=changes)
    return out


def main():
    ap=ArgumentParser()
    ap.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument("--routes",action="store_true",help="also rebuild service and travel at each actual stop")
    args=ap.parse_args()
    repo=args.repository
    vision=repo/"results/suite_b_vision"
    order=read(repo/"supplementary/figures/shortlist.json")["order"]
    details=read(vision/"forensics/exp_a_visual_forensics.json")["datasets"]["inspec"]["cross_split"]["per_test_unit_proximity"]["all_train"]
    big=Panel(vision/"panels/expanded/inspec.npz",order)
    small=Panel(vision/"panels/canonical/inspec.npz")
    require(all(np.array_equal(getattr(big,k),getattr(small,k)) for k in ("units","s","y")),"panel keys")
    require(np.array_equal(big.v[[order.index(k) for k in small.names]],small.v),"counts in both panels")
    cos=np.array([details[k]["max_cos"] for k in big.units])
    require(np.array_equal(cos>=.97,big.s),"mask")
    out=dict(ordered_checks=expanded(big,cos),joint=joint(repo,small,cos),patrol=patrol(repo,small,cos,args.routes))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
