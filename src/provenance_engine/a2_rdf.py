"""Lossless observed IDs and per-view facts for the nine prespecified release audit profiles."""
import gzip
import shutil
from fractions import Fraction
from urllib.parse import quote
from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, PROV, SH
from common import *

E = Namespace("urn:pace:aei:")
LEDGER=E.snapshot
def iri(kind, name):
    return URIRef("urn:pace:aei:"+kind+"/"+quote(str(name),safe=""))
def field(name): return iri("field",name)
def graph_for(b):
    g=Graph()
    add=g.add
    a=b["audit"]
    add((LEDGER,RDF.type,E.Ledger))
    add((LEDGER,RDF.type,PROV.Collection))
    for key in ("complete","join_complete"):
        if key in a: add((LEDGER,E[key],Literal(a[key])))
    for p,h in a.get("sources",{}).items():
        src=iri("source",p)
        add((LEDGER,PROV.wasDerivedFrom,src))
        add((src,E.sha256,Literal(h)))
    for terminal in a.get("terminals",[]): add((field(terminal),RDF.type,E.Terminal))
    for name,parents in a.get("parents",{}).items():
        for parent in parents: add((field(name),PROV.wasDerivedFrom,field(parent)))
    for name,origins in a.get("origins",{}).items():
        for origin in origins: add((field(name),E.origin,Literal(origin)))
    if "trace" in a:
        add((LEDGER,E.traceComplete,Literal(a["trace"]["complete"])))
        for name in a["trace"]["fields"]: add((LEDGER,E.observed,field(name)))
    for name, pairs in a.get("crosswalk",{}).items():
        if name not in ("physical_asset","mission"): raise ValueError(name)
        pred,cls,prov_cls=(E.asset,E.Asset,PROV.Entity) if name=="physical_asset" else (E.mission,E.Mission,PROV.Activity)
        for src,dst in pairs:
            obj=iri(name,dst)
            add((iri("unit",src),pred,obj))
            add((obj,RDF.type,cls)); add((obj,RDF.type,prov_cls))
    for j,r in enumerate(a["rows"]):
        u=iri("unit",r["u"]); row=iri("entry",j)
        add((u,RDF.type,E.Unit)); add((u,RDF.type,PROV.Collection))
        add((row,RDF.type,E.Entry));add((row,PROV.wasDerivedFrom,u))
        add((LEDGER,PROV.hadMember,row))
        for prop in ("split","orig","y","mask_count","sensor","m","decoded","paired","sync"):
            if r.get(prop) is not None: add((row,E[prop],Literal(r[prop])))
        if "split" in r: add((u,E["split"],Literal(r["split"])))
        for name in ["scores","weights"]:
            if name in r: add((row,E[name+"Length"],Literal(len(r[name]))))
        if "platform" in r:
            platform=iri("platformClass",r["platform"])
            add((u,E.platformClass,platform));add((platform,RDF.type,E.PlatformClass))
        for sensor in r.get("sensor_types",[]):
            add((u,E.sensorType,iri("sensorType",sensor)))
        missions=list(g.objects(u,E.mission));assets=list(g.objects(u,E.asset))
        for mission in missions:
            for asset in assets: add((mission,PROV.used,asset))
            if r.get("platform_id"):
                platform=iri("platform",r["platform_id"])
                add((mission,PROV.wasAssociatedWith,platform));add((platform,RDF.type,PROV.Agent))
            if r.get("sensor_id"):
                instrument=iri("instrument",r["sensor_id"])
                add((mission,PROV.used,instrument));add((instrument,RDF.type,E.Instrument))
        for v in range(r.get("m",0)):
            cap=iri("capture",str(j)+"/"+str(v))
            add((u,PROV.hadMember,cap));add((cap,RDF.type,E.Capture));add((cap,RDF.type,PROV.Entity))
            for m in missions: add((cap,PROV.wasGeneratedBy,m))
            if v<len(r.get("scores",[])): add((cap,E.score,Literal(str(r["scores"][v]))))
            if v<len(r.get("weights",[])):
                w=Fraction(r["weights"][v])
                add((cap,E.weight,Literal(str(w))))
                # Rational key models per-view weight multiplied by declared multiplicity.
                add((row,E.invMass,Literal(str(w*len(r["weights"])))))
                add((cap,E.weightNumerator,Literal(w.numerator)))
    for q in b["claims"]:
        c=iri("claim",q["id"])
        add((c,RDF.type,iri("profile",q["id"])));add((c,RDF.type,E.Contract))
        add((c,RDF.type,PROV.Activity));add((c,PROV.used,LEDGER))
        for p in q.get("fields",[]): add((c,E.declared,field(p)))
        for p in q.get("allow",[]): add((c,E.allowed,field(p)))
    return g

def shapes():
    from rdflib import BNode
    g=Graph()
    g.bind("e",E);g.bind("sh",SH);g.bind("prov",PROV)
    prefixes="PREFIX e: <urn:pace:aei:> PREFIX prov: <http://www.w3.org/ns/prov#> "
    def constraint(profile,name,state,body):
        node=iri("shape",profile+"-"+name)
        s=iri("query",profile+"-"+name)
        for p,o in ((RDF.type,SH.NodeShape),(SH.targetClass,iri("profile",profile)),
                    (SH.severity,SH.Violation if state=="X" else SH.Warning),(SH.sparql,s)):
            g.add((node,p,o))
        g.add((s,SH.message,Literal(name)))
        g.add((s,SH.select,Literal(prefixes+"SELECT DISTINCT $this WHERE { "+body+" } LIMIT 1")))
    # Optional evidence links are checked only when present, preserving a missing physical or mission ID.
    for cls,pred,typ,required in [(E.Entry,PROV.wasDerivedFrom,E.Unit,True),(E.Unit,PROV.hadMember,E.Capture,True),
            (E.Unit,E.asset,E.Asset,False),(E.Unit,E.mission,E.Mission,False),
            (E.Capture,PROV.wasGeneratedBy,E.Mission,False),(E.Mission,PROV.wasAssociatedWith,PROV.Agent,False),
            (E.Contract,PROV.used,E.Ledger,True)]:
        node=iri("struct",str(cls).split(":")[-1]+"/"+str(pred).split("#")[-1])
        prop=URIRef(str(node)+"/property")
        for triple in [(node,RDF.type,SH.NodeShape),(node,SH.targetClass,cls),(node,SH.property,prop),
                       (prop,SH.path,pred),(prop,SH["class"],typ)]:
            g.add(triple)
        if required: g.add((prop,SH.minCount,Literal(1)))
    for target,expected in ((E.Asset,PROV.Entity),(E.Mission,PROV.Activity),
                            (E.Capture,PROV.Entity),(E.Contract,PROV.Activity),(E.Ledger,PROV.Collection)):
        shape=iri("struct",str(target).split(":")[-1]+"-provType")
        g.add((shape,RDF.type,SH.NodeShape));g.add((shape,SH.targetClass,target))
        g.add((shape,SH["class"],expected))
    for prof,path in (("release_identity",None),("physical_identity","e:asset"),("mission_identity","e:mission")):
        constraint(prof,"openInventory","U","FILTER NOT EXISTS { e:snapshot e:complete true }")
        constraint(prof,"missingSplit","U","?r a e:Entry . FILTER NOT EXISTS {?r e:split ?s}")
        if path:
            constraint(prof,"missingMap","U",f"?u a e:Unit . FILTER NOT EXISTS {{?u {path} ?g}}")
            constraint(prof,"multipleMaps","X",f"?u {path} ?a, ?b . FILTER(?a != ?b)")
            constraint(prof,"overlap","X",f"?u {path} ?g ; e:split ?s . ?v {path} ?g ; e:split ?t . FILTER(?s != ?t)")
        else:
            constraint(prof,"overlap","X","?u e:split ?s,?t . FILTER(?s != ?t)")
    for old,new in (("train","test"),("test","train")):
        prof="no_"+old+"_to_"+new
        constraint(prof,"changed","X",f'?r e:orig "{old}"; e:split "{new}"')
        constraint(prof,"missingOld","U","?r a e:Entry . FILTER NOT EXISTS {?r e:orig ?old}")
        constraint(prof,"missingNew","U","?r a e:Entry . FILTER NOT EXISTS {?r e:split ?new}")
    for p in ("rgb_policy","mask_policy","category_as_rgb","runtime_rgb","repaired_context_trace"):
        observed=p in ("runtime_rgb","repaired_context_trace")
        start="e:snapshot e:observed ?f ." if observed else "$this e:declared ?f ."
        path=start+" ?f prov:wasDerivedFrom* ?leaf ."
        constraint(p,"unresolvedLeaf","U",path+" FILTER NOT EXISTS {?leaf prov:wasDerivedFrom ?x} FILTER NOT EXISTS {?leaf a e:Terminal}")
        constraint(p,"forbiddenLeaf","X",path+" ?leaf a e:Terminal . FILTER NOT EXISTS {$this e:allowed ?leaf}")
        constraint(p,"labelOrigin","X",path+" ?leaf e:origin 'generated_empty_normal' . FILTER NOT EXISTS {$this e:allowed <urn:pace:aei:field/target_label>}")
        constraint(p,"cycle","X",path+" ?leaf prov:wasDerivedFrom+ ?leaf")
        if observed:
            constraint(p,"traceIncomplete","U","FILTER NOT EXISTS {e:snapshot e:traceComplete true}")
            constraint(p,"undeclared","X",start+" FILTER NOT EXISTS {$this e:declared ?f}")
    for target in ("all","train","test"):
        sel="" if target=="all" else f'?r e:split "{target}" . '
        for y in (0,1):
            constraint(target+"_binary","noClass"+str(y),"U",f"FILTER NOT EXISTS {{{sel} ?r e:y {y}}}")
    for role in ("sensor","mask_count"):
        for prof in [role+"_exact",role+"_paired"]+(["sensor_decode_sync"] if role=="sensor" else []):
            constraint(prof,"missing","U",f"?r a e:Entry . FILTER NOT EXISTS {{?r e:{role} ?v}}")
            constraint(prof,"invalid","X",f"?r e:{role} ?v . FILTER(?v<0 || !isNumeric(?v))")
            if prof.endswith("exact"):
                constraint(prof,"openCount","U","FILTER NOT EXISTS { e:snapshot e:join_complete true }")
            else:
                constraint(prof,"zero","X",f"e:snapshot e:join_complete true . ?r e:{role} 0")
                constraint(prof,"openZero","U",f"?r e:{role} 0 . FILTER NOT EXISTS {{e:snapshot e:join_complete true}}")
            if prof=="sensor_decode_sync":
                for prop in ("decoded","paired","sync"):
                    constraint(prof,"unknown"+prop,"U",f"?r a e:Entry . FILTER NOT EXISTS {{?r e:{prop} ?v}}")
                    constraint(prof,"failed"+prop,"X",f"?r e:{prop} false")
    for prof,target in (("fixed_scorer","all"),("fixed_scene_lookup_test","test")):
        sel="?r a e:Entry . " if target=="all" else '?r a e:Entry ; e:split "test" . '
        for y in (0,1):constraint(prof,"noClass"+str(y),"U",f"FILTER NOT EXISTS {{{sel} ?r e:y {y}}}")
        for name in ("scoresLength","weightsLength"):
            constraint(prof,"missing"+name,"U",sel+f"FILTER NOT EXISTS {{?r e:{name} ?v}}")
            constraint(prof,"bad"+name,"X",sel+f"?r e:m ?m; e:{name} ?k . FILTER(?m != ?k)")
        constraint(prof,"weightSign","X",sel+"?r prov:wasDerivedFrom/prov:hadMember/e:weightNumerator ?w . FILTER(?w<=0)")
        # Uncorrelated aggregate is identical for every claim of this fixed target.
        constraint(prof,"unequalInverseMass","X","{ SELECT $this (COUNT(DISTINCT ?w) AS ?cnt) WHERE { "+sel+" ?r e:invMass ?w } GROUP BY $this } FILTER(?cnt>1)")
    return g

def synthetic(n):
    from audit_studies import prepare
    from pace_core import digest
    rows=[]
    for i in range(n):
        split="train" if i%4<2 else "test"
        r=dict(u=f"u{i}",m=2,y=i%2,split=split,orig=split,mask_count=int(i%19!=0),sensor=1,
               decoded=True,paired=True,sync=True,scores=[i%8,(i+1)%8],weights=["1/2","1/2"],
               platform_id="platform"+str(i%4),sensor_id="camera"+str(i%4))
        if i==0:r["orig"]="test"
        rows.append(r)
    b,_=prepare("AEI-generated",rows,[])
    a=b["audit"]; a["terminals"].append("mask")
    # Each asset pools two units from the same split, except for a known cross-split witness.
    a["crosswalk"]={"physical_asset":[[r["u"],"a"+str(0 if i==2 else i//2)] for i,r in enumerate(rows)],
        "mission":[[r["u"],"m"+str(i//2)] for i,r in enumerate(rows) if i%101!=0]}
    b["digest"]=digest(a)
    return b

def prepare_files():
    from audit_studies import releases,prepare
    out=OUT/"a2"
    out.mkdir(parents=True,exist_ok=True)
    shapes().serialize(out/"contract_shapes.ttl",format="turtle")
    groups,sources=releases()
    names=[]
    for name in [*groups, *["synthetic-"+str(n) for n in (100,500,1000,2500,5000,10000)]]:
        b=prepare(name,groups[name],sources[name])[0] if name in groups else synthetic(int(name.split("-")[1]))
        d=out/"datasets"/name; d.mkdir(parents=True,exist_ok=True)
        with gzip.open(d/"snapshot.json.gz","wt") as f:json.dump(b,f,separators=(",",":"),ensure_ascii=False)
        g=graph_for(b)
        with gzip.open(d/"graph.nt.gz","wb") as f:g.serialize(destination=f,format="nt",encoding="utf-8")
        counts={key:len(set(g.subjects(RDF.type,c))) for key,c in
                (("assets",E.Asset),("missions",E.Mission),("units",E.Unit),("views",E.Capture),("entries",E.Entry),("claims",E.Contract))}
        dump(d/"graph_manifest.json",dict(name=name,triples=len(g),**counts,source_hashes=b["audit"].get("sources",{}),
            graph_sha256=sha(d/"graph.nt.gz"),json_sha256=sha(d/"snapshot.json.gz")))
        print(name,len(g),counts,flush=True)
        names.append(name)
    dump(out/"datasets.json",names)
if __name__=="__main__": prepare_files()

