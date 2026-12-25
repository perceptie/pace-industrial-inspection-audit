"""Independent failure controls. Mutate RDF evidence and require the appropriate shape to report."""
from pyshacl import validate
from rdflib import Literal
from rdflib.namespace import RDF,SH,PROV
from a2_rdf import synthetic,graph_for,shapes,iri,E
from common import *
def bad(g,subject,predicate):
    old=next(g.objects(subject,predicate))
    g.remove((subject,predicate,old))
def checks():
    graph=graph_for(synthetic(24));sg=shapes()
    cases=[("asset",iri("physical_asset","a0"),RDF.type,PROV.Entity,None,"Asset-provType"),
           ("mission",iri("mission","m0"),RDF.type,PROV.Activity,None,"Mission-provType"),
           ("platform",iri("platform","platform1"),RDF.type,PROV.Agent,None,"wasAssociatedWith"),
           ("sensor",iri("entry",7),E.sensor,Literal(1),Literal(0),"sensor_paired-zero"),
           ("capture",iri("capture","0/0"),RDF.type,PROV.Entity,None,"Capture-provType"),
           ("ledger",iri("entry",3),PROV.wasDerivedFrom,iri("unit","u3"),None,"wasDerivedFrom"),
           ("evaluation",iri("claim","rgb_policy"),PROV.used,E.snapshot,None,"used"),
           ("scoring",iri("entry",1),E.invMass,Literal("1"),Literal("2"),"unequalInverseMass")]
    out=[]
    for name,subject,p,old,new,expected in cases:
        triple=(subject,p,old)
        assert triple in graph,triple
        graph.remove(triple)
        if new is not None:graph.add((subject,p,new))
        _,report,_=validate(graph,shacl_graph=sg,inference="none")
        matches=[]
        for r in report.subjects(RDF.type,SH.ValidationResult):
            shape=str(report.value(r,SH.sourceShape))
            focus=str(report.value(r,SH.focusNode))
            if expected in shape and (name in ("platform","scoring","sensor") or focus==str(subject)):
                matches.append(dict(focus=focus,shape=shape))
        out.append(dict(mutation=name,detected=bool(matches),shape_results=matches))
        if new is not None:graph.remove((subject,p,new))
        graph.add(triple)
    dump(OUT/"a2/shape_controls.json",out)
    assert all(r["detected"] for r in out),out
if __name__=="__main__":checks()

