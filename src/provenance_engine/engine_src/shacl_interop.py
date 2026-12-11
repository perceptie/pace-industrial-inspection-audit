"""Compare the compiled SQLite triple-store fragment to pySHACL on all 160 encoded controlled graphs."""
import json,sys
from urllib.parse import quote
from pathlib import Path
from workload import ROOT
sys.path.insert(0,str(ROOT/'deps'))
from rdflib import Graph,BNode,URIRef,Literal,Namespace
from rdflib.namespace import RDF,SH
from rdflib.collection import Collection
import pyshacl,rdflib
from fixtures import cases
from audit_studies import E
from shape_claims import shapes_for
def iri(s):return URIRef('urn:pace:'+quote(str(s),safe=''))
def standard(b,q):
    store,shapes,nonempty=shapes_for(b,q)
    data=Graph();sg=Graph()
    for s,p,o in store.db.execute('select s,p,o from triple'):
        pred=RDF.type if p=='a' else iri(p);obj=iri(o) if p in ('a','unit','owner','row') else Literal(o)
        data.add((iri(s),pred,obj))
    for j,sh in enumerate(shapes):
        n=iri('shape'+str(j));p=BNode()
        sg.add((n,RDF.type,SH.NodeShape));sg.add((n,SH.targetClass,iri(sh.target)));sg.add((n,SH.property,p));sg.add((p,SH.path,iri(sh.path)))
        if sh.min_count:sg.add((p,SH.minCount,Literal(sh.min_count)))
        if sh.max_count is not None:sg.add((p,SH.maxCount,Literal(sh.max_count)))
        if sh.value_class:sg.add((p,SH['class'],iri(sh.value_class)))
        if sh.allowed:
            head=BNode();Collection(sg,head,[Literal(x) for x in sh.allowed]);sg.add((p,SH['in'],head))
        elif not nonempty and j==len(shapes)-1:sg.add((p,SH['in'],RDF.nil))
    official=bool(pyshacl.validate(data,shacl_graph=sg,inference='none',advanced=False)[0])
    compiled=nonempty and all(store.validate(sh) for sh in shapes)
    return dict(data_triples=len(data),shape_triples=len(sg),compiled=compiled,pyshacl=official,match=compiled==official)
if __name__=='__main__':
    suites=[]
    for p in (E/'revision_20261010/contract/fixtures.json',E/'revision_20261011/core/fixtures_v3.json'):suites+=json.load(p.open())
    suites+=cases();rr=[]
    for c in suites:
        b=c['bundle'];rr.append(dict(id=c['id'],**standard(b,b['claims'][0])))
    (ROOT/'results/shacl_interoperability.json').write_text(json.dumps(dict(pyshacl=pyshacl.__version__,rdflib=rdflib.__version__,cases=rr),indent=2))
    print('agreements',sum(r['match'] for r in rr),'/',len(rr));assert all(r['match'] for r in rr)

