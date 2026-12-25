"""A relational RDF triple store and a compiled SHACL Core fragment.
RDF terms use disjoint identifiers. Graphs have simple predicate paths and asserted classes (no class hierarchy).
The shape table is an internal compiled representation of sh:property triples and sh:in RDF lists.
"""
import sqlite3
from dataclasses import dataclass
@dataclass(frozen=True)
class Shape:
    target:str
    path:str
    min_count:int=0
    max_count:int|None=None
    value_class:str|None=None
    allowed:tuple=()
    target_node:bool=False
class Graph:
    def __init__(self):
        self.db=sqlite3.connect(':memory:')
        self.db.execute('create table triple(s,p,o,primary key(s,p,o)) without rowid')
    def add(self,rows):
        self.db.executemany('insert or ignore into triple values(?,?,?)',rows)
    def seal(self):
        self.db.execute('create index if not exists pos on triple(p,o,s)')
    def validate(self,shape):
        tests=[]; args=[shape.target,shape.path] if shape.target_node else [shape.path,shape.target]
        if shape.min_count:
            tests.append('count(v.o)<?');args.append(shape.min_count)
        if shape.max_count is not None:
            tests.append('count(v.o)>?');args.append(shape.max_count)
        if shape.value_class:
            tests.append("sum(v.o is not null and not exists(select 1 from triple c where c.s=v.o and c.p='a' and c.o=?))>0");args.append(shape.value_class)
        if shape.allowed:
            tests.append('sum(v.o is not null and v.o not in ('+','.join('?'*len(shape.allowed))+'))>0');args.extend(shape.allowed)
        if not tests: return True
        sql="""select t.s from triple t left join triple v on v.s=t.s and v.p=?
        where t.p='a' and t.o=? group by t.s having """+' or '.join(tests)+' limit 1'
        if shape.target_node:
            sql="select t.s from (select ? s) t left join triple v on v.s=t.s and v.p=? group by t.s having "+' or '.join(tests)+' limit 1'
        return self.db.execute(sql,args).fetchone() is None
def scale(u,s,d,k):
    from workload import lineage
    g=Graph()
    def triples():
        v=0
        for i,r in enumerate(u):
            yield i,'a','Unit';yield i,'label',int(r['y']);yield i,'split',int(r['split'])
            if r['group']>=0: yield i,'group',int(r['group'])
            for j in range(int(r['m'])):
                node=-1-v;yield node,'a','View';yield node,'owner',i;yield node,'score',int(s[v]);v+=1
        parents,claims=lineage(d,k)
        for child,parent in parents.items(): yield child,'parent',parent;yield child,'a','Field'
        yield 'rgb','a','Field'
        for name,field in claims.items():
            yield name,'a','Claim';yield name,'field',field
            yield name,'units','inventory';yield name,'scores','predictions'
        yield 'inventory','a','Inventory';yield 'predictions','a','Predictions'
    g.add(triples());g.seal()
    shapes=[Shape('View','owner',1,1,'Unit'),Shape('View','score',1,1,allowed=tuple(range(8))),
            Shape('Unit','label',1,1,allowed=(0,1)),Shape('Unit','split',1,1,allowed=(0,1)),
            Shape('Unit','group',0,1),Shape('Field','parent',0,1,'Field'),Shape('Claim','field',1,1,'Field')]
    physical=g.validate(Shape('Unit','group',1,1))
    policies=[('units','Inventory'),('original_split','OriginalSplit'),('field','Field'),('trace','Trace'),('header','Association'),('payload','Payload'),('scores','Predictions'),('units','Inventory')]
    batch=[]
    for i in range(k):
        path,cls=policies[i%8];ok=g.validate(Shape(f'claim{i}',path,1,1,cls,target_node=True))
        if i%8==0 and i//8%2==0:ok=ok and physical
        batch.append('SUPPORTED' if ok else 'UNSUPPORTED')
    return {'conforms':all(g.validate(shape) for shape in shapes),'focus_claims':k,'claim_verdicts':batch}

