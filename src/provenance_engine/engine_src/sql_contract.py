"""SQLite snapshot normalization and read-only parameterized obligation plans."""
import sqlite3
from fractions import Fraction as F

from contract import compact, rational_text, routes


def inventory_json(row):
    """Encode rational inputs as text while their original Python integers are still exact."""
    normalized = dict(row)
    for key in ('scores', 'weights'):
        raw = row.get(key)
        if raw is None:
            continue
        if not isinstance(raw, (tuple, list)):
            normalized[key] = 'invalid array'
            continue
        values = []
        for value in raw:
            try:
                values.append(rational_text(value))
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                values.append(None)
        normalized[key] = values
    return compact(normalized)


def snapshot(b, actual_digest):
    a = b['audit']
    db = sqlite3.connect(':memory:')
    db.execute('pragma threads=0')
    db.execute('pragma temp_store=memory')
    db.create_function('positive', 1, lambda w: w is not None and F(w) > 0)
    db.create_function('mul', 2, lambda v, m: rational_text(F(v)*m))
    db.create_function('div', 2, lambda v, m: rational_text(F(v)/m))
    db.create_function('display_rat', 1, lambda v: str(F(v)))
    db.create_function('ge', 2, lambda s, t: int(F(s) >= F(t)))
    db.create_collation('rat', lambda a,b: (F(a)>F(b))-(F(a)<F(b)))
    class Sum:
        def __init__(self): self.v = F()
        def step(self, s): self.v += F(s)
        def finalize(self): return rational_text(self.v)
    db.create_aggregate('fsum', 1, Sum)
    db.executescript("""
      create table inventory(rid integer primary key,u text,sp text,y,j text);
      create index iu on inventory(u);
      create table edge(name,u,g,primary key(name,u,g)) without rowid;
      create table parent(c,p,primary key(c,p)) without rowid;
      create table defined(n primary key) without rowid;
      create table terminal(n primary key) without rowid;
      create table origin(n,o,primary key(n,o)) without rowid;
      create table binding(expected,actual);
      create table context(target);
      create temp view r as select i.* from inventory i, context where target='all' or i.sp=target;
      create table verdict(id text primary key, support text);
      create table candidate(id text,alt text);
      create table approval(id text,alt text);
    """)
    db.executemany('insert into inventory(u,sp,y,j) values(?,?,?,?)',
                   ((r['u'],r.get('split'),r.get('y'),inventory_json(r)) for r in a['rows']))
    db.executemany('insert or ignore into edge values(?,?,?)',
                   ((k,u,g) for k,pairs in a.get('crosswalk',{}).items() for u,g in pairs))
    db.executemany('insert or ignore into parent values(?,?)',
                   ((n,p) for n,ps in a.get('parents',{}).items() for p in ps))
    db.executemany('insert or ignore into defined values(?)', ((n,) for n in a.get('parents',{})))
    db.executemany('insert or ignore into terminal values(?)', ((n,) for n in a.get('terminals',[])))
    db.executemany('insert or ignore into origin values(?,?)',
                   ((n,o) for n,origins in a.get('origins',{}).items() for o in origins))
    db.execute('insert into binding values(?,?)',(b.get('digest'),actual_digest))
    by_id = {q['id']:q for q in b['claims']}
    for q in b['claims']:
        names = list(q.get('alternatives', []))
        narrow = q.get('narrower_claim')
        if narrow is not None:
            names.append(narrow)
            other = by_id.get(narrow)
            if (other and other['kind'] == q['kind'] and other.get('task_id') == q.get('task_id')
                    and [q.get('scope'), other.get('scope')] in b.get('scope_reclassifications', [])):
                db.execute('insert into approval values(?,?)',(q['id'],narrow))
        db.executemany('insert into candidate values(?,?)',((q['id'],n) for n in names))
    db.executemany('insert into approval values(?,?)',b.get('approvals',[]))
    return db


def bind_claim(db, q):
    db.execute('delete from context')
    db.execute('insert into context values(?)',(q.get('target','all'),))
    if q['kind'] != 'scoring_protocol':
        return
    db.executescript("""
      drop table if exists parts;
      drop table if exists shape;
      drop table if exists v;
      create temp table parts as
        select r.rid, 'scores' k,x.key i,x.value v from r,json_each(j,'$.scores') x
        where json_type(j,'$.scores')='array'
        union all select r.rid,'weights',x.key,x.value from r,json_each(j,'$.weights') x
        where json_type(j,'$.weights')='array';
      create index part_key on parts(rid,k,i);
      create temp table shape as
        with keys(k) as (values('scores'),('weights'))
        select r.rid,r.u,r.y,k,json_array_length(j,'$.'||k) m,
          json_type(j,'$.m')='integer' and (j->>'$.m')=0 declared_zero,
          json_type(j,'$.'||k)='array' and json_type(j,'$.m') is not null and
            (json_type(j,'$.m')!='integer' or json_array_length(j,'$.'||k) is not (j->>'$.m')) wrong_length,
          case when json_type(j,'$.'||k) is null or json_type(j,'$.'||k)='null' then 'missing'
          when json_type(j,'$.'||k)!='array' or (json_array_length(j,'$.'||k)=0 and json_type(j,'$.m') is null) or
          exists(select 1 from parts p where p.rid=r.rid and p.k=keys.k
             and (v is null or (p.k='weights' and not positive(v)))) then 'invalid' end problem
        from r cross join keys;
      create index shape_key on shape(rid,k);
      create temp table v as select s.rid,s.u,s.y,p.v s,w.v w,s.m
        from shape s join shape ws on ws.rid=s.rid and ws.k='weights'
        join parts p on p.rid=s.rid and p.k='scores'
        join parts w on w.rid=p.rid and w.k='weights' and w.i=p.i
        where s.k='scores' and s.problem is null and ws.problem is null and s.m=ws.m and s.y in (0,1);
    """)


def first(body):
    return 'select * from (' + body + ') order by 1,2,3,4 limit 1'


def plan(q, a, bound):
    """Each issue SELECT returns the minimum tuple at the strongest observed truth rank."""
    query = [('issues', 'select 0,?,?,? from binding where expected is not actual',
              ['binding.digest','audit','snapshot digest mismatch'])]
    if not bound:
        return query
    def issue(sql, *params):
        query.append(('issues', first(sql), list(params)))
    target = q.get('target','all')
    scope = q.get('scope','release_unit')
    k = q['kind']
    if k != 'cross_release_split_drift':
        issue("select 1,'inventory.target',?,'empty target' where not exists(select 1 from r)",target)
    required = q.get('required_scope',scope)
    if k!='split_separation' or scope!='release_unit':
        issue("select 1,'scope.required',?,? where ?!=?",scope,required,scope,required)
    if k == 'split_separation' or required != 'release_unit':
        paths = compact(routes(a, required))
        issue("""with recursive paths(i,n) as (select key,json_array_length(value) from json_each(?1)),
          stages(i,j,name) as (select p.key,s.key,s.value from json_each(?1) p,json_each(p.value) s),
          walk(i,j,u,g) as (select i,0,u,u from paths cross join r
            union select w.i,w.j+1,w.u,e.g from walk w join stages s using(i,j)
            join edge e on e.name=s.name and e.u=w.g),
          finals as (select distinct u,g from walk join paths using(i) where j=n),
          neighbors as (select name,u,g,lead(g) over(partition by name,u order by g) g2,
                         row_number() over(partition by name,u order by g) rn from edge),
          images as (select u,g,lead(g) over(partition by u order by g) g2,
                       row_number() over(partition by u order by g) rn from finals),
          splits as (select distinct g,sp from finals join r using(u) where sp is not null),
          overlap as (select g,sp,lead(sp) over(partition by g order by sp) sp2,
                       row_number() over(partition by g order by sp) rn from splits)
          select 0,'scope.agreement',u,json_array(g,g2) from images where rn=1 and g2 is not null
          union all select 0,'scope.function',w.u,json_array(s.name,w.g,e.g,e.g2) from walk w
            join stages s using(i,j) join neighbors e on e.name=s.name and e.u=w.g where e.rn=1 and e.g2 is not null
          union all select 1,'scope.mapping',w.u,json_array(s.name,w.g) from walk w join stages s using(i,j)
            where not exists(select 1 from edge e where e.name=s.name and e.u=w.g)
          union all select 1,'split.assignment',u,'missing split' from r where ?3 and sp is null
          union all select 0,'split.disjoint',g,json_array(sp,sp2) from overlap where ?3 and rn=1 and sp2 is not null
          union all select 1,'inventory.complete','all','open inventory' where ?3 and not ?2""",paths,int(bool(a.get('complete'))),int(k=='split_separation'))
    if k == 'cross_release_split_drift':
        pair = q.get('direction')
        issue("""with relevant as (
                select u,nullif(sp,'') curr,nullif(j->>'$.orig','') orig from inventory
                where ?1='all' or sp=?1 or nullif(sp,'') is null),
              endpoints as (select u from relevant where curr is null or orig is null)
          select 0,'split.drift',u,json_array(orig,curr) from relevant
            where orig!=curr and (?2 is null or (orig=?2 and curr=?3))
          union all select 1,'drift.endpoint',u,'missing split endpoint' from endpoints
          union all select 1,'drift.coverage',?1,'open inventory'
            where not ?4 and not exists(select 1 from endpoints)
            and not exists(select 1 from json_each(?5) where json_type(?5)='array'
                           and type='text' and value in ('all',?1))""",
              target, pair and pair[0], pair and pair[1], int(a.get('complete') is True),
              compact(a.get('closed_targets')))
    elif k in ('declared_inputs_lineage','observed_inputs_trace'):
        fields = q['fields']
        if k == 'observed_inputs_trace':
            trace = a.get('trace')
            fields = trace['fields'] if trace is not None else []
            issue("""select 1,'trace.complete','trace',? where ?=0 union all
                     select 0,'trace.declarations',value,'undeclared field' from json_each(?)
                     where value not in(select value from json_each(?))""",
                  'missing' if trace is None else 'incomplete',int(bool(trace and trace.get('complete'))),
                  compact(fields),compact(q['fields']))
        issue("""with recursive reach(n) as (select value from json_each(?1)
                   union select p from parent join reach on c=n),
              closure(start,n) as (select c,p from parent join reach on c=n
                   union select start,p from closure join parent on c=n),
              allowed(n) as (select value from json_each(?2))
              select 0,'lineage.cycle',start,'reachable cycle' from closure where start=n
              union all select 0,'lineage.origin',n,'generated_empty_normal' from reach join origin using(n)
                where o='generated_empty_normal' and 'target_label' not in allowed
              union all select 1,'lineage.source',n,'unresolved terminal' from reach
                where not exists(select 1 from parent where c=n) and (n in defined or n not in terminal)
              union all select 0,'lineage.source',n,'forbidden terminal' from reach
                where n not in defined and n in terminal and n not in allowed""",compact(fields),compact(q['allow']))
    elif k in ('exact_join_fact','named_associations','paired_payload_validation'):
        role = q.get('role','inventory')
        issue("""with jr as (select u,json_extract(j,?1) c,json_type(j,?1) typ,
                       (?2 or coalesce(j->>'$.complete',0)) closed from r), problems as (
          select u,case when c is null then 'missing' when typ!='integer' or c<0 then 'invalid'
               when ?3 and not closed then 'open' when not ?3 and c=0 then 'zero' end reason,closed from jr)
          select case when reason='invalid' or (reason='zero' and closed) then 0 else 1 end,
                 'join.count',u,?4||':'||reason from problems where reason is not null""",
              '$.'+role,int(bool(a.get('join_complete'))),int(k=='exact_join_fact'),role)
        if k == 'paired_payload_validation':
            issue("""with keys(k) as (values('decoded'),('paired'),('sync')),
                     facts as (select u,k,coalesce(json_type(j,'$.'||k),'null') typ from r,keys)
                     select case typ when 'false' then 0 else 1 end,'payload.'||k,u,
                     case typ when 'false' then 'false' else 'unresolved' end from facts where typ!='true'""")
    if k in ('scoring_protocol','target_class_support'):
        issue("""select 1,'scoring.classes','target','binary classes unresolved'
            where (select count(distinct y) from r where y in (0,1))!=2
            or exists(select 1 from r where y is null or y not in(0,1))""")
    if k == 'scoring_protocol':
        issue("""select case problem when 'invalid' then 0 else 1 end,'scoring.'||k,u,problem
            from shape where problem is not null
            union all select 0,'scoring.views',u,'length mismatch' from shape where wrong_length
            union all select 1,'scoring.views',s.u,'zero views' from shape s join shape w using(rid)
            where s.k='scores' and w.k='weights' and s.declared_zero and s.m=0 and w.m=0
            and s.problem is null and w.problem is null
            union all select 0,'scoring.views',s.u,'length mismatch' from shape s join shape w using(rid)
            where s.k='scores' and w.k='weights' and s.problem is null and w.problem is null and s.m!=w.m""")
        mode = q.get('mass','unit')
        expr = {'unit':"select u,0 i,fsum(v) w from weights group by rid",
                'frame':"select u,i,v w from weights",
                'inverse':"select u,i,mul(v,m) w from weights"}[mode]
        issue("""with weights as (select s.rid,s.u,s.m,p.i,p.v from shape s join parts p using(rid,k)
                    where k='weights' and problem is null), raw as (""" + expr + """),
              samples as (select u,i,w,display_rat(w) label from raw),
              a as (select * from samples order by u,i,label limit 1),
              b as (select s.* from samples s,a where s.w!=a.w order by s.u,s.i,s.label limit 1)
              select 0,'scoring.mass',?,json_array(json_array(a.u,a.i,a.label),json_array(b.u,b.i,b.label)) from a,b""",mode)
        query.append(('score_ready',"""select not exists(select 1 from shape where problem is not null or wrong_length or m=0)
            and not exists(select 1 from shape s join shape w using(rid) where s.m!=w.m)
            and (select count(distinct y) from r where y in(0,1))=2
            and not exists(select 1 from r where y is null or y not in(0,1))""",[]))
        for scheme, expr in {
            'supplied':'select y,s,w from v','frame':"select y,s,'1/1' from v",
            'ub_frame':"select y,s,div('1/1',m) from v",
            'unit':"select y,div(fsum(s),m),'1/1' from v group by rid",
            'majority_unit':"""select y,case when 2*sum(ge(s,?1))=m then ?2
                    when 2*sum(ge(s,?1))>m then '1/1' else '0/1' end,'1/1' from v group by rid"""
        }.items():
            sql = ("""with bins(y,s,w) as (""" + expr + """) select s collate rat,
                 fsum(case when y=0 then w else '0/1' end),fsum(case when y=1 then w else '0/1' end)
                 from bins group by s collate rat order by s collate rat""")
            params = [rational_text(q.get('threshold',4)),rational_text(q.get('tie',0))] if scheme=='majority_unit' else []
            query.append((scheme,sql,params))
    return query


AUTH = """select case when v.support='SUPPORTED' then 'ALLOWED'
              when min(a.alt) is not null then 'RECLASSIFY' else 'BLOCKED' end,
              case when v.support!='SUPPORTED' then min(a.alt) end from verdict v
          left join (select c.id,c.alt from candidate c join approval using(id,alt)
                     join verdict w on w.id=c.alt and w.support='SUPPORTED' where c.id!=c.alt) a using(id)
          where v.id=? group by v.id"""


def scores_from_bins(name, bins, threshold):
    neg=pos=prior=correct0=correct1=twice=F()
    for s,n,p in bins:
        n,p=F(n),F(p)
        high=F(s)>=(1 if name=='majority_unit' else threshold)
        neg+=n; pos+=p; correct0+=n*(not high); correct1+=p*high
        twice+=p*(2*prior+n); prior+=n
    out={name+'_ba':str((correct0/neg+correct1/pos)/2)}
    if name!='majority_unit':
        out[name+'_auroc']=str(twice/(2*neg*pos))
    return out
