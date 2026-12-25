#pragma once
#include "native.hpp"
inline bool ishash(string s){return s.size()==64&&s.find_first_not_of("0123456789abcdef")==string::npos;}
struct Legacy {
    J b,q,t,snap;map<string,J> evidence;int st=P;bool applied=false;Scores score;
    void check(int status){applied=true;st=max(st,status);}
    J load(string role,string kind,string scope="release_unit"){
        auto e=evidence[val(at(q,"evidence"),role)];if(!e){check(U);return nullptr;}
        if(val(e,"kind")!=kind){check(X);return nullptr;}if(val(e,"scope")!=scope){check(U);return nullptr;}
        if(!ishash(val(snap,"sha256"))||!ishash(val(e,"snapshot_sha256"))||!ishash(val(e,"payload_sha256"))||val(snap,"id").empty()||val(e,"snapshot_id").empty()){check(U);return nullptr;}
        if(val(snap,"sha256")!=val(e,"snapshot_sha256")||val(snap,"id")!=val(e,"snapshot_id")||sha(canon(at(e,"payload")))!=val(e,"payload_sha256")){check(X);return nullptr;}
        check(P);return at(e,"payload");
    }
    vector<J> inventory(bool full=true){
        auto p=load("inventory","inventory");if(!p)return {};auto rr=rows(p,"rows");if(rr.empty()){check(X);return {};}
        map<string,set<string>>owner;for(auto r:rr){for(auto k:{"unit","view","split","label"})if(val(r,k).empty()){check(X);return {};}
            owner[val(r,"view")].insert(val(r,"unit"));}
        for(auto &[k,v]:owner)if(v.size()>1)check(X);
        if(full&&!flag(p,"complete"))check(U);return rr;
    }
    void split(){
        auto rr=inventory();if(rr.empty())return;string scope=val(q,"scope");if(scope.empty())scope=val(t,"split_scope");
        map<string,set<string>> m,g;if(scope!="release_unit"){auto p=load("crosswalk","crosswalk",scope);if(!p)return;
            for(auto r:rows(p,"pairs"))m[val(r,"unit")].insert(val(r,"group"));for(auto &[u,gs]:m)if(gs.size()>1)check(X);}
        for(auto r:rr){auto u=val(r,"unit");if(scope=="release_unit")m[u]={u};if(m[u].empty())check(U);for(auto gid:m[u])g[gid].insert(val(r,"split"));}
        for(auto &[id,s]:g)if(s.size()>1)check(X);
    }
    void lineage(bool runtime){
        auto sc=val(t,"decision_unit");auto m=load("manifest","input_manifest",sc),l=load("lineage","field_lineage",sc);auto use=m;
        if(runtime){use=load("trace","runtime_trace",sc);if(use){
            if(!flag(use,"complete")||val(use,"run_id").empty()||!ishash(val(use,"loader_source_sha256"))||!ishash(val(use,"input_artifact_sha256")))check(U);
            if(m){auto declared=strs(at(m,"fields"));for(auto f:strs(at(use,"fields")))if(!declared.contains(f))check(X);}}}
        if(!use||!l)return;auto fields=strs(at(use,"fields")),known=strs(at(l,"known_sources")),allow=strs(at(t,"allowed_inputs"));if(fields.empty())check(X);
        function<void(string,set<string>)> walk=[&](string f,set<string> path){
            if(!path.insert(f).second){check(X);return;}auto pp=at(at(l,"parents"),f);
            if(pp){if(arr(pp).empty())check(U);for(auto parent:arr(pp))walk(str(parent),path);}
            else check(!known.contains(f)?U:allow.contains(f)?P:X);};
        for(auto f:fields)walk(f,{});
    }
    void joins(string kind){
        bool paired=kind!="join_inventory_fact",pay=kind=="paired_payload_evaluation",local=at(q,"target_units")&&paired&&!pay;
        auto need=strs(at(t,"required_modalities"));if(paired&&need.empty())return;
        auto rr=inventory(!local||flag(q,"require_complete_inventory"));auto j=load("joins","header_joins");if(rr.empty()||!j)return;
        map<string,set<string>> labs;for(auto r:rr)labs[val(r,"unit")].insert(val(r,"label"));
        auto subset=strs(at(q,"subset_labels")),targets=strs(at(q,"target_units"));if(!local)for(auto &[u,ls]:labs){if(ls.size()!=1)check(X);if(subset.empty()||subset.contains(*ls.begin()))targets.insert(u);}
        map<string,vector<J>> grouped;for(auto r:rows(j,"records"))grouped[val(r,"unit")].push_back(r);
        auto mods=strs(at(j,"modalities")),complete_units=strs(at(j,"complete_units"));
        if(targets.empty())check(U);bool complete=flag(j,"complete");if(!local&&!complete)check(U);
        if(paired&&!includes(mods.begin(),mods.end(),need.begin(),need.end()))check(U);
        for(auto u:targets){
            if(!labs.contains(u))check(U);auto &gr=grouped[u];if(gr.size()>1){check(X);continue;}if(gr.empty()){check(U);continue;}
            auto r=gr[0];auto c=at(r,"match_count");
            if(c&&(!json_object_is_type(c,json_type_int)||json_object_get_int(c)<0))check(X);
            vector<J>counts;if(!paired||(need.size()==1&&mods==need))counts.push_back(c);else for(auto name:need)counts.push_back(at(at(r,"modality_counts"),name));
            for(auto z:counts){if(!z)check(U);else if(!json_object_is_type(z,json_type_int)||json_object_get_int(z)<0)check(local?X:U);
                else if(paired&&json_object_get_int(z)==0)check((complete||(local&&complete_units.contains(u)))&&includes(mods.begin(),mods.end(),need.begin(),need.end())?X:U);}
        }
        if(pay){auto p=load("payload","paired_payload_validation");if(!p)return;map<string,J> items;for(auto r:rows(p,"records")){auto u=val(r,"unit");if(items.contains(u))check(X);items[u]=r;}
            for(auto u:targets)for(auto k:{"decoded","physical_pair","synchronized"}){auto z=at(items[u],k);check(!z||!json_object_is_type(z,json_type_boolean)?U:json_object_get_boolean(z)?P:X);}}
    }
    void scoring(){
        if(val(q,"scope")!="release_unit"||val(t,"decision_unit")!="release_unit"){check(X);return;}
        auto us=load("units","scoring_units"),ps=load("predictions","fixed_predictions"),ws=load("weights","scoring_weights"),pr=load("scorer","scoring_protocol");if(!us||!ps||!ws||!pr)return;
        auto rr=rows(us,"rows");if(rr.empty()){check(X);return;}if(!flag(us,"complete_target"))check(U);
        map<string,J> pred,weight;set<string> view,observed;map<string,vector<J>> group;auto target=strs(at(q,"target_units"));
        for(auto r:rr){auto u=val(r,"unit");observed.insert(u);if(at(q,"target_units")&&!target.contains(u))continue;
            if(!view.insert(val(r,"view")).second||u.empty()||val(r,"view").empty()){check(X);return;}group[u].push_back(r);}
        if(at(q,"target_units")&&(target.empty()||!includes(observed.begin(),observed.end(),target.begin(),target.end()))){check(U);return;}
        for(auto r:rows(ps,"rows")){auto v=val(r,"view");if(pred.contains(v)){check(X);return;}pred[v]=at(r,"prediction");}
        for(auto r:rows(ws,"rows")){auto v=val(r,"view");if(weight.contains(v)){check(X);return;}weight[v]=at(r,"weight");}
        string agg=val(pr,"aggregation"),est=val(t,"estimand");if(val(pr,"metric")!="balanced_accuracy"){check(X);return;}
        auto tb=at(pr,"tie_break");if(agg=="majority_unit"&&(!tb||!json_object_is_type(tb,json_type_int)||json_object_get_int(tb)>1)){check(X);return;}
        if(!((agg=="none"&&(est=="frame_ba"||est=="unit_balanced_frame_ba"))||((agg=="majority_unit"||agg=="constant_unit")&&est=="unit_ba")))check(X);
        set<R> masses,weights,inverse;R cm[2][2]{};
        for(auto &[u,rs]:group){int y=json_object_get_int(at(rs[0],"y")),pos=0;R m=0;
            for(auto r:rs){if(json_object_get_int(at(r,"y"))!=y||y<0||y>1){check(X);return;}auto id=val(r,"view");if(!pred[id]||!weight[id]){check(U);return;}
                int p=json_object_get_int(pred[id]);if(!json_object_is_type(pred[id],json_type_int)||p<0||p>1){check(X);return;}
                R w;try{w=R(str(weight[id]));}catch(...){check(X);return;}if(w<=0){check(X);return;}
                weights.insert(w);inverse.insert(w*rs.size());m+=w;pos+=p;if(agg=="none")cm[y][p]+=w;}
            masses.insert(m);if(agg!="none"){if(agg=="constant_unit"&&pos&&pos!=int(rs.size())){check(X);return;}
                int p=2*pos==int(rs.size())?json_object_get_int(tb):2*pos>int(rs.size());cm[y][p]+=m;}
        }
        if((est=="frame_ba"?weights:est=="unit_ba"?masses:inverse).size()!=1)check(X);
        R n=cm[0][0]+cm[0][1],p=cm[1][0]+cm[1][1];if(p*n==0){check(U);return;}
        score={{"tn",frac(cm[0][0])},{"fp",frac(cm[0][1])},{"fn",frac(cm[1][0])},{"tp",frac(cm[1][1])},{"balanced_accuracy",frac((cm[0][0]/n+cm[1][1]/p)/2)}};
    }
    explicit Legacy(J bundle,J claim):b(bundle),q(claim),t(nullptr),snap(at(b,"snapshot")){
        for(auto item:rows(b,"tasks"))if(val(item,"id")==val(q,"task_id"))t=item;
        for(auto e:rows(b,"evidence"))evidence[val(e,"id")]=e;
    }
    void eval(){if(!t){check(U);return;}for(auto k:{"target","decision_unit","allowed_inputs","split_scope","estimand"})if(!at(t,k)){check(U);return;}
        auto kinds=strs(at(q,"requires"));if(kinds.empty())kinds.insert(val(q,"kind"));
        for(auto k:kinds){if(k=="split_disjointness")split();else if(k=="scoring_protocol")scoring();else if(k=="runtime_input_policy"||k=="declared_input_policy")lineage(k=="runtime_input_policy");else joins(k);}
        if(!applied)st=U;
    }
};
inline string legacy_report(J b){
    string out="[";for(auto q:rows(b,"claims")){Legacy e(b,q);e.eval();if(out.size()>1)out+=",";out+="{\"id\":"+quote(val(q,"id"))+",\"support\":"+quote(label(e.st))+",\"scores\":"+(e.score.empty()?"null":obj(e.score))+"}";}return out+"]";
}

