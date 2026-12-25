#pragma once
#include "native.hpp"
#include "legacy.hpp"
using Edges=map<pair<string,string>,map<string,int>>;
inline vector<string> scope_path(J a,const string&scope){
    if(scope=="release_unit")return {};auto p=at(at(a,"scope_paths"),scope);if(!p)return {scope};
    vector<string> path;for(auto e:arr(p))path.push_back(str(e));return path;
}
inline Edges edge_index(J a,const vector<string>&path){
    Edges idx;for(auto &e:path)for(auto pair:arr(at(at(a,"crosswalk"),e))){auto v=arr(pair);idx[{e,str(v[0])}][str(v[1])]++;}return idx;
}
struct Walk{set<string> gs;bool missing=false,conflict=false;vector<pair<string,string>> visited;};
inline Walk resolve_scope(const string&u,const vector<string>&path,const Edges&index){
    Walk w;w.gs.insert(u);for(auto &e:path){set<string> next;for(auto &src:w.gs){auto key=make_pair(e,src);w.visited.push_back(key);
        auto found=index.find(key);if(found==index.end()||found->second.empty()){w.missing=true;continue;}
        w.conflict|=found->second.size()>1;for(auto &[g,c]:found->second)next.insert(g);
    }w.gs=move(next);}return w;
}
inline int visit(J a,string field,const set<string>&allowed,set<string>path){
    if(!path.insert(field).second)return X;
    if(strs(at(at(a,"origins"),field)).contains("generated_empty_normal")&&!allowed.contains("target_label"))return X;
    if(auto p=at(at(a,"parents"),field)){auto pp=arr(p);int v=pp.empty()?U:P;for(auto f:pp)v=max(v,visit(a,str(f),allowed,path));return v;}
    return strs(at(a,"terminals")).contains(field)?(allowed.contains(field)?P:X):U;
}
inline pair<int,Scores> decision(J a,J q){
    string k=val(q,"kind"),scope=val(q,"scope"),role=val(q,"role");if(scope.empty())scope="release_unit";if(role.empty())role="inventory";
    vector<J> rr;auto target=val(q,"target");for(auto r:rows(a,"rows"))if(target.empty()||target=="all"||target==val(r,"split"))rr.push_back(r);
    if(rr.empty())return {U,{}};
    int v=at(q,"required_scope")&&val(q,"required_scope")!=scope?U:P;Scores s;
    if(k=="split_separation"){
        map<string,set<string>>gs;auto path=scope_path(a,scope);auto mapping=edge_index(a,path);
        if(!flag(a,"complete"))v=max(v,int(U));
        for(auto r:rr){auto w=resolve_scope(val(r,"u"),path,mapping);
            if(w.missing)v=max(v,int(U));if(w.conflict)v=X;for(auto &g:w.gs)gs[g].insert(val(r,"split"));}
        for(auto &[g,splits]:gs)if(splits.size()>1)v=X;
    }else if(k=="cross_release_split_drift"){
        auto dir=rows(q,"direction");for(auto r:rr){auto o=val(r,"orig"),f=val(r,"split");if(o.empty())v=max(v,int(U));else if(dir.empty()?o!=f:o==str(dir[0])&&f==str(dir[1]))v=X;}
    }else if(k=="declared_inputs_lineage"||k=="observed_inputs_trace"){
        auto fields=strs(at(q,"fields")),allow=strs(at(q,"allow"));
        if(k=="observed_inputs_trace"){auto tr=at(a,"trace");if(!tr)return {U,{}};if(!flag(tr,"complete"))v=max(v,int(U));
            auto observed=strs(at(tr,"fields"));for(auto f:observed)if(!fields.contains(f))v=X;fields=observed;}
        for(auto f:fields)v=max(v,visit(a,f,allow,{}));
    }else if(k=="target_class_support"){
        set<string> ys;for(auto r:rr)ys.insert(val(r,"y"));if(ys!=set<string>{"0","1"})v=max(v,int(U));
    }else if(k=="scoring_protocol"){
        Metrics m;set<R> mass,ws,inv;set<int> ys;bool all=true;R threshold=at(q,"threshold")?R(val(q,"threshold")):R(4);int tie=json_object_get_int(at(q,"tie"));
        for(auto r:rr){if(!at(r,"scores")||!at(r,"weights")){v=max(v,int(U));all=false;continue;}
            auto ss=rows(r,"scores"),ww=rows(r,"weights");if(ss.empty()||ss.size()!=ww.size()){v=X;all=false;continue;}
            map<R,int> h;R sum=0;try{for(size_t j=0;j<ss.size();++j){R z(str(ww[j])),p(str(ss[j]));if(z<=0){v=X;all=false;}sum+=z;ws.insert(z);inv.insert(z*ss.size());h[p]++;}}catch(...){v=X;all=false;continue;}
            mass.insert(sum);int y=json_object_get_int(at(r,"y"));ys.insert(y);m.add(y,h,1,threshold,tie);}
        if(ys.size()<2)v=max(v,int(U));else if(all){s=m.result(threshold);auto mode=val(q,"mass");if((mode=="inverse"?inv:mode=="frame"?ws:mass).size()!=1)v=X;}
    }else{
        for(auto r:rr){bool comp=flag(a,"join_complete")||flag(r,"complete");auto c=at(r,role);
            if(!c)v=max(v,int(U));else if(!json_object_is_type(c,json_type_int)||json_object_get_int64(c)<0)v=X;
            else if(k=="exact_join_fact"){if(!comp)v=max(v,int(U));}else if(!json_object_get_int64(c))v=max(v,int(comp?X:U));
            if(k=="paired_payload_validation")for(auto f:{"decoded","paired","sync"}){auto b=at(r,f);if(!b||!json_object_is_type(b,json_type_boolean))v=max(v,int(U));else if(!json_object_get_boolean(b))v=X;}
        }
    }return {v,s};
}
inline string audit(J b){
    if(!at(b,"audit"))return legacy_report(b);
    auto a=at(b,"audit");bool bad=sha(canon(a))!=val(b,"digest");string out="[";
    for(auto q:rows(b,"claims")){auto [v,s]=bad?pair<int,Scores>{X,{}}:decision(a,q);if(out.size()>1)out+=",";
        out+="{\"id\":"+quote(val(q,"id"))+",\"support\":"+quote(label(v))+",\"scores\":"+(s.empty()?"null":obj(s))+"}";}
    return out+"]";
}

