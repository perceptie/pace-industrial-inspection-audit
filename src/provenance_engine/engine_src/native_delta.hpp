#pragma once
#include "audit.hpp"
inline bool matches(J q,J r){
    auto target=val(q,"target");return target.empty()||target=="all"||target==val(r,"split");
}
inline J local_audit(J a,J row){
    J one=json_object_new_object(),rr=json_object_new_array();
    json_object_object_foreach(a,k,v){if(string(k)!="rows")json_object_object_add(one,k,json_object_get(v));}
    json_object_array_add(rr,json_object_get(row));json_object_object_add(one,"rows",rr);return one;
}
struct Maintained {
    J a,q;string k,scope;int n=0;array<int,3> checks{};array<int,2> classes{};
    Metrics m;map<R,int> masses;map<string,map<string,int>> groups,units;int missing=0,conflict=0,overlap=0;
    Edges mapping;vector<string> path;map<pair<string,string>,set<string>> uses;
    R threshold;int tie;
    Maintained(J facts,J claim):a(facts),q(claim),k(val(q,"kind")),scope(val(q,"scope")),threshold(at(q,"threshold")?R(val(q,"threshold")):R(4)),tie(json_object_get_int(at(q,"tie"))){
        if(scope.empty())scope="release_unit";
        path=scope_path(a,scope);mapping=edge_index(a,path);
        for(auto r:rows(a,"rows"))change(r,1);
    }
    template<class K> static void bump(map<K,int>&h,const K& key,int d){if(!(h[key]+=d))h.erase(key);}
    void around(const string&u,int d){
        if(units[u].empty())return;auto walk=resolve_scope(u,path,mapping);
        for(auto &key:walk.visited){if(d>0)uses[key].insert(u);else uses[key].erase(u);}
        missing+=d*int(walk.missing);conflict+=d*int(walk.conflict);
        for(auto &g:walk.gs){auto &refs=groups[g];overlap-=int(refs.size()>1);for(auto &[s,f]:units[u])bump(refs,s,d*f);overlap+=int(refs.size()>1);}
    }
    void mapdelta(const string&edge,const string&u,const string&g,int d){auto key=make_pair(edge,u);auto touched=uses[key];
        for(auto &unit:touched)around(unit,-1);bump(mapping[key],g,d);for(auto &unit:touched)around(unit,1);}
    void change(J r,int d){
        if(!matches(q,r))return;n+=d;
        if(k=="split_separation"){auto u=val(r,"u");around(u,-1);bump(units[u],val(r,"split"),d);around(u,1);return;}
        int y=json_object_get_int(at(r,"y"));
        if(k=="target_class_support"){if(at(r,"y")&&(y==0||y==1))classes[y]+=d;return;}
        if(k=="scoring_protocol"){
            if(!at(r,"scores")||!at(r,"weights")){checks[U]+=d;return;}
            auto ss=rows(r,"scores"),ws=rows(r,"weights");if(ss.empty()||ss.size()!=ws.size()){checks[X]+=d;return;}
            map<R,int> h;vector<R> w;R total=0;
            try{for(size_t i=0;i<ss.size();i++){R z(str(ws[i])),s(str(ss[i]));if(z<=0){checks[X]+=d;return;}w.push_back(z);total+=z;h[s]++;}}
            catch(...){checks[X]+=d;return;}
            auto mode=val(q,"mass");if(mode=="frame"||mode=="inverse"){for(auto z:w){R z2=mode=="frame"?z:R(z*w.size());bump(masses,z2,d);}}else bump(masses,total,d);
            classes[y]+=d;m.add(y,h,d,threshold,tie);return;
        }
        auto one=local_audit(a,r);auto [state,unused]=decision(one,q);checks[state]+=d;json_object_put(one);
    }
    pair<int,Scores> result(){
        int v=P;Scores s;
        if(!n)v=U;
        else if(k=="split_separation")v=overlap||conflict?X:missing||!flag(a,"complete")?U:P;
        else if(k=="target_class_support")v=classes[0]&&classes[1]?P:U;
        else if(k=="scoring_protocol"){v=checks[X]?X:checks[U]||!classes[0]||!classes[1]?U:masses.size()!=1?X:P;
            if(!checks[X]&&!checks[U]&&classes[0]&&classes[1])s=m.result(threshold);}
        else v=checks[X]?X:checks[U]?U:P;
        if(at(q,"required_scope")&&val(q,"required_scope")!=scope&&v==P)v=U;
        return {v,s};
    }
};
inline string native_delta(J envelope){
    J b=at(envelope,"before"),a=at(b,"audit"),patch=at(envelope,"patch");
    if(!a)throw runtime_error("native row deltas require normalized audit input");
    bool valid=sha(canon(a))==val(b,"digest");
    map<string,J> by;for(auto r:rows(a,"rows"))by[val(r,"u")]=r;
    vector<Maintained> states;for(auto q:rows(b,"claims"))states.emplace_back(a,q);
    for(auto newrow:rows(patch,"rows")){
        auto u=val(newrow,"u");auto old=by.find(u);
        for(auto &st:states){if(old!=by.end())st.change(old->second,-1);st.change(newrow,1);}
        by[u]=newrow;
    }
    for(auto z:rows(patch,"crosswalk_add")){auto e=arr(z);
        for(auto &st:states)if(st.k=="split_separation"&&find(st.path.begin(),st.path.end(),str(e[0]))!=st.path.end())st.mapdelta(str(e[0]),str(e[1]),str(e[2]),1);
    }
    string out="[";for(auto &st:states){auto [state,score]=valid?st.result():pair<int,Scores>{X,{}};if(out.size()>1)out+=",";
        out+="{\"id\":"+quote(val(st.q,"id"))+",\"support\":"+quote(label(state))+",\"scores\":"+(score.empty()?"null":obj(score))+"}";}
    return out+"]";
}

