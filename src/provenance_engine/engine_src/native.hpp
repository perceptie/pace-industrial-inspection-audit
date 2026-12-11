#pragma once
#include <bits/stdc++.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <json-c/json.h>
#include <openssl/sha.h>
#include <sys/resource.h>
#include <unistd.h>
using namespace std;
using R=boost::multiprecision::cpp_rational;
using J=json_object*;
inline J at(J a,const string& k){J b=nullptr;if(a)json_object_object_get_ex(a,k.c_str(),&b);return b;}
inline string str(J a){return a?json_object_get_string(a):"";}
inline string val(J a,const string& k){return str(at(a,k));}
inline bool flag(J a,string k){auto v=at(a,k);return v && json_object_get_type(v)==json_type_boolean && json_object_get_boolean(v);}
inline vector<J> arr(J a){vector<J> v;if(a&&json_object_is_type(a,json_type_array)) for(size_t i=0;i<json_object_array_length(a);++i)v.push_back(json_object_array_get_idx(a,i));return v;}
inline vector<J> rows(J a,string k){return arr(at(a,k));}
inline set<string> strs(J a){set<string>s;for(auto v:arr(a))s.insert(str(v));return s;}
inline string quote(string s){J v=json_object_new_string(s.c_str());string r=json_object_to_json_string_ext(v,JSON_C_TO_STRING_PLAIN|JSON_C_TO_STRING_NOSLASHESCAPE);json_object_put(v);return r;}
inline string canon(J v){
    if(!v)return "null";
    auto typ=json_object_get_type(v);
    if(typ==json_type_object){map<string,J> fields;json_object_object_foreach(v,k,item){fields[k]=item;}string r="{";for(auto &[key,a]:fields){if(r.size()>1)r+=",";r+=quote(key)+":"+canon(a);}return r+"}";}
    if(typ==json_type_array){string r="[";for(auto a:arr(v)){if(r.size()>1)r+=",";r+=canon(a);}return r+"]";}
    return json_object_to_json_string_ext(v,JSON_C_TO_STRING_PLAIN|JSON_C_TO_STRING_NOSLASHESCAPE);
}
inline string sha(string s){unsigned char out[32];SHA256((const unsigned char*)s.data(),s.size(),out);ostringstream os;for(auto c:out)os<<hex<<setw(2)<<setfill('0')<<int(c);return os.str();}
inline string frac(R x){return x.str();}
enum State{P=0,U=1,X=2};
inline string label(int st){return array<string,3>{"SUPPORTED","NOT_EVALUABLE","UNSUPPORTED"}.at(st);}
using Hist=map<R,R>;
using HH=array<Hist,2>;
using Scores=map<string,string>;
inline optional<R> ba(const HH& h,R t){
    R sum=0;for(int y=0;y<2;y++){R n=0,g=0;for(auto &[s,w]:h[y]){n+=w;if((s>=t)==y)g+=w;}if(n==0)return {};sum+=g/n;}return sum/2;
}
inline optional<R> auc(const HH& h){
    map<R,array<R,2>> bins;array<R,2> n{};for(int y=0;y<2;y++)for(auto &[s,w]:h[y]){bins[s][y]+=w;n[y]+=w;}
    if(n[0]*n[1]==0)return {};R prior=0,t=0;for(auto &[s,ws]:bins){t+=ws[1]*(2*prior+ws[0]);prior+=ws[0];}return t/(2*n[0]*n[1]);
}
struct Metrics{
    HH frame,balanced,unit,maj;
    void add(int y,const map<R,int>& h,long f,R threshold,int tie){
        if(!f)return;long m=0,pos=0;R total=0;for(auto &[s,c]:h){m+=c;total+=s*c;if(s>=threshold)pos+=c;}
        for(auto &[s,c]:h){frame[y][s]+=R(f)*c;balanced[y][s]+=R(f)*c/m;}
        unit[y][total/m]+=f;maj[y][2*pos==m?tie:2*pos>m]+=f;
    }
    Scores result(R threshold){
        Scores o;for(auto [name,h]:vector<pair<string,HH*>>{{"unit",&unit},{"frame",&frame},{"ub_frame",&balanced},{"majority_unit",&maj}}){
            auto a=ba(*h,name=="majority_unit"?R(1):threshold);if(a)o[name+"_ba"]=frac(*a);
            if(name!="majority_unit"){auto r=auc(*h);if(r)o[name+"_auroc"]=frac(*r);}
        }return o;
    }
};
inline string obj(const Scores& s){string r="{";for(auto &[k,v]:s){if(r.size()>1)r+=",";r+=quote(k)+":"+quote(v);}return r+"}";}
inline double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
inline double rss(){ifstream f("/proc/self/statm");long v,r;f>>v>>r;return r*sysconf(_SC_PAGESIZE)/1048576.;}

