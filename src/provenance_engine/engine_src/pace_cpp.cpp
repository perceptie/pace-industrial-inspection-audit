#include "native.hpp"
#include "audit.hpp"
#include "native_delta.hpp"
#pragma pack(push,1)
struct Unit{int32_t m,g;uint8_t y,sp;};
#pragma pack(pop)
struct Work{vector<Unit> units;vector<uint8_t>s;};
Work load(string path){
    ifstream f(path,ios::binary);uint64_t n,v;f.read((char*)&n,8);f.read((char*)&v,8);
    Work w;w.units.resize(n);w.s.resize(v);f.read((char*)w.units.data(),n*sizeof(Unit));f.read((char*)w.s.data(),v);if(!f)throw runtime_error("truncated input");return w;
}
struct StateIndex{
    vector<array<int,2>> refs;array<long,128> bins{};int missing=0,conflict=0;
    explicit StateIndex(size_t n):refs(n){}
    void change(const Unit&u,int p,int q,int sign,bool groupOnly=false){
        if(u.g<0)missing+=sign;else{auto &r=refs[u.g];conflict-=r[0]>0&&r[1]>0;r[u.sp]+=sign;conflict+=r[0]>0&&r[1]>0;}
        if(!groupOnly)bins[u.y*64+p*8+q]+=sign;
    }
    string report(){
        Metrics m;for(int i=0;i<128;i++)if(bins[i]){map<R,int>h;h[(i/8)%8]++;h[i%8]++;m.add(i/64,h,bins[i],4,0);}
        return "{\"scores\":"+obj(m.result(4))+",\"split\":"+quote(label(conflict?X:missing?U:P))+",\"unmapped\":"+to_string(missing)+",\"conflicts\":"+to_string(conflict)+"}";
    }
};
void mutate(Work&w,const vector<uint32_t>& ids,string kind,int t,StateIndex*idx){
    auto n=w.units.size();
    for(auto i:ids){
        if(kind=="arrivals"){
            Unit u=w.units[i];u.g=w.units.size();auto a=w.s[2*i],b=w.s[2*i+1];w.units.push_back(u);w.s.push_back(a);w.s.push_back(b);
            if(idx)idx->change(u,a,b,1);
        }else{
            auto &u=w.units[i];auto &a=w.s[2*i];auto b=w.s[2*i+1];bool cross=kind=="crosswalk";
            if(idx)idx->change(u,a,b,-1,cross);
            if(cross)u.g=(i+1)%n;else a=(a+1+t)%8;
            if(idx)idx->change(u,a,b,1,cross);
        }
    }
}
StateIndex rebuild(const Work&w,size_t reserve){
    StateIndex st(reserve);for(size_t i=0;i<w.units.size();++i)st.change(w.units[i],w.s[2*i],w.s[2*i+1],1);return st;
}
void stream(string p,string patch,string kind,int t){
    auto w=load(p);auto raw=w;ifstream f(patch,ios::binary|ios::ate);size_t k=f.tellg()/4;f.seekg(0);vector<uint32_t> ids(k);f.read((char*)ids.data(),k*4);
    w.units.reserve(w.units.size()+k);w.s.reserve(w.s.size()+2*k);
    auto base=rss();auto st=rebuild(w,w.units.size()+k);auto overhead=rss()-base;auto ti=now();mutate(w,ids,kind,t,&st);auto inc=st.report();ti=now()-ti;
    mutate(raw,ids,kind,t,nullptr);auto tf=now();auto full=rebuild(raw,raw.units.size()).report();tf=now()-tf;
    rusage ru{};getrusage(RUSAGE_SELF,&ru);
    cout<<setprecision(12)<<"{\"incremental\":"<<inc<<",\"full\":"<<full<<",\"inc_s\":"<<ti<<",\"full_s\":"<<tf<<",\"index_rss_delta_MiB\":"<<overhead<<",\"peak_MiB\":"<<ru.ru_maxrss/1024.<<"}\n";
}
void scale(string p,int d,int k){
    auto w=load(p);map<tuple<int,int,int>,long> terms;size_t v=0;vector<array<int,2>>refs(w.units.size());long missing=0,conf=0;
    for(auto u:w.units){int s=w.s.at(v);for(int j=0;j<u.m;++j)if(w.s.at(v++)!=s)throw runtime_error("scale constant score policy");
        terms[{u.y,s,u.m}]++;if(u.g<0)missing++;else refs.at(u.g)[u.sp]++;}
    for(auto r:refs)conf+=r[0]&&r[1];
    Metrics m;for(auto &[key,f]:terms){auto [y,s,n]=key;m.add(y,{{s,n}},f,4,0);}
    map<string,string> parents;for(int i=0;i<d;i++)parents["f"+to_string(i)]=i?"f"+to_string(i-1):"rgb";
    int valid=0;for(int i=0;i<k;i++){string f="f"+to_string(d-1);set<string> seen;while(parents.contains(f)&&seen.insert(f).second)f=parents.at(f);valid+=f=="rgb";}
    auto scores=m.result(4);string batch="[";
    for(int i=0;i<k;i++){
        int plan=i%8,st=U;
        if(plan==0)st=(i/8)%2?P:conf?X:missing?U:P;
        if(plan==2)st=valid==k?P:X;
        if(plan==6||plan==7)st=scores.contains("unit_ba")?P:U;
        if(i)batch+=",";batch+=quote(label(st));
    }
    cout<<"{\"scores\":"<<obj(scores)<<",\"lineage\":"<<valid<<",\"conflicts\":"<<conf<<",\"unmapped\":"<<missing<<",\"claim_verdicts\":"<<batch<<"]}\n";
}
int main(int argc,char**argv){try{
    string cmd=argv[1];if(cmd=="scale")scale(argv[2],stoi(argv[3]),stoi(argv[4]));
    else if(cmd=="stream")stream(argv[2],argv[3],argv[4],stoi(argv[5]));
    else if(cmd=="audit"||cmd=="delta"){string line;while(getline(cin,line)){J b=json_tokener_parse(line.c_str());if(!b)throw runtime_error("JSON parse");cout<<(cmd=="delta"?native_delta(b):audit(b))<<"\n"<<flush;json_object_put(b);}}
    else return 2;return 0;
}catch(exception&e){cerr<<e.what()<<"\n";return 1;}}

