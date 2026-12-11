#pragma once
// Component contributions are exact integers after multiplication by the LCM
// of component sizes. Every node returns a lower bound even at the work cap.
using Int64=long long;
constexpr Int64 merge_scale=1LL<<34;
inline Int64 down_div(Wide a,Wide b){return Int64(a/b-(a%b<0));}
struct MergeRatios {
    int n,limit,seen=0,sg;const Int64 *dt,*dd;Int64 best=6*merge_scale;Vec witness;
    using Counts=std::array<Int64,10>;
    Int64 visit(const Counts&T,const Counts&D,const Vec&left,int k,Vec&world){
        ++seen;Int64 at=0,up=0;
        for(int j=0;j<10;j++){Wide a=Wide(2*(j<5?sg:-sg))*T[j]*merge_scale;
            at+=down_div(a,D[j]);up-=down_div(-a,D[j]);}
        if(up<best){best=up;witness=world;}
        if(!k||left.empty())return at;
        Counts dm=D;
        for(int j=0;j<10;j++){Int64 total=0,mx=0;for(int i:left){auto v=dd[10*i+j];total+=v;mx=std::max(mx,v);}dm[j]-=std::min(total,k*mx);}
        std::vector<std::pair<Int64,int>> terms;
        for(int i:left){Int64 c=0;
            for(int j=0;j<10;j++){Wide a=Wide(2*(j<5?sg:-sg))*(Wide(T[j])*dd[10*i+j]-Wide(D[j])*dt[10*i+j]);
                c+=down_div(a*merge_scale,Wide(D[j])*(a<0?dm[j]:D[j]));}
            terms.push_back({c,i});}
        std::sort(terms.begin(),terms.end());Int64 lower=at;
        for(int j=0;j<std::min(k,int(terms.size()));++j)lower+=std::min(0LL,terms[j].first);
        if(seen>=limit||lower>=best)return lower;
        int i=terms.front().second;Vec next;for(int v:left)if(v!=i)next.push_back(v);
        auto t=T,d=D;for(int j=0;j<10;j++){t[j]-=dt[10*i+j];d[j]-=dd[10*i+j];}
        world.push_back(i);auto l=visit(t,d,next,k-1,world);world.pop_back();
        if(seen>=limit)return lower;
        return std::min(l,visit(T,D,next,k,world));
    }
};
extern "C" long long merge_f1_bound(int n,const long long*T,const long long*D,const long long*dt,const long long*dd,int k,int sg,int limit,int*w){
    MergeRatios s{n,limit,0,sg,dt,dd};MergeRatios::Counts t,d;std::copy(T,T+10,t.begin());std::copy(D,D+10,d.begin());
    Vec left(n),world;std::iota(left.begin(),left.end(),0);auto low=s.visit(t,d,left,k,world);
    for(int i:s.witness)w[i]=1;return low;
}
struct MergeQuad {
    int n,limit,seen=0;const Int64*h;Int64 best;Vec witness;
    Int64 visit(Int64 val,const std::vector<Int64>&lin,const Vec&left,int k,Vec&w){
        ++seen;if(val<best){best=val;witness=w;}
        if(!k||left.empty())return val;
        Vec active;
        for(int i:left){Int64 marginal=lin[i];for(int j:left)marginal+=std::min(0LL,h[i*n+j]);if(marginal<0)active.push_back(i);}
        // A nonnegative marginal for every possible completion allows the
        // minimizing world to omit that variable.
        if(active.empty())return val;
        std::vector<std::pair<Int64,int>> order;for(int i:active){
            Int64 c=2*lin[i];for(int j:active)c+=std::min(0LL,h[i*n+j]);order.push_back({c,i});}
        std::sort(order.begin(),order.end());Int64 lower=2*val;
        for(int j=0;j<std::min(k,int(order.size()));++j)lower+=std::min(0LL,order[j].first);
        lower=down_div(lower,2);
        if(seen>=limit||lower>=best)return lower;
        int i=order.front().second;Vec next;for(int v:active)if(v!=i)next.push_back(v);
        auto ll=lin;for(int j:next)ll[j]+=h[i*n+j];w.push_back(i);auto l=visit(val+lin[i],ll,next,k-1,w);w.pop_back();
        if(seen>=limit)return lower;
        return std::min(l,visit(val,lin,next,k,w));
    }
};
extern "C" long long merge_auc_bound(int n,const long long*l,const long long*h,long long c,int k,int limit,int*w){
    MergeQuad q{n,limit,0,h,c};Vec ids(n),world;std::iota(ids.begin(),ids.end(),0);
    auto lower=q.visit(c,std::vector<Int64>(l,l+n),ids,k,world);for(int i:q.witness)w[i]=1;return lower;
}

