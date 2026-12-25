#include "exact_f1.hpp"
#include <vector>
#include <array>
#include <numeric>
#include <chrono>
using Vec=std::vector<int>;
struct Search{
    int g,limit,seen=0;const int*codes,*types;Vec y,dom; Vec chosen,solution; long long margin=5*scale; Five target{}; long long target_hi=0;bool threshold=false;
    // 1 proves no negative world, -1 finds one, 0 means timeout
    int visit(Vec&counts, const std::array<int,40>& totals,int a,int b){
        if(++seen>limit)return 0;
        std::array<int,40> suspect{};int avail[2]={};Vec active;
        for(int i=0;i<g;i++)if(counts[i]&&(y[i]?a:b)>0){active.push_back(i);avail[y[i]]+=counts[i];
            for(int j=0;j<5;j++)suspect[8*j+codes[5*i+j]]+=counts[i];}
        if(avail[0]<b || avail[1]<a)return 1;
        std::array<Ratio,5> bounds; long long lower=0;
        for(int j=0;j<5;j++){bounds[j]=min_seed(totals.data()+8*j,suspect.data()+8*j,a,b);lower+=floor_scaled(bounds[j]);}
        bool leaf=!a&&!b;
        if ((!leaf && lower>target_hi+5*scale/1000000000) || (threshold?compare_five(bounds,target):sum_sign(bounds))>=0){
            margin=std::min(margin,std::max(0LL,lower));return 1;
        }
        if(leaf){solution=chosen;return -1;}
        // Pick a Pareto-maximal signature. Descendants can only be used when it is exhausted.
        int pos=-1;double best=-1e10;
        for(int i:active){
            bool accessible=true;for(int k:active)if(dom[k*g+i]){accessible=false;break;}if(!accessible)continue;
            int delta=0,desc=0;for(int j=0;j<5;j++){int c=codes[5*i+j]%4;delta+=(c==2)-(c==1);}
            for(int k:active)if(dom[i*g+k])desc++;
            double v=(y[i]?delta:-delta)+.04*desc+.003*std::min(counts[i],100);
            if(v>best){pos=i;best=v;}
        }
        int c=y[pos],k=c?a:b,old=counts[pos],upper=min(k,old),minimum=max(0,k-(avail[c]-old));counts[pos]=0;
        int res=1;std::vector<std::pair<int,int>> hidden;
        for(int q=upper;q>=minimum;q--){
            if(q<old && hidden.empty())for(int j:active)if(dom[pos*g+j]&&counts[j]){hidden.emplace_back(j,counts[j]);counts[j]=0;}
            auto tt=totals;for(int j=0;j<5;j++)tt[8*j+codes[5*pos+j]]-=q;
            chosen[pos]=q; int rr=visit(counts,tt,a-c*q,b-(1-c)*q);if(rr!=1){res=rr;break;}
        }
        chosen[pos]=0;counts[pos]=old;for(auto entry:hidden)counts[entry.first]=entry.second;return res;
    }
};
static int evaluate_cell(int g,const int*codes,const int*counts,const int*totals,int a,int b,int lim,int*nodes,int*witness,long long*margin,const int*ref){
    auto size=std::accumulate(totals,totals+8,0LL);if(size>100000000 || size<=0)return -2;
    Search x{g,lim,0,codes,nullptr,Vec(g),Vec(g*g),Vec(g),Vec(g)};
    if(ref){
        x.threshold=true;int zero[8]={};
        for(int j=0;j<5;j++){auto q=x.target[j]=min_seed(ref+8*j,zero,0,0);x.target_hi-=floor_scaled({-q.n,q.d});}
    }
    for(int i=0;i<g;i++)x.y[i]=codes[i*5]/4;
    for(int i=0;i<g;i++)for(int j=0;j<g;j++)if(i!=j&&x.y[i]==x.y[j]){
        bool ok=true,strict=false;for(int k=0;k<5;k++){
            int ci=codes[5*i+k]%4,cj=codes[5*j+k]%4;
            int aa=(ci/2-cj/2)*(x.y[i]?1:-1),bb=(cj%2-ci%2)*(x.y[i]?1:-1);
            if(aa<0||bb<0){ok=false;break;}if(aa||bb)strict=true;
        }
        x.dom[i*g+j]=ok&&strict;
    }
    std::array<int,40> tot;std::copy(totals,totals+40,tot.begin());Vec n(counts,counts+g);
    int v=x.visit(n,tot,a,b);*nodes=x.seen;*margin=x.margin;if(v<0)std::copy(x.solution.begin(),x.solution.end(),witness);return v==1?1:(v<0?0:-1);
}


extern "C" int proofcell(int g,const int*codes,const int*counts,const int*totals,int a,int b,int lim,int*nodes,int*witness,long long*margin){
    return evaluate_cell(g,codes,counts,totals,a,b,lim,nodes,witness,margin,nullptr);
}
extern "C" int thresholdcell(int g,const int*codes,const int*counts,const int*totals,int a,int b,int lim,int*nodes,int*witness,long long*margin,const int*ref){
    return evaluate_cell(g,codes,counts,totals,a,b,lim,nodes,witness,margin,ref);
}
extern "C" int signcell(int g,const int*codes,const int*counts,const int*totals,int a,int b,int lim,int*nodes){
    Vec witness(g);long long margin;return proofcell(g,codes,counts,totals,a,b,lim,nodes,witness.data(),&margin);
}
// Directed fixed-point per-allocation grid. Each entry bounds a complete
// one-seed relaxation; Python can combine any bijection of the two seed lists.
extern "C" void exact_grid(const int*t,const int*s,int maxp,int maxn,int budget,long long*out){
    for(int i=0;i<=maxp;++i)for(int j=0;j<=std::min(maxn,budget-i);++j)
        out[i*(maxn+1)+j]=floor_scaled(min_seed(t,s,i,j));
}

extern "C" void single_curve(const int*t,const int*s,int cap,int*out,long long*val){
    const int pp=std::min(t[4]+t[5]+t[6]+t[7]-1,s[4]+s[5]+s[6]+s[7]);
    const int nn=std::min(t[0]+t[1]+t[2]+t[3]-1,s[0]+s[1]+s[2]+s[3]);
    std::vector<Ratio> best(cap+1,Ratio{2,1});
    for(int a=0;a<=std::min(cap,pp);++a)for(int b=0;b<=std::min(cap-a,nn);++b){
        int loc[2];auto v=min_seed(t,s,a,b,loc);int k=a+b;
        if(less_ratio(v,best[k])){best[k]=v;int data[]={a,b,loc[0],loc[1]};std::copy(data,data+4,out+4*k);}
    }
    for(int k=0;k<=cap;++k){
        if(k && !less_ratio(best[k],best[k-1])){best[k]=best[k-1];std::copy(out+4*k-4,out+4*k,out+4*k);}
        val[2*k]=best[k].n;val[2*k+1]=best[k].d;
    }
}

#include "optional_f1.hpp"

#include "merge_enclosures.hpp"
