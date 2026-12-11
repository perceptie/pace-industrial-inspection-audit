#include "../../minimax_kappa/solver_code/exact_f1.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
using std::vector;
using A=std::array<int,10>;
struct Group {int y; A h; int fixed,free;};
// Frequencies count retained units. The box is integral. Derivative sign
// enclosures remove monotone coordinates; the remaining boxes are bisected.
struct FSearch {
    const vector<Group>& g;
    int direction;
    Five best{};
    // Cross-products of the ten individual denominators are at most
    // (2*810)^10 here. Include the factor five before conversion.
    double endpoint(int side) const {
        Wide n=0,d=1;
        for(auto q:best){n=n*q.d+d*q.n; d*=q.d;}
        n*=direction; d*=5;
        const double infinity=std::numeric_limits<double>::infinity();
        double num=std::nextafter(double(n),side?infinity:-infinity);
        double den=std::nextafter(double(d),(num>=0)==bool(side)?-infinity:infinity);
        return std::nextafter(num/den,side?infinity:-infinity);
    }
    vector<int> answer;
    long long nodes=0;
    void visit(vector<int> l,vector<int> u) {
        nodes++;
        A tl{},el{},tu{},eu{};
        for (size_t i=0;i<g.size();i++) for(int j=0;j<10;j++){
            int tp=g[i].y*g[i].h[j],err=g[i].y!=g[i].h[j];
            tl[j]+=tp*l[i];tu[j]+=tp*u[i];el[j]+=err*l[i];eu[j]+=err*u[i];
        }
        auto add=[&](int i,int k,A& t,A& e){
            for(int j=0;j<10;j++){t[j]+=k*g[i].y*g[i].h[j];e[j]+=k*(g[i].y!=g[i].h[j]);}
        };
        while(true){
            long long gl[2][10],gu[2][10];
            Five lower{},value{};
            for(int j=0;j<10;j++){
                int sg=(j<5?1:-1)*direction;
                long long dl=2*tl[j]+el[j],du=2*tu[j]+eu[j];
                assert(dl>0);
                // Finite increments for adding one error or one TP, scaled by
                // 2^45. Each lower/upper division rounds toward -/+ infinity.
                gl[0][j]=floor_scaled({-2LL*tu[j],dl*(dl+1)});
                gu[0][j]=-floor_scaled({2LL*tl[j],du*(du+1)});
                gl[1][j]=floor_scaled({2LL*el[j],du*(du+2)});
                gu[1][j]=-floor_scaled({-2LL*eu[j],dl*(dl+2)});
                if(sg<0) for(int k=0;k<2;k++){
                    auto v=gl[k][j];gl[k][j]=-gu[k][j];gu[k][j]=-v;
                }
            }
            for(int j=0;j<5;j++){
                int a=direction>0?j:j+5,b=direction>0?j+5:j;
                long long da=2*tl[a]+eu[a],db=2*tu[b]+el[b];
                lower[j]={2*(tl[a]*db-tu[b]*da),da*db};
                da=2*tl[a]+el[a];db=2*tl[b]+el[b];
                value[j]={2*(tl[a]*db-tl[b]*da),da*db};
            }
            if(answer.empty()||compare_five(value,best)<0){best=value;answer=l;}
            if(compare_five(lower,best)>=0)return;
            bool change=false;
            int split=-1;double impact=-1;
            for(int i=0;i<(int)g.size();i++) if(l[i]<u[i]){
                long long lo=0,hi=0;
                for(int j=0;j<10;j++) if(g[i].y||g[i].h[j]){
                    int k=g[i].y*g[i].h[j];lo+=gl[k][j];hi+=gu[k][j];
                }
                if(lo>=0){add(i,l[i]-u[i],tu,eu);u[i]=l[i];change=true;}
                else if(hi<=0){add(i,u[i]-l[i],tl,el);l[i]=u[i];change=true;}
                else if(double score=(u[i]-l[i])*(hi-lo+1e-16);score>impact){impact=score;split=i;}
            }
            if(change)continue;
            if(split<0)return;
            auto mid=(l[split]+u[split])/2;auto a=u;a[split]=mid;
            visit(l,a);l[split]=mid+1;visit(l,u);return;
        }
    }
};
// state -1 excludes, 0 is unresolved, 1 is locked clean. out contains
// base, forced-clean and forced-duplicate endpoints; witness marks deletions.
extern "C" long long fsolve(int n,const int* codes,const int* state,int children,double* out,int* witness){
    assert(n<=810); // released active panel and its conditional subproblems
    vector<Group> groups;vector<int> map(2048,-1),ids(n);
    for(int i=0;i<n;i++){
        int k=codes[i]; if(map[k]<0){Group g{};g.y=k>>10; for(int j=0;j<10;j++)g.h[j]=(k>>j)&1;
            map[k]=groups.size();groups.push_back(g);}
        int a=ids[i]=map[k];groups[a].fixed+=state[i]>0;groups[a].free+=state[i]==0 && k!=0;
    }
    vector<int> l,u;
    for(auto&g:groups){l.push_back(g.fixed);u.push_back(g.fixed+g.free);}
    long long nodes=0;
    for(int k=0;k<2;k++){
        int sg=k?-1:1;FSearch s{groups,sg};s.visit(l,u); nodes+=s.nodes;
        double val=s.endpoint(k);out[k]=val;vector<int> left=s.answer;
        for(size_t j=0;j<left.size();j++)left[j]-=l[j];
        for(int i=0;i<n;i++){
            witness[k*n+i]=0;
            if(state[i]!=0)continue;
            // Zero signatures make no score contribution. Match the rational
            // reference convention: delete unused optional copies in index order.
            int j=ids[i];witness[k*n+i]=left[j]<=0;
            if(codes[i])left[j]--;
        }
        if(!children)continue;
        vector<double> c(groups.size(),val),d=c;
        for(int j=0;j<(int)groups.size();j++)if(u[j]>l[j]){
            if(s.answer[j]==l[j]){
                auto x=l;x[j]++; FSearch t{groups,sg};t.visit(x,u);c[j]=t.endpoint(k);nodes+=t.nodes;
            }
            if(s.answer[j]==u[j]){
                auto x=u;x[j]--;FSearch t{groups,sg};t.visit(l,x);d[j]=t.endpoint(k);nodes+=t.nodes;
            }
        }
        for(int i=0;i<n;i++){out[2+k*n+i]=c[ids[i]];out[2+(2+k)*n+i]=d[ids[i]];}
    }
    return nodes;
}

#include "exact_mean.hpp"

// Binary64 ABI retained for callers that supply already averaged per-unit
// contributions. The active experiment uses exact_means with raw loss digits.
extern "C" void msolve(int n,const int* cls,const double* values,const int* state,
                       int ba,int children,double* out,int* witness){
    vector<int> scaled(n*Dyadic::digits);
    for(int i=0;i<n;i++){
        assert(std::isfinite(values[i]) && std::abs(values[i])<=1.);
        double rest=std::ldexp(std::abs(values[i]),192-28*Dyadic::digits);
        for(int j=Dyadic::digits-1;j>=0;j--){
            rest=std::ldexp(rest,28);
            int digit=int(rest);
            scaled[i*Dyadic::digits+j]=(values[i]<0?-5:5)*digit;
            rest-=digit;
        }
    }
    exact_means(n,cls,scaled.data(),state,ba,children,out,witness);
    // On [0,1], the two legacy five-seed squared-loss averages and their
    // difference have absolute forward error below 16 eps, uniformly per
    // unit. Every conditional average (and hence its extrema) inherits it.
    auto pad=[](double x,int side){
        double g=16*std::numeric_limits<double>::epsilon();
        return std::nextafter(x+(side?g:-g),side?INFINITY:-INFINITY);
    };
    for(int side=0;side<2;side++){
        out[side]=pad(out[side],side);
        if(children)for(int i=0;i<n;i++)if(!state[i])for(int action=0;action<2;action++){
            int j=2+(2*action+side)*n+i;out[j]=pad(out[j],side);
        }
    }
}
