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
    double best=1e9;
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
            double gl[2][10],gu[2][10],floor=0;
            for(int j=0;j<10;j++){
                int sg=(j<5?1:-1)*direction;
                double dl=2*tl[j]+el[j],du=2*tu[j]+eu[j];
                double denlo=dl*dl,denhi=du*du;
                gl[0][j]=-2.*tu[j]/denlo;gu[0][j]=-2.*tl[j]/denhi;
                gl[1][j]=2.*el[j]/denhi;gu[1][j]=2.*eu[j]/denlo;
                if(sg<0) for(int k=0;k<2;k++){
                    double v=gl[k][j];gl[k][j]=-gu[k][j];gu[k][j]=-v;
                }
                floor+=sg>0?2.*tl[j]/(2*tl[j]+eu[j]):-2.*tu[j]/(2*tu[j]+el[j]);
            }
            if(floor>best+2e-13)return;
            bool change=false;
            int split=-1;double impact=-1;
            for(int i=0;i<(int)g.size();i++) if(l[i]<u[i]){
                double lo=0,hi=0;
                for(int j=0;j<10;j++) if(g[i].y||g[i].h[j]){
                    int k=g[i].y*g[i].h[j];lo+=gl[k][j];hi+=gu[k][j];
                }
                if(lo>1e-15){add(i,l[i]-u[i],tu,eu);u[i]=l[i];change=true;}
                else if(hi < -1e-15){add(i,u[i]-l[i],tl,el);l[i]=u[i];change=true;}
                else if(double score=(u[i]-l[i])*(hi-lo+1e-16);score>impact){impact=score;split=i;}
            }
            if(change)continue;
            if(split<0){
                double v=0;for(int j=0;j<10;j++)v+=(j<5?1:-1)*direction*2.*tl[j]/(2*tl[j]+el[j]);
                if(v<best){best=v;answer=l;}return;
            }
            auto mid=(l[split]+u[split])/2;auto a=u;a[split]=mid;
            visit(l,a);l[split]=mid+1;visit(l,u);return;
        }
    }
};
// state -1 excludes, 0 is unresolved, 1 is locked clean. out contains
// base, forced-clean and forced-duplicate endpoints; witness marks deletions.
extern "C" long long fsolve(int n,const int* codes,const int* state,int children,double* out,int* witness){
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
        double val=sg*s.best/5.;out[k]=val;vector<int> left=s.answer;
        for(size_t j=0;j<left.size();j++)left[j]-=l[j];
        for(int i=0;i<n;i++)if(state[i]==0 && codes[i]){int j=ids[i];witness[k*n+i]=left[j]<=0;left[j]--;}
        if(!children)continue;
        vector<double> c(groups.size(),val),d=c;
        for(int j=0;j<(int)groups.size();j++)if(u[j]>l[j]){
            if(s.answer[j]==l[j]){
                auto x=l;x[j]++; FSearch t{groups,sg};t.visit(x,u);c[j]=sg*t.best/5;nodes+=t.nodes;
            }
            if(s.answer[j]==u[j]){
                auto x=u;x[j]--;FSearch t{groups,sg};t.visit(l,x);d[j]=sg*t.best/5;nodes+=t.nodes;
            }
        }
        for(int i=0;i<n;i++){out[2+k*n+i]=c[ids[i]];out[2+(2+k)*n+i]=d[ids[i]];}
    }
    return nodes;
}
struct Mean{
    vector<double> v,prefix;double locked=0;int count=0;
    double solve(double value,int force)const{
        // For a hypothesized mean r, retain all optional observations < r.
        // Binary search the optimum prefix, with at most one observation forced.
        int l=0,h=v.size();
        auto calc=[&](int k){
            bool included=k&&value<=v[k-1];
            // At tied prefix values, treating this unit as the first copy is
            // valid because every copy has the same contribution.
            int delta=force==0?0:(force==1?!included:-included);
            return (locked+prefix[k]+delta*value)/(count+k+delta);
        };
        while(l<h){int m=(l+h)/2;if(v[m]<calc(m))l=m+1;else h=m;}
        return calc(l);
    }
};
extern "C" void msolve(int n,const int* cls,const double* d,const int* st,int ba,int children,double* out,int*w){
    int nc=ba?2:1;
    for(int k=0;k<2;k++){
        double sg=k?-1:1;Mean a[2];double base[2]={};
        for(int i=0;i<n;i++){
            auto& z=a[ba?cls[i]:0];if(st[i]>0){z.locked+=sg*d[i];z.count++;}
            if(!st[i])z.v.push_back(sg*d[i]);
        }
        out[k]=0;
        for(int j=0;j<nc;j++){auto&z=a[j];std::sort(z.v.begin(),z.v.end());z.prefix.push_back(0);
            for(double x:z.v)z.prefix.push_back(z.prefix.back()+x);
            base[j]=z.solve(0,0);out[k]+=sg*base[j]/nc;}
        for(int i=0;i<n;i++)if(!st[i]){
            int j=ba?cls[i]:0;double value=sg*d[i];w[k*n+i]=value>base[j];
            if(children){for(int c=0;c<2;c++)out[2+(c*2+k)*n+i]=out[k]+sg*(a[j].solve(value,c?-1:1)-base[j])/nc;}
        }
    }
}

