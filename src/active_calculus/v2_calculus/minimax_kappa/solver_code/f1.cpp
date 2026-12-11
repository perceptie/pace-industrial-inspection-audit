#include <algorithm>
#include <cmath>
#include <limits>
using std::min; using std::max;
struct Shared {
    int a,b,lo,hi;
};
Shared remaining(const int* counts,int k,int prefer,int ta,int tb){
    int i=min(k,counts[prefer]); k-=i;
    int both_classes=min(k,counts[0]+counts[3]); k-=both_classes;
    return {ta-i*(prefer>>1)-k*((3-prefer)>>1),
            tb-i*(prefer&1)-k*((3-prefer)&1),
            max(0,both_classes-counts[0]),min(both_classes,counts[3])};
}
// Minimum A-B. Swap model columns outside the kernel for maximum.
static void solve(const int* totals,const int* suspects,int budget,double* ans,int stride){
    int P=0,N=0,ps=0,ns=0;
    for(int j=0;j<4;j++){P+=totals[4+j];N+=totals[j];ps+=suspects[4+j];ns+=suspects[j];}
    std::fill(ans,ans+(stride ? (min(P-1,ps)+1)*stride : budget+1),std::numeric_limits<double>::infinity());
    for(int i=0;i<=min(min(ps,P-1),budget);++i){
        Shared t=remaining(suspects+4,i,2,totals[6]+totals[7],totals[5]+totals[7]);
        int p=P-i;
        for(int j=0;j<=min(min(ns,N-1),budget-i);++j){
            Shared f=remaining(suspects,j,1,totals[2]+totals[3],totals[1]+totals[3]);
            double best=2;
            auto check=[&](int x,int z){
                double a=t.a-x,b=t.b-x;
                best=min(best,2*(a*(p+f.b-z)-b*(p+f.a-z))/((p+a+f.a-z)*(p+b+f.b-z)));
            };
            // Given x+z, the numerator of the gap of ratios with fixed denominators
            // is affine in x. Each endpoint lies on one of the four rectangle edges.
            auto edge=[&](int fixed,bool vx){
                int l=vx?t.lo:f.lo,h=vx?t.hi:f.hi;
                auto test=[&](int v){if(vx)check(v,fixed);else check(fixed,v);};
                test(l);if(h==l)return;test(h);
                double a=vx?p+f.a-fixed:t.a-fixed,b=vx?p+f.b-fixed:t.b-fixed;
                double da=p+t.a+f.a-fixed,db=p+t.b+f.b-fixed;
                double ra=std::sqrt(a),rb=std::sqrt(b);
                if(ra!=rb){
                    double v=(ra*db-rb*da)/(ra-rb);
                    if(v>l && v<h){int w=static_cast<int>(std::floor(v));test(w);test(w+1);}
                }
            };
            edge(f.lo,true);if(f.hi!=f.lo)edge(f.hi,true);
            edge(t.lo,false);if(t.hi!=t.lo)edge(t.hi,false);
            if(stride)ans[i*stride+j]=best;else ans[i+j]=min(ans[i+j],best);
        }
    }
    if(!stride)for(int k=1;k<=budget;k++)ans[k]=min(ans[k],ans[k-1]);
}


extern "C" void f1min(const int*t,const int*s,int b,double*a){solve(t,s,b,a,0);}
extern "C" void f1grid(const int*t,const int*s,int b,double*a,int stride){solve(t,s,b,a,stride);}
