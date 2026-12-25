#pragma once
#include "f1.cpp"
#include <array>
#include <cstdint>
#include <cassert>
// For the released data, ten original F1 denominators fit in a signed
// 128-bit product. Larger supported inputs use a six-limb sign accumulator.
using Wide = __int128;
struct Ratio { long long n,d; };
inline bool less_ratio(Ratio a, Ratio b){return Wide(a.n)*b.d < Wide(b.n)*a.d;}
constexpr long long scale = 1LL<<45;
inline long long floor_scaled(Ratio q){
    auto x=Wide(q.n)*scale;return static_cast<long long>(x/q.d-(x%q.d<0));
}
template<size_t K> inline int sum_sign(const std::array<Ratio,K>& v){
    // Each gap has a product of two original denominators. Numerators of
    // partial sums have absolute value <=5 times the denominator product.
    bool small=K<=5;for (auto q:v)small &= q.d<=16000000;
    if(!small){
        using Nat=std::array<uint64_t,K+1>;Nat pos{},neg{};
        for(size_t i=0;i<v.size();++i){
            Nat term{};term[0]=uint64_t(v[i].n<0?-v[i].n:v[i].n);
            for(size_t j=0;j<v.size();++j)if(i!=j){
                unsigned __int128 carry=0;
                for(auto& limb:term){auto x=(unsigned __int128)limb*v[j].d+carry;limb=uint64_t(x);carry=x>>64;}
                assert(carry==0);
            }
            auto& sum=v[i].n<0?neg:pos;unsigned __int128 carry=0;
            for(size_t j=0;j<sum.size();++j){auto x=(unsigned __int128)sum[j]+term[j]+carry;sum[j]=uint64_t(x);carry=x>>64;}
            assert(carry==0);
        }
        for(int i=int(pos.size())-1;i>=0;--i)if(pos[i]!=neg[i])return pos[i]>neg[i]?1:-1;
        return 0;
    }
    Wide n=0,d=1;
    for(auto q:v){n=n*q.d+d*q.n;d*=q.d;}
    return (n>0)-(n<0);
}
inline Ratio min_seed(const int*t,const int*s,int pdel,int ndel,int*where=nullptr){
    const int p=t[4]+t[5]+t[6]+t[7]-pdel;
    auto x=remaining(s+4,pdel,2,t[6]+t[7],t[5]+t[7]);
    auto z=remaining(s,ndel,1,t[2]+t[3],t[1]+t[3]);
    auto gap=[&](int i,int j){
        long long a=x.a-i,b=x.b-i,da=p+a+z.a-j,db=p+b+z.b-j;
        return Ratio{2*(a*db-b*da),da*db};
    };
    Ratio best=gap(x.lo,z.lo); if(where){where[0]=x.lo;where[1]=z.lo;}
    auto edge=[&](bool vertical,int fixed,int l,int h){
        auto f=[&](int k){return vertical?gap(k,fixed):gap(fixed,k);};
        auto take=[&](int k){auto v=f(k);if(less_ratio(v,best)){best=v;if(where){where[0]=vertical?k:fixed;where[1]=vertical?fixed:k;}}};
        take(l);if(l==h)return;take(h);
        // The first difference along an edge compares two nonnegative
        // constants divided by D(D-1). The ratio of those two denominator
        // products is monotone in k. There is at most one turning point.
        if(h-l>1 && less_ratio(f(l+1),f(l)) && less_ratio(f(h-1),f(h))){
            while(h-l>1){int m=(l+h)/2;if(less_ratio(f(m+1),f(m)))l=m;else h=m;}
            take(h);
        }
    };
    edge(true,z.lo,x.lo,x.hi);if(z.hi!=z.lo)edge(true,z.hi,x.lo,x.hi);
    edge(false,x.lo,z.lo,z.hi);if(x.hi!=x.lo)edge(false,x.hi,z.lo,z.hi);
    return best;
}


using Five=std::array<Ratio,5>;
inline int compare_five(Five a,Five b){
    std::array<Ratio,10> diff;long long floor=0;
    for(int j=0;j<5;j++){diff[j]=a[j];diff[j+5]={-b[j].n,b[j].d};floor+=floor_scaled(diff[j])+floor_scaled(diff[j+5]);}
    if(floor>0)return 1;if(floor+10<=0)return -1;
    return sum_sign(diff);
}
