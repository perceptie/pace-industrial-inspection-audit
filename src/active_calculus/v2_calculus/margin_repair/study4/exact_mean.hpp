#pragma once
// Values are signed multiples of 2^-192, before the common five-seed divisor.
// Eight base-2^28 digits cover raw squared binary64 losses on the frozen panel.
// Sums and products by sample counts are accumulated exactly in signed int64 digits.
struct Dyadic {
    static constexpr int digits=8;
    static constexpr long long radix=1LL<<28;
    std::array<long long,digits> a{};
    Dyadic plus(const Dyadic& v,int factor=1) const {
        Dyadic z=*this;
        for(int k=0;k<digits;k++)z.a[k]+=factor*v.a[k];
        return z;
    }
    Dyadic canonical() const {
        Dyadic z=*this;
        for(int k=0;k<digits-1;k++){
            auto x=z.a[k];auto carry=x/radix-(x%radix<0);
            z.a[k]-=carry*radix;z.a[k+1]+=carry;
        }
        return z;
    }
    bool operator<(const Dyadic& b) const {
        for(int k=digits-1;k>=0;k--)if(a[k]!=b.a[k])return a[k]<b.a[k];
        return false;
    }
    double endpoint(int den,int side) const {
        auto z=canonical();
        if(z.a.back()<0)return -Dyadic{}.plus(z,-1).endpoint(den,1-side);
        const double toward=side?INFINITY:-INFINITY;
        double x=0.;
        for(int k=digits-1;k>=0;k--)if(x||z.a[k])
            x=std::nextafter(std::ldexp(x,28)+z.a[k],toward);
        return std::nextafter(std::ldexp(x,-192)/den,toward);
    }
};
struct ExactMean {
    vector<Dyadic> v,prefix;
    Dyadic locked;
    int count=0;
    struct Ratio {
        Dyadic num;int den;
        bool exceeds(const Dyadic& item) const {
            auto diff=num.plus(item,-den).canonical();
            return Dyadic{}<diff;
        }
    };
    Ratio solve(const Dyadic& item,int force)const{
        int lo=0,hi=v.size();
        auto at=[&](int k){
            bool included=k&&!(v[k-1]<item);
            int delta=force==0?0:(force==1?!included:-included);
            return Ratio{locked.plus(prefix[k]).plus(item,delta),count+k+delta};
        };
        while(lo<hi){int m=(lo+hi)/2;if(at(m).exceeds(v[m]))lo=m+1;else hi=m;}
        return at(lo);
    }
};
extern "C" void exact_means(int n,const int* cls,const int* digits,const int* st,int ba,int children,double* out,int*w){
    int nc=ba?2:1;
    for(int side=0;side<2;side++){
        int sg=side?-1:1;ExactMean groups[2];vector<Dyadic> vals(n);
        for(int i=0;i<n;i++){
            auto& value=vals[i];
            for(int k=0;k<Dyadic::digits;k++)value.a[k]=sg*digits[Dyadic::digits*i+k];
            value=value.canonical();
            auto& g=groups[ba?cls[i]:0];
            if(st[i]>0){g.locked=g.locked.plus(value);g.count++;}
            if(st[i]==0)g.v.push_back(value);
        }
        double base[2]={};ExactMean::Ratio ratio[2];
        auto endpoint=[&](ExactMean::Ratio r){return sg*r.num.endpoint(5*r.den,0);};
        auto joint=[&](double a,double b){return std::nextafter((a+b)/2,side?INFINITY:-INFINITY);};
        for(int c=0;c<nc;c++){
            auto& g=groups[c];assert(g.count>0);std::sort(g.v.begin(),g.v.end());
            g.prefix.emplace_back();
            for(auto& x:g.v)g.prefix.push_back(g.prefix.back().plus(x));
            ratio[c]=g.solve({},0);base[c]=endpoint(ratio[c]);
        }
        out[side]=ba?joint(base[0],base[1]):base[0];
        for(int i=0;i<n;i++)if(!st[i]){
            int c=ba?cls[i]:0;auto r=ratio[c];
            w[side*n+i]=r.num.plus(vals[i],-r.den).canonical().a.back()<0;
            if(children)for(int action=0;action<2;action++){
                double v=endpoint(groups[c].solve(vals[i],action?-1:1));
                out[2+(2*action+side)*n+i]=ba?joint(v,base[1-c]):v;
            }
        }
    }
}
