#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
struct Quad{
    int n,limit,seen=0; const double *h; double best,cut;std::vector<int> winner;
    double visit(double v,const std::vector<double>&lin,const std::vector<int>&idx,int k,std::vector<int>&chosen){
        ++seen;if(v<best){best=v;winner=chosen;}
        if(!k||idx.empty())return v;
        std::vector<int> eligible;
        for(int i:idx){
            double marginal=lin[i];for(int j:idx)marginal+=std::min(0.,h[i*n+j]);
            if(marginal < -1e-14)eligible.push_back(i);
        }
        if(eligible.empty())return v;
        std::vector<double> c(n);
        for(int i:eligible){c[i]=lin[i];for(int j:eligible)c[i]+=.5*std::min(0.,h[i*n+j]);}
        std::sort(eligible.begin(),eligible.end(),[&](int i,int j){return c[i]<c[j];});
        double lower=v;for(int t=0;t<std::min(k,(int)eligible.size());t++)lower+=std::min(0.,c[eligible[t]]);
        if(lower>=best-1e-12 || seen>=limit || (std::isfinite(cut)&&(lower>=cut||best<cut)))return lower;
        int i=eligible.front();eligible.erase(eligible.begin());
        std::vector<double> next=lin;for(int j:eligible)next[j]+=h[i*n+j];
        chosen.push_back(i);double a=visit(v+lin[i],next,eligible,k-1,chosen);chosen.pop_back();
        if(seen>=limit || (std::isfinite(cut)&&best<cut))return std::min(lower,a);
        return std::min(a,visit(v,lin,eligible,k,chosen));
    }
};
extern "C" void qsearch(int n,const double*l,const double*h,double c,int k,int limit,double cut,int*sol,double*out){
    Quad q{n,limit,0,h,c,cut,{}};std::vector<int> idx(n),selected;std::iota(idx.begin(),idx.end(),0);
    double lo=q.visit(c,{l,l+n},idx,k,selected);for(int i:q.winner)sol[i]=1;
    out[0]=std::min(q.best,lo);out[1]=q.best;out[2]=q.seen;
}

