#include <cstdint>
#include <limits>
extern "C" void compute_cells(int draws,int clusters,int groups,const int64_t* order,const int64_t* starts,
    const double* score,const int64_t* truth,const int64_t* group,const double* base,const int16_t* counts,double* out) {
    for(int b=0;b<draws;++b) {
        const int16_t* cnt=counts+static_cast<long>(b)*clusters;
        double neg=0,pos=0,rank=0,tp=0,fp=0;
        for(int t=0;t<groups;++t) {
            double a=0,z=0;
            for(auto k=starts[t];k<starts[t+1];++k) {
                auto j=order[k];
                double w=cnt[group[j]]*base[j];
                if(truth[j]) { a+=w; if(score[j]>=.5) tp+=w; }
                else { z+=w; if(score[j]>=.5) fp+=w; }
            }
            rank+=a*(neg+.5*z); pos+=a; neg+=z;
        }
        auto v=out+3*b;
        v[0]=pos*neg?rank/(pos*neg):std::numeric_limits<double>::quiet_NaN();
        v[1]=pos*neg?.5*(tp/pos+1.-fp/neg):std::numeric_limits<double>::quiet_NaN();
        v[2]=pos+tp+fp?2*tp/(pos+tp+fp):0.;
    }
}
