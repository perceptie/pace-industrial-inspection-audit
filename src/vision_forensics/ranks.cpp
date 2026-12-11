#include <cstdint>
#include <cstddef>
extern "C" void ranks(const int draws,const int units,const int len,const std::uint16_t* counts,const std::int32_t* uid,const std::uint8_t* y,const double* mass,const std::uint8_t* last,double* result){
    for(int d=0;d<draws;d++){
        const auto* w=counts+std::size_t(d)*units;
        double P=0,N=0,pp=0,nn=0,loss=0,aps=0;
        for(int i=0;i<len;i++){
            double q=w[uid[i]]*mass[i];
            if(y[i]) pp+=q; else nn+=q;
            if(last[i]){
                loss+=pp*(N+0.5*nn);P+=pp;N+=nn;
                if(pp>0) aps+=pp*P/(P+N);
                pp=0;nn=0;
            }
        }
        result[2*d]=1-loss/(P*N);result[2*d+1]=aps/P;
    }
}
