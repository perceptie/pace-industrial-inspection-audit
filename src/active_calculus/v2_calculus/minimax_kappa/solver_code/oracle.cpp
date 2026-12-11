#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
extern "C" void oracle(int rows,int g,int bins,int cap,const int* n,const int* group,const int* lo,const int* hi,const double* costs,int* choice,double* values){
    std::vector<int> ix(g),selected(bins),rem(bins);
    for(int r=0;r<rows;r++){
        const double*c=costs+r*g;int*x=choice+r*g;std::fill(x,x+g,0);std::iota(ix.begin(),ix.end(),0);
        std::sort(ix.begin(),ix.end(),[&](int i,int j){return c[i]<c[j];});
        std::fill(selected.begin(),selected.end(),0);int used=0;
        for(int i:ix){int b=group[i],k=std::min(n[i],lo[b]-selected[b]);selected[b]+=k;x[i]=k;used+=k;}
        double val=0;
        for(int i:ix){int b=group[i];int k=c[i]<0?std::min({n[i]-x[i],cap-used,hi[b]-selected[b]}):0;selected[b]+=k;used+=k;x[i]+=k;val+=c[i]*x[i];}values[r]=val;
    }
}

