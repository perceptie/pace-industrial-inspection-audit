#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
struct FractionSearch {
    int m,g,limit,seen=0; double best,stop;const double *t,*d,*w;const int *label; const unsigned char *dominates;
    double visit(const std::vector<double>& T,const std::vector<double>& D,std::vector<int>& n,int B,int P,int N){
        ++seen; double cur=0;std::vector<double> f(m),minD(m);
        for(int j=0;j<m;j++){f[j]=2*T[j]/D[j];cur+=w[j]*f[j];}best=std::min(best,cur);
        if(B==0)return cur;
        std::vector<int> ix;ix.reserve(g);
        for(int i=0;i<g;i++)if(n[i] && (label[i]? P : N)>0)ix.push_back(i);
        if(ix.empty())return cur;
        for(int j=0;j<m;j++){
            double sum=0,maxv=0;
            for(int i:ix){double val=d[j*g+i];sum+=val*n[i];maxv=std::max(maxv,val);}
            minD[j]=std::max(1.,D[j]-std::min(sum,B*maxv));
        }
        std::vector<double> cost(g,0.);
        for(int j=0;j<m;j++)for(int i:ix){
            double c=w[j]*(f[j]*d[j*g+i]-2*t[j*g+i]);
            cost[i]+=c/(c<0? minD[j]:D[j]);
        }
        std::sort(ix.begin(),ix.end(),[&](int i,int j){return cost[i]<cost[j];});
        int left=B,pc=P,nc=N;double bound=cur;
        for(int i:ix){if(!left||cost[i]>=0)break;int& cc=label[i]?pc:nc;int k=std::min({left,cc,n[i]});bound+=k*cost[i];left-=k;cc-=k;}
        if(seen>=limit || bound>=best-1e-13 || (std::isfinite(stop) && (bound>=stop || best<stop)))return bound;
        int i=ix[0];
        if(dominates){
            for(int candidate:ix){
                bool dominated=false;
                for(int j:ix)if(dominates[j*g+candidate]){dominated=true;break;}
                if(!dominated){i=candidate;break;}
            }
        }
        int old=n[i],qmax=std::min({B,old,label[i]?P:N});n[i]=0;
        double lower=cur;
        std::vector<double> tt(m),dd(m);
        std::vector<std::pair<int,int>> saved;
        for(int q=qmax;q>=0;q--){
            if(dominates && q<old && saved.empty()){
                for(int j:ix)if(dominates[i*g+j] && n[j]){saved.emplace_back(j,n[j]);n[j]=0;}
            }
            for(int j=0;j<m;j++){tt[j]=T[j]-q*t[j*g+i];dd[j]=D[j]-q*d[j*g+i];}
            double v=visit(tt,dd,n,B-q,P-label[i]*q,N-(1-label[i])*q);
            lower=std::min(lower,v);
            if(seen>=limit || (std::isfinite(stop) && best<stop)){if(q>0)lower=std::min(lower,bound);break;}
        }
        for(auto pair:saved)n[pair.first]=pair.second; n[i]=old;return lower;
    }
};
extern "C" void fraction_search(int m,int g,const double*T,const double*D,const double*t,const double*d,const double*w,const int*n,const int*label,int B,int P,int N,int limit,int allow_dom,double incumbent,double stop,double*out){
    std::vector<unsigned char> dom(g*g,0);
    bool deletion=allow_dom;for(int j=0;j<m*g;++j)if(d[j]>2 || std::floor(d[j])!=d[j] || t[j]>1 || std::floor(t[j])!=t[j])deletion=false;
    if(deletion){
        // Same-class exchange: a higher TP advantage on positives, or smaller FP advantage
        // on negatives, can always be deleted first in a minimizing world.
        for(int i=0;i<g;i++)for(int k=0;k<g;k++)if(i!=k && label[i]==label[k]){
            bool strict=false,ok=true;
            for(int j=0;j<m;j++){
                double v=w[j]*(label[i]?t[j*g+i]-t[j*g+k]:d[j*g+k]-d[j*g+i]);
                if(v<0){ok=false;break;}if(v>0)strict=true;
            }
            dom[i*g+k]=ok&&strict;
        }
    }
    FractionSearch p{m,g,limit,0,incumbent,stop,t,d,w,label,deletion?dom.data():nullptr};
    std::vector<int> counts(n,n+g);double l=p.visit({T,T+m},{D,D+m},counts,B,P,N);
    out[0]=std::min(l,p.best);out[1]=p.best;out[2]=p.seen;
}

