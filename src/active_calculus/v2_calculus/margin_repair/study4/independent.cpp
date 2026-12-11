#include <array>
#include <algorithm>
#include <vector>
#include <map>
#include <cmath>
// Floating-point cross-check only. The global rational exclusion proof is in r1_global.py.
// Independent deletion-count enumeration. Finite differences of adding one
// observation use E/(D*(D+2)) or -T/(D*(D+1)), with D=2*T+E.
struct Search {
 using Ten=std::array<int,10>;
 struct Atom{Ten tp{},err{};int n=0;};
 std::vector<Atom> atoms;Ten t0{},e0{};int direction;long double best;long long nodes=0;
 void visit(std::vector<int> l,std::vector<int> h){
  nodes++;for(;;){
   Ten tl=t0,th=t0,el=e0,eh=e0;
   for(size_t i=0;i<atoms.size();i++)for(int j=0;j<10;j++){tl[j]+=l[i]*atoms[i].tp[j];th[j]+=h[i]*atoms[i].tp[j];el[j]+=l[i]*atoms[i].err[j];eh[j]+=h[i]*atoms[i].err[j];}
   long double bound=0,at=0;long double lower[2][10],upper[2][10];
   for(int j=0;j<10;j++){
    int s=direction*(j<5?1:-1);int dl=2*tl[j]+el[j],dh=2*th[j]+eh[j];
    bound+=s>0?2.L*tl[j]/(2*tl[j]+eh[j]):-2.L*th[j]/(2*th[j]+el[j]);at+=s*2.L*tl[j]/dl;
    lower[1][j]=2.L*el[j]/(dh*(dh+2));upper[1][j]=2.L*eh[j]/(dl*(dl+2));
    lower[0][j]=-2.L*th[j]/(dl*(dl+1));upper[0][j]=-2.L*tl[j]/(dh*(dh+1));
    if(s<0)for(int k=0;k<2;k++){auto u=upper[k][j];upper[k][j]=-lower[k][j];lower[k][j]=-u;}
   }
   best=std::min(best,at);if(bound>best+1e-15L)return;
   int split=-1;bool change=false;long double score=-1;
   for(size_t i=0;i<atoms.size();i++)if(l[i]<h[i]){
    long double a=0,b=0;for(int j=0;j<10;j++)if(atoms[i].err[j]||atoms[i].tp[j]){int k=atoms[i].tp[j];a+=lower[k][j];b+=upper[k][j];}
    if(a>1e-16L){h[i]=l[i];change=true;}else if(b< -1e-16L){l[i]=h[i];change=true;}else if((h[i]-l[i])*(b-a)>score){score=(h[i]-l[i])*(b-a);split=i;}
   }
   if(change)continue;if(split<0)return;int mid=(l[split]+h[split])/2;auto child=l;child[split]=mid+1;visit(child,h);h[split]=mid;
  }
 }
};
extern "C" long long independent(int n,const int*codes,const int*state,int sg,double*res){
 Search s; s.direction=sg;s.best=10;std::map<int,int> count;
 for(int i=0;i<n;i++)if(state[i]>=0&&codes[i]){
  int c=codes[i],y=c>>10;if(state[i]==0){count[c]++;continue;}
  for(int j=0;j<10;j++){int h=(c>>j)&1;s.t0[j]+=y*h;s.e0[j]+=(y!=h);}
 }
 std::vector<int> l,h;for(auto [c,v]:count){Search::Atom a;int y=c>>10;for(int j=0;j<10;j++){int p=(c>>j)&1;a.tp[j]=p*y;a.err[j]=(p!=y);}s.atoms.push_back(a);l.push_back(0);h.push_back(v);}
 s.visit(l,h);*res=double(s.best/5);return s.nodes;
}
