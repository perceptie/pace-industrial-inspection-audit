#include "engine.cpp"
#include <chrono>
#include <stdexcept>
struct ClassCounts {
 int count=0,total=0,free[11]={};
 double endpoint(int s,int bucket=-1,int action=-1)const{
  int n=count+(action==0),a=total+(action==0?bucket-5:0);
  for(int i=0;i<=10;i++){
   int k=s?10-i:i, value=k-5, m=free[k]-(bucket==k);
   if (s ? value*n<=a : value*n>=a) break;
   a+=value*m;n+=m;
  }
  return std::nextafter(double(a)/(5*n),s?INFINITY:-INFINITY);
 }
};
extern "C" void ba_series(int n,int k,int steps,const int*y,const int*d,const int*st,const int*order,const int*drop,double*out){
 for(int j=0;j<k;j++){
  ClassCounts c[2];for(int i=0;i<n;i++){int b=d[j*n+i];auto& v=c[y[i]];if(st[i]>0){v.count++;v.total+=b-5;}else if(!st[i])v.free[b]++;}
  for(int t=0;t<=steps;t++){
   for(int h=0;h<2;h++)out[(t*k+j)*2+h]=std::nextafter((c[0].endpoint(h)+c[1].endpoint(h))/2,h?INFINITY:-INFINITY);
   if(t<steps){int i=order[t],b=d[j*n+i];auto& v=c[y[i]];v.free[b]--;if(!drop[i]){v.count++;v.total+=b-5;}}
  }
 }
}
inline int verdict(double l,double u,double e){
 if(l>1e-12)return 1;if(u< -1e-12)return -1;
 if(e>0&&l>=-e+1e-12&&u<=e-1e-12)return 2;return 0;
}
inline double rho(double l,double u,double e){return std::max(0.,-l-e)+std::max(0.,u-e);}
void brier_bounds(int n,const int* y,const int* v,int row,const int* state,bool children,double* bounds,int* w){
 exact_means(n,y,v+row*n*Dyadic::digits,state,0,children,bounds,w);
}
void brier_bounds(int n,const int* y,const double* v,int row,const int* state,bool children,double* bounds,int* w){
 msolve(n,y,v+row*n,state,0,children,bounds,w);
}
template<class Values>
int run_trajectory(int n,int k,int budget,int objective,int policy,double eps,const int*y,const int*types,const int*ab,const int*primary,const int*codes,const Values*values,const int*start,const int*drop,const double*prior,const double*static_score,const double*truth,int*audits,int*curves,int*issued,int*latest,int*top_at,double*lat,int*verify){
 vector<int> state(start,start+n),w(2*n),focus(k),label(k);
 vector<double> bounds(2*k),base(2*k),buf(2+4*n),gain(2*n);
 vector<std::array<ClassCounts,2>> hist(k);
 for(int j=0;j<k;j++)if(types[j]==0)for(int i=0;i<n;i++){
  auto& a=hist[j][y[i]];int b=codes[j*n+i];if(state[i]>0){a.count++;a.total+=b-5;}else if(!state[i])a.free[b]++;
 }
 auto solve=[&](int j,bool child){int type=types[j];
  if(type==0){
   double h[2][2];for(int s=0;s<2;s++){for(int c=0;c<2;c++)h[c][s]=hist[j][c].endpoint(s);buf[s]=std::nextafter((h[0][s]+h[1][s])/2,s?INFINITY:-INFINITY);}
   if(child){double fast[2][2][2][11];for(int c=0;c<2;c++)for(int b=0;b<11;b++)if(hist[j][c].free[b])
    for(int action=0;action<2;action++)for(int s=0;s<2;s++)fast[c][action][s][b]=std::nextafter((hist[j][c].endpoint(s,b,action)+h[1-c][s])/2,s?INFINITY:-INFINITY);
    for(int i=0;i<n;i++)if(!state[i])for(int a=0;a<2;a++)for(int s=0;s<2;s++)buf[2+(2*a+s)*n+i]=fast[y[i]][a][s][codes[j*n+i]];
   }
  }else if(type==1)brier_bounds(n,y,values,j,state.data(),child,buf.data(),w.data());
  else fsolve(n,codes+j*n,state.data(),child,buf.data(),w.data());
 };
 auto guaranteed=[&](double v){return eps?v>=-eps+1e-12:v>1e-12;};
 for(int t=0;t<=budget;t++){
  auto tic=std::chrono::steady_clock::now(); int cnt[3]={},beats[10]={};bool viable[10];std::fill(viable,viable+10,true);
  for(int j=0;j<k;j++){
   if(!label[j]||types[j]==0){solve(j,false);bounds[2*j]=buf[0];bounds[2*j+1]=buf[1];}
   double l=bounds[2*j],u=bounds[2*j+1];if(!t){base[2*j]=l;base[2*j+1]=u;}
   int v=verdict(l,u,eps);if(!label[j]&&v){label[j]=v;issued[j]=t;issued[k+j]=v;}
   if(label[j]&&primary[j])cnt[types[j]]++;
   if((v==1&&truth[j]<=0)||(v==-1&&truth[j]>=0)||(v==2&&std::abs(truth[j])>eps+1e-15)||truth[j]<l-1e-11||truth[j]>u+1e-11)verify[0]++;
   if(v)verify[1]++;
   if(types[j]==0){int a=ab[2*j],b=ab[2*j+1];beats[a]+=guaranteed(l);beats[b]+=guaranteed(-u);if(l>eps+1e-12)viable[b]=false;if(-u>eps+1e-12)viable[a]=false;}
  }
  int top=0;for(int a=1;a<=9;a++)if(beats[a]==8){
   top++;if(top_at[a]<0)top_at[a]=t;verify[2]++;
   for(int j=0;j<k;j++)if(types[j]==0&&((ab[2*j]==a&& !guaranteed(truth[j]))||(ab[2*j+1]==a&&!guaranteed(-truth[j]))))verify[0]++;
  }
  for(int m=0;m<3;m++)curves[3*t+m]=cnt[m];
  if(t==budget||(objective==0&&top)||(objective==1&&cnt[0]==34)||(objective==2&&cnt[0]+cnt[1]+cnt[2]==102)){
   for(int j=0;j<k;j++){solve(j,false);latest[j]=verdict(buf[0],buf[1],eps);}
   return t;
  }
  std::fill(gain.begin(),gain.end(),0.);
  if(policy<=2)for(int j=0;j<k;j++){
   double l=bounds[2*j],u=bounds[2*j+1];
   bool use=!label[j]&&primary[j];
   if(objective==0)use=(viable[ab[2*j]]&&!guaranteed(l))||(viable[ab[2*j+1]]&&!guaranteed(-u));
   if(!use)continue;solve(j,true);
   double norm=policy==2?rho(base[2*j],base[2*j+1],eps):base[2*j+1]-base[2*j];
   if(norm<=0)continue;
   for(int a=0;a<2;a++)for(int i=0;i<n;i++)if(!state[i]){
    double x=buf[2+2*a*n+i],z=buf[2+(2*a+1)*n+i];
    gain[a*n+i]+=(policy==2?rho(l,u,eps)-rho(x,z,eps):u-l-(z-x))/norm;
   }
  }
  double most=-1e100;for(int i=0;i<n;i++)if(!state[i]){
   double s=policy>2?static_score[i]:policy==1?(1-prior[i])*gain[i]+prior[i]*gain[n+i]:std::min(gain[i],gain[n+i]);gain[i]=s;most=std::max(most,s);
  }
  int i=0;while(state[i]||gain[i]<most-1e-12)i++;audits[t]=i;
  for(int j=0;j<k;j++)if(types[j]==0){auto& a=hist[j][y[i]];int b=codes[j*n+i];a.free[b]--;if(!drop[i]){a.count++;a.total+=b-5;}}
  state[i]=drop[i]?-1:1;lat[t]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tic).count();
 }
 return -1;
}

extern "C" int trajectory(int n,int k,int budget,int objective,int policy,double eps,const int*y,const int*types,const int*ab,const int*primary,const int*codes,const double*values,const int*start,const int*drop,const double*prior,const double*static_score,const double*truth,int*audits,int*curves,int*issued,int*latest,int*top_at,double*lat,int*verify){
 return run_trajectory(n,k,budget,objective,policy,eps,y,types,ab,primary,codes,values,start,drop,prior,static_score,truth,audits,curves,issued,latest,top_at,lat,verify);
}

extern "C" int trajectory_exact(int n,int k,int budget,int objective,int policy,double eps,const int*y,const int*types,const int*ab,const int*primary,const int*codes,const int*values,const int*start,const int*drop,const double*prior,const double*static_score,const double*truth,int*audits,int*curves,int*issued,int*latest,int*top_at,double*lat,int*verify){
 return run_trajectory(n,k,budget,objective,policy,eps,y,types,ab,primary,codes,values,start,drop,prior,static_score,truth,audits,curves,issued,latest,top_at,lat,verify);
}
