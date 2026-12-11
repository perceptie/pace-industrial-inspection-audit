#pragma once
#include <map>
// Unrestricted optional class-preserving box with at least one fixed unit in
// each class. Derivative intervals are directed integer divisions. w is the
// multiplicity of retained units of each signature.
using Ten=std::array<int,10>;
struct Optional {
    struct Atom {Ten t{},e{};};
    std::vector<Atom> atoms;
    Ten baseT{},baseE{};Five best{};Vec choice;long long seen=0;
    Five score(const Ten&t,const Ten&e,const Ten&T,const Ten&E){
        Five v;
        for(int i=0;i<5;i++){
            long long a=t[i],b=T[i+5],da=2*a+e[i],db=2*b+E[i+5];
            v[i]={2*(a*db-b*da),da*db};
        }
        return v;
    }
    void visit(Vec lo,Vec hi){
        ++seen;for(;;){
            auto tl=baseT,th=tl,el=baseE,eh=el;
            for(size_t i=0;i<atoms.size();++i)for(int j=0;j<10;j++){
                auto a=atoms[i];tl[j]+=lo[i]*a.t[j];th[j]+=hi[i]*a.t[j];el[j]+=lo[i]*a.e[j];eh[j]+=hi[i]*a.e[j];
            }
            Five at=score(tl,el,tl,el);
            if(compare_five(at,best)<0){best=at;choice=lo;}
            if(compare_five(score(tl,eh,th,el),best)>=0)return;
            long long L[2][10],H[2][10],lower=0,upper=0;
            for(auto q:at)lower+=floor_scaled(q);
            for(auto q:best)upper-=floor_scaled({-q.n,q.d});
            for(int j=0;j<10;j++){
                long long dl=2*tl[j]+el[j],dh=2*th[j]+eh[j];
                L[0][j]=floor_scaled({-2LL*th[j],dl*(dl+1)});H[0][j]=-floor_scaled({2LL*tl[j],dh*(dh+1)});
                L[1][j]=floor_scaled({2LL*el[j],dh*(dh+2)});H[1][j]=-floor_scaled({-2LL*eh[j],dl*(dl+2)});
                if(j>=5)for(int m=0;m<2;m++){auto v=L[m][j];L[m][j]=-H[m][j];H[m][j]=-v;}
            }
            bool changed=false;int split=-1;long long spread=-1;
            for(size_t i=0;i<atoms.size();++i)if(lo[i]<hi[i]){
                long long l=0,h=0;
                for(int j=0;j<10;j++)if(atoms[i].t[j]||atoms[i].e[j]){int m=atoms[i].t[j];l+=L[m][j];h+=H[m][j];}
                auto n=hi[i]-lo[i];lower+=std::min(0LL,l)*n;
                if(l>=0){hi[i]=lo[i];changed=true;}else if(h<=0){lo[i]=hi[i];changed=true;}
                else if(n*(h-l)>spread){split=i;spread=n*(h-l);}
            }
            if(lower>=upper)return;
            if(changed)continue;
            if(split<0)return;
            int mid=(lo[split]+hi[split])/2;auto child=lo;child[split]=mid+1;
            visit(child,hi);hi[split]=mid;
        }
    }
};
extern "C" long long exact_optional(int g,const int*codes,const int*counts,const int*baseT,const int*baseE,int*keep){
    Optional s;std::copy(baseT,baseT+10,s.baseT.begin());std::copy(baseE,baseE+10,s.baseE.begin());
    for(int i=0;i<g;i++){
        Optional::Atom a;int y=codes[11*i];
        for(int j=0;j<10;j++){int p=codes[11*i+j+1];a.t[j]=y*p;a.e[j]=(y!=p);}
        s.atoms.push_back(a);
    }
    s.best=s.score(s.baseT,s.baseE,s.baseT,s.baseE);s.choice=Vec(g);
    s.visit(Vec(g),Vec(counts,counts+g));std::copy(s.choice.begin(),s.choice.end(),keep);return s.seen;
}

