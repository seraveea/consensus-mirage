#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <array>
#include <cmath>
using namespace std;
// For each wrong label, integrate its victory probability in a uniformly chosen
// half of a reallocated pool, plus the chance of winning both halves.
struct Dist {double win[16]={},both=0;};
static unordered_map<string,Dist> memo;
static int C[17][17];
struct Enumerator{
    int n,ca[16],cb[16],a[17]={},b[17]={};
    long long count=0;
    Dist d;
    // rank in the pool is ascending by deterministic priority, including the fixed valid answers
    void rec(int j,int na,int nb,int wc,int wk,int vc,int vk,int multiplicity){
        if (j==n) {
            assert(!na&&!nb);
            count+=multiplicity;
            if(wc<n)d.win[wc]+=multiplicity;
            if(vc<n)d.win[vc]+=multiplicity;
            if(wc==vc&&wc<n)d.both+=multiplicity;
            return;
        }
        for(int i=max(0,na-a[j+1]);i<=min(na,ca[j]);i++)
          for(int l=max(0,nb-b[j+1]);l<=min(nb,cb[j]);l++){
            int k=i+l,h=ca[j]+cb[j]-k;
            k=2*k-bad[j][0];h=2*h-bad[j][1];
            rec(j+1,na-i,nb-l,(k>wk||(k==wk&&k>0&&j<wc))?j:wc,max(k,wk),
                (h>vk||(h==vk&&h>0&&j<vc))?j:vc,max(h,vk),
                multiplicity*C[ca[j]][i]*C[cb[j]][l]);
          }
    }
    Dist calc(const int16_t *p,const int16_t *q,int mask0,int mask1,int first,
              int *labels,int &nw,int &pre0,int &pre1) {
        int all[16],m=0;
        for(int r=0;r<2;r++)for(int i=0;i<8;i++){int v=r?q[i]:p[i];if(v>=0)all[m++]=v;}
        sort(all,all+m);m=unique(all,all+m)-all;
        int co[16][2]={},counts[2][16]={},na=0,nb=0; int iscorrect[16]={};
        int s[16][2]={};
        for(int r=0;r<2;r++)for(int i=0;i<8;i++){
            int x=r?q[i]:p[i];bool good=(r?mask1:mask0)>>i&1;
            if(x<0){assert(!good);continue;}
            int j=lower_bound(all,all+m,x)-all;
            int sign=good?1:-1; assert(iscorrect[j]==0||iscorrect[j]==sign);
            iscorrect[j]=sign;
            counts[r][j]++;
            if(good)co[j][r]++;
            else {s[j][i>=first]++; if(!r)(i<first?na:nb)++;}
        }
        int bc[2]={},wr[2]={-1,-1},bw[2]={},threshold[2]={16,16};
        n=0;
        for(int j=0;j<m;j++){
            for(int r=0;r<2;r++){
                if(co[j][r]>bc[r]){bc[r]=co[j][r];threshold[r]=n;}
                if(counts[r][j]>bw[r]){wr[r]=j;bw[r]=counts[r][j];}
            }
            if(iscorrect[j]==-1){
                labels[n]=all[j];ca[n]=s[j][0];cb[n]=s[j][1];n++;
            }
        }
        pre0=wr[0]>=0&&iscorrect[wr[0]]<0?all[wr[0]]:-1;
        pre1=wr[1]>=0&&iscorrect[wr[1]]<0?all[wr[1]]:-1;
        nw=n;
        if(!n)return {};
        // A fixed correct winner is represented by a sentinel. A wrong count tying a higher-priority fixed answer
        // is penalized by a half vote. The remaining priority follows rank order.
        string key; for(int t:{na,nb,bc[0],threshold[0],bc[1],threshold[1]})key+=char(t);
        for(int j=0;j<n;j++){key+=char(ca[j]);key+=char(cb[j]);}
        auto it=memo.find(key); if(it!=memo.end())return it->second;
        for(int j=n-1;j>=0;j--){a[j]=a[j+1]+ca[j];b[j]=b[j+1]+cb[j];}
        for(int j=0;j<n;j++)for(int r=0;r<2;r++)bad[j][r]=int(j>=threshold[r]);
        rec(0,na,nb,16,bc[0]*2,16,bc[1]*2,1);
        assert(count==C[a[0]][na]*C[b[0]][nb]&&count>0);
        for(int j=0;j<n;j++)d.win[j]/=2.*count;
        d.both/=count;
        if(memo.size()<350000)memo.emplace(key,d);
        return d;
    }
    int bad[16][2]={};
};
template<int NR> void calc_pools(int N,int first,const int16_t *x,const uint8_t *h,double *out){
    for(int i=0;i<=16;i++){C[i][0]=C[i][i]=1;for(int j=1;j<i;j++)C[i][j]=C[i-1][j-1]+C[i-1][j];}
    for(int i=0;i<N;i++)for(int r=0;r<6;r++){
        int labels[4][16],sizes[4],w[8]; Dist d[4]; double u=0,v=0,pre=0,prex=0;
        for(int j=0;j<NR/2;j++){
            int p=i*6*NR+j*12+r;
            d[j]=Enumerator().calc(x+8*p,x+8*(p+6),h[p],h[p+6],first,labels[j],sizes[j],w[2*j],w[2*j+1]);
            u+=d[j].both;
            pre+=int(w[2*j]>=0&&w[2*j]==w[2*j+1]);
            for(int k=0;k<j;k++){
                int t=0,z=0;
                while(t<sizes[j]&&z<sizes[k]){
                    int cmp=labels[j][t]-labels[k][z];
                    if(!cmp)v+=d[j].win[t]*d[k].win[z];
                    if(cmp<=0)t++;
                    if(cmp>=0)z++;
                }
                for(int g=2*j;g<2*j+2;g++)for(int f=2*k;f<2*k+2;f++)prex+=int(w[f]>=0&&w[f]==w[g]);
            }
        }
        auto o=out+(i*6+r)*4; int m=NR/2, pairs=m*(m-1)/2;
        o[0]=pre/m;o[1]=u/m;o[2]=prex/(4*pairs);o[3]=v/pairs;
    }
}
extern "C" void measure(int N,int f,const int16_t *x,const uint8_t *h,double *out){calc_pools<8>(N,f,x,h,out);}
extern "C" void fresh(int N,int f,const int16_t *x,const uint8_t *h,double *out){calc_pools<4>(N,f,x,h,out);}
