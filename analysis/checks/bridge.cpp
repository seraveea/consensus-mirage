// Marginal of one uniformly chosen ballot after dealing wrong votes within source.
// Dynamic programming counts subsets of source slots, including repeated labels.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <unordered_map>
#include <cstdint>
using namespace std;
static long long C[33][33];
static unordered_map<string,double> memo;
static double marginal(int t,int n,int a[],int b[],int x,int y,int need,bool strict){
    int hi=min(a[t],x)+min(b[t],y);
    if(hi<need)return 0;
    unsigned short code[32];int k=0,A=a[t],B=b[t];
    for(int j=0;j<n;j++)if(j!=t){
        code[k++]=((a[j]*33+b[j])<<1)+(strict||j<t);
        A+=a[j];B+=b[j];
    }
    sort(code,code+k);
    string key((const char*)code,2*k);
    for(int v:{a[t],b[t],x,y,need})key+=char(v);
    auto it=memo.find(key);if(it!=memo.end())return it->second;
    long long num=0;
    for(int h=need;h<=hi;h++){
        // Choose h votes for the target, then cap each competitor according to its priority.
        long long w[9][9]={};
        bool possible=false;
        for(int i=max(0,h-min(b[t],y));i<=min(h,min(x,a[t]));i++){
            w[i][h-i]=C[a[t]][i]*C[b[t]][h-i];possible=true;
        }
        if(!possible)continue;
        for(int j=0;j<k;j++){
            int aa=(code[j]>>1)/33,bb=(code[j]>>1)%33,cap=h-(code[j]&1);
            if(!cap)continue;
            for(int u=x;u>=0;u--)for(int v=y;v>=0;v--)if(w[u][v])
                for(int i=0;i<=min(cap,min(x-u,aa));i++)for(int l=(i==0);l<=min(cap-i,min(y-v,bb));l++)
                    w[u+i][v+l]+=w[u][v]*C[aa][i]*C[bb][l];
        }
        num+=w[x][y];
    }
    double d=double(num)/(C[A][x]*C[B][y]);assert(d>=0&&d<=1);
    if(memo.size()<600000)memo.emplace(key,d);
    return d;
}
struct Ballot{
    int label[8],g[8];
};
struct D{
    double p[64]={},s=0;
};
static D pool(const Ballot *r,int first,int n,int lead){
    int a[32]={},b[32]={},lab[32],m=0,X[4]={},Y[4]={},hit[4]={},rank[4]={};
    for(int j=0;j<n;j++)for(int i=0;i<8;i++){
        int l=r[j].label[i];if(l<0)continue;
        if(!r[j].g[i]){lab[m++]=l; (i<first?X[j]:Y[j])++;continue;}
        int c=count(r[j].label,r[j].label+8,l);
        if(c>hit[j]||(c==hit[j]&&l<rank[j])){hit[j]=c;rank[j]=l;}
    }
    sort(lab,lab+m);m=unique(lab,lab+m)-lab;
    for(int j=0;j<n;j++)for(int i=0;i<8;i++)if(r[j].label[i]>=0&&!r[j].g[i]){
        int t=lower_bound(lab,lab+m,r[j].label[i])-lab;
        (i<first?a[t]:b[t])++;
    }
    D out;
    for(int j=0;j<n;j++)for(int t=0;t<m;t++){
        int need=max(1,hit[j]+int(rank[j]<lab[t]));
        out.p[lab[t]]+=marginal(t,m,a,b,X[j],Y[j],need,false)/n;
        if(lab[t]==lead)out.s+=marginal(t,m,a,b,X[j],Y[j],hit[j]+1,true)/n;
    }
    return out;
}
static double dot(const D& a,const D& b,int n){
    double u=0;for(int i=0;i<n;i++)u+=a.p[i]*b.p[i];return u;
}
static int leader(const int16_t *x,const uint8_t *h,int &freq){
    int w=-1;freq=0;
    for(int a=0;a<4;a++)for(int j=0;j<8;j++){
        int v=x[48*a+j];if(v<0)continue;
        int c=0;for(int z=0;z<4;z++)c+=count(x+48*z,x+48*z+8,v);
        if(c>freq){freq=c;w=(h[6*a]>>j&1)?-1:v;}else if(c==freq&&v!=w)w=-1;
    }
    return w;
}
// Columns: all, leader, <16 leader, <16 strict, no leader (before/after);
// fixed 16 cross-half pairs before, after pairs, after four; original 24 before/after;
// same 16 pairs with all three pairings within each half, averaged independently.
extern "C" void bridge(int N,int first,const int16_t *x,const uint8_t *h,double *out){
    for(int i=0;i<=32;i++){C[i][0]=C[i][i]=1;for(int j=1;j<i;j++)C[i][j]=C[i-1][j-1]+C[i-1][j];}
    const int parts[][4]={{0,1,2,3},{0,2,1,3},{0,3,1,2}};
    for(int i=0;i<N;i++){
        int freq[2],ref[2];for(int z=0;z<2;z++){
            int idx=48*i+(1-z)*24;ref[z]=leader(x+idx*8,h+idx,freq[z]);
        }
        for(int rule=0;rule<6;rule++){
            double *o=out+16*(i*6+rule);
            int lab[64],n=0;
            for(int j=0;j<8;j++)for(int t=0;t<8;t++){
                int v=x[(48*i+6*j+rule)*8+t];if(v>=0)lab[n++]=v;
            }
            sort(lab,lab+n);n=unique(lab,lab+n)-lab;
            D before[8],paird[4],four[2],balanced[2];Ballot r[8];
            int win[8];bool strict[8];
            for(int j=0;j<8;j++){
                int u=48*i+6*j+rule,cnt[64]={},good[64]={},best=0,w=-1;
                for(int t=0;t<8;t++){
                    int v=x[u*8+t],l=v<0?-1:lower_bound(lab,lab+n,v)-lab;
                    r[j].label[t]=l;r[j].g[t]=(h[u]>>t)&1;
                    if(l>=0){cnt[l]++;good[l]=r[j].g[t];}
                }
                for(int l=0;l<n;l++)if(cnt[l]>best){best=cnt[l];w=l;}
                win[j]=w>=0&&!good[w]?w:-1;
                if(win[j]>=0)before[j].p[w]=1;
                strict[j]=best&&count(cnt,cnt+n,best)==1;
            }
            for(int z=0;z<2;z++){
                int idx=4*z,t=lower_bound(lab,lab+n,ref[z])-lab;
                if(t==n||lab[t]!=ref[z])t=-1;
                bool low=freq[z]<16;
                for(int j=idx;j<idx+4;j++)for(int k=j+1;k<idx+4;k++)if(win[j]>=0&&win[j]==win[k]){
                    o[0]+=1./12;if(ref[z]<0)o[8]+=1./12;
                    if(win[j]==t){o[2]+=1./12;if(low){o[4]+=1./12;if(strict[j]&&strict[k])o[6]+=1./12;}}
                }
                four[z]=pool(r+idx,first,4,-1);
                for(int p=0;p<3;p++){
                    D d[2];
                    for(int a=0;a<2;a++){
                        Ballot rr[]={r[idx+parts[p][2*a]],r[idx+parts[p][2*a+1]]};
                        d[a]=pool(rr,first,2,low?t:-1);
                        if(!p)paird[z*2+a]=d[a];
                        for(int l=0;l<n;l++)balanced[z].p[l]+=d[a].p[l]/6;
                    }
                    double val=dot(d[0],d[1],n)/6;
                    o[1]+=val;if(ref[z]<0)o[9]+=val;
                    if(t>=0){double v=d[0].p[t]*d[1].p[t]/6;o[3]+=v;
                        if(low){o[5]+=v;o[7]+=d[0].s*d[1].s/6;}}
                }
            }
            for(int j=0;j<4;j++)for(int k=j+1;k<4;k++){
                double obs=0;
                for(int a=2*j;a<2*j+2;a++)for(int b=2*k;b<2*k+2;b++)obs+=dot(before[a],before[b],n)/4;
                double post=dot(paird[j],paird[k],n);
                o[13]+=obs/6;o[14]+=post/6;
                if(j<2&&k>=2){o[10]+=obs/4;o[11]+=post/4;}
            }
            o[12]=dot(four[0],four[1],n);o[15]=dot(balanced[0],balanced[1],n);
        }
    }
}
