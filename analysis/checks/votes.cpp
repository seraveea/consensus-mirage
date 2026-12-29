// Count valid pooled winners and agreements per question cluster, in descending order of support.
#include <cstdint>
#include <cassert>
#include <algorithm>
static int top(const int16_t *x,int n,int &k){
    int best=4096;
    k=0;
    for(int i=0;i<n;++i) if(x[i]>=0){
        int c=0;
        for(int j=0;j<n;++j) c+=x[i]==x[j];
        if(c>k||(c==k&&x[i]<best)){best=x[i];k=c;}
    }
    return best;
}
extern "C" void hist(int nr,int N,const int16_t *x,const uint8_t *h,const int32_t *ids,float *out){
    for(int i=0;i<N;i++)for(int a=0;a<6;a++){
        auto slot=[&](int r){return (i*nr+r)*6+a;};
        int w[8],k;
        for(int r=0;r<nr;r++) w[r]=top(x+slot(r)*8,8,k);
        for(int r=0;r<nr;r++)for(int s=r+1;s<nr;s++){
            int16_t y[16];
            std::copy_n(x+slot(r)*8,8,y);std::copy_n(x+slot(s)*8,8,y+8);
            int winner=top(y,16,k);
            if(!k)continue;
            int mask=h[slot(r)]|(h[slot(s)]<<8), right=0;
            for(int t=0;t<16;t++) if(y[t]==winner&&((mask>>t)&1))right=1;
            bool agree=w[r]==w[s]&&w[r]!=4096;
            assert(!agree||w[r]==winner);
            assert(agree||k<=12);
            for(int j=0;j<=int(agree);j++){
                auto p=out+((((ids[i]*2+j)*6+a)*16+16-k)*2);
                p[0]++;p[1]+=right;
            }
        }
    }
}
