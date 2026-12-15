#pragma once
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include "Bank.h"
#include "LocalHead.h"
#include "SyenCNN.h"
#include "Expected.h"
namespace personal {
static const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZ";
static float x[384][6], temp[384][6], vec[384],energy[384],refined[48][6];
static int first,last;
static int8_t q[1536],logits[52];
inline bool cnnTest(){
  for(int i=0;i<1536;i++) q[i]=i%41-6;
  for(int j=0;j<3;j++){
    syen::infer(q,j==0?1:j==1?13:16,logits);
    for(int k=0;k<52;k++) if(logits[k]!=expectedLogits[j][k])return false;
  }
  return true;
}
inline int bound(int j,int n){return j<0?0:(j>=n?n-1:j);}
inline float percentile(int n,float f){
  float at=(n-1)*f;int i=int(at);
  return vec[i]+(at-i)*(vec[bound(i+1,n)]-vec[i]);
}
inline void smooth(int from,int n,int r){
  for(int i=0;i<n;i++) for(int c=0;c<6;c++){
    float v=0; for(int j=-r;j<=r;j++) v+=x[from+bound(i+j,n)][c];
    temp[i][c]=v/(2*r+1);
  }
}
inline void crop(int n){
  smooth(0,n,1);
  float med[3];
  for(int c=0;c<3;c++){
    for(int i=0;i<n;i++)vec[i]=temp[i][c+3];
    std::sort(vec,vec+n);med[c]=percentile(n,.5f);
  }
  for(int i=0;i<n;i++){
    energy[i]=0;
    for(int c=0;c<3;c++){
      float avg=0;
      for(int j=-10;j<=10;j++)avg+=temp[bound(i+j,n)][c];
      float a=(temp[i][c]-avg/21)/.5f, g=(temp[i][c+3]-med[c])/.13f;
      energy[i]+=a*a+g*g;
    }
  }
  float score[384];
  for(int i=0;i<n;i++){
    float sum=0;for(int j=-3;j<=3;j++)sum+=energy[bound(i+j,n)];
    vec[i]=score[i]=sqrtf(sum/7);
  }
  std::sort(vec,vec+n);
  float base=percentile(n,.15f),thr=fmaxf(1,base+.19f*(percentile(n,.97f)-base));
  int count=0; first=n;last=0;
  for(int i=0;i<n;i++){
    int hits=0;
    for(int j=i-3;j<=i+3;j++)if(j>=0&&j<n&&score[j]>thr)hits++;
    if(hits>=5){if(!count)first=i;last=i;count++;}
  }
  if(count<10){first=0;last=n;return;}
  first=bound(first-8,n);last=bound(last+8,n)+1;
}
inline float interp(int i,int c,int n,int frames){
  float t=float(i*(n-1))/(frames-1);int k=int(t);
  return temp[k][c]+(t-k)*(temp[bound(k+1,n)][c]-temp[k][c]);
}
inline void extract(int n){
  crop(n); int m=last-first;smooth(first,m,2);
  float ss=0;
  for(int c=0;c<6;c++){
    float mean=0;for(int i=0;i<m;i++)mean+=temp[i][c];mean/=m;
    for(int i=0;i<48;i++){
      float v=(interp(i,c,m,48)-mean)/(c<3?2.f:.6f);
      refined[i][c]=v;ss+=v*v;
    }
  }
  float scale=fmaxf(.15f,sqrtf(ss/288));
  for(auto &row:refined)for(auto &v:row)v/=scale;
}
inline float distance(const float* train){
  float rows[2][49];
  for(int j=0;j<=48;j++)rows[0][j]=1e30f;
  rows[0][0]=0;
  for(int i=0;i<48;i++){
    float *prev=rows[i%2],*next=rows[1-i%2];
    for(int j=0;j<=48;j++)next[j]=1e30f;
    for(int j=bound(i-8,48);j<=bound(i+8,48);j++){
      float s=0;
      for(int c=0;c<6;c++){float v=refined[i][c]-train[j*6+c];s+=v*v;}
      next[j+1]=s+fminf(prev[j],fminf(next[j],prev[j+1]));
    }
  }
  return rows[0][48];
}
inline void encode(){

  // Training choice crop+64 and (-x,+y,-z) for both sensors.
  for(auto &v:q)v=14;
  for(int c=0;c<6;c++)for(int i=0;i<64;i++){
    float raw=interp(i,c,last-first,64)*(c%3==1?1.f:-1.f);
    float v=c<3?raw*(16384.f/9.80665f):raw*57.2957795f*32.768f;
    float code=nearbyintf((v-inMean[c])/inSD[c]/.11882603168487549f+14);
    q[c*256+i]=int8_t(fmaxf(-128,fminf(127,code)));
  }
  syen::infer(q,4,logits);
}
}
