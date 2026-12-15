#pragma once
#include "Signal.h"
namespace personal {
static float startCE,endCE,marginF;
static int nearestAZ,otherNet;
static float finalW[2][26][33];
inline float dot32(const float* w,const float* h){
 float v=w[32];for(int i=0;i<32;i++)v+=w[i]*h[i];return v;
}
inline void hiddenF(const float *input,float *out,bool alt){
 const auto w=alt?alt1:weight1;const auto b=alt?altB1:bias1;
 const auto v=alt?alt2:weight2;const auto c=alt?altB2:bias2;
 float mid[64];
 for(int j=0;j<64;j++){
  float s=b[j];for(int k=alt?128:0;k<154;k++)s+=w[j][k]*input[k];
  mid[j]=fmaxf(0,s);
 }
 for(int j=0;j<32;j++){
  float s=c[j];for(int k=0;k<64;k++)s+=v[j][k]*mid[k];
  out[j]=fmaxf(0,s);
 }
}
inline bool fitOne(bool alt){
 auto W=finalW[int(alt)];const auto h=alt?altH:trainH;
 const auto w=alt?alt3:weight3;const auto b=alt?altB3:bias3;
 for(int i=0;i<3;i++){
  float z[154],o[32];
  for(int k=0;k<128;k++)z[k]=(probeH[i][k]-muF[k])/sdF[k];
  for(int k=0;k<26;k++)z[k+128]=probeF[i][k];
  hiddenF(z,o,alt);
  for(int k=0;k<32;k++)if(fabsf(o[k]-h[i][k])>.001f)return false;
 }
 for(int j=0;j<26;j++)for(int k=0;k<33;k++)W[j][k]=k==32?b[j]:w[j][k];
 static float grad[26][33];
 for(int epoch=0;epoch<=40;epoch++){
  for(auto &row:grad)for(float &v:row)v=0;
  float loss=0;
  for(int i=0;i<AZ_COUNT;i++){
   float s[26],peak=-1e20f,den=0;int y=i/(AZ_COUNT/26);
   for(int j=0;j<26;j++){s[j]=dot32(W[j],h[i]);peak=fmaxf(peak,s[j]);}
   loss+=peak-s[y];for(float &v:s){v=expf(v-peak);den+=v;}loss+=logf(den);
   for(int j=0;j<26;j++){
    float e=s[j]/den-(j==y?1.f:0.f);
    for(int k=0;k<32;k++)grad[j][k]+=e*h[i][k];
    grad[j][32]+=e;
   }
  }
  if(!epoch)startCE=loss/AZ_COUNT;
  if(epoch==40){endCE=loss/AZ_COUNT;break;}
  for(int j=0;j<26;j++)for(int k=0;k<33;k++)
   W[j][k]-=.08f*(grad[j][k]/AZ_COUNT+.01f*(W[j][k]-(k==32?b[j]:w[j][k])));
 }
 return endCE>=0 && endCE<startCE;
}
inline bool fitAZ(){return fitOne(true)&&fitOne(false);}
inline int classifyF(const float* z,bool alt){
 float h[32];hiddenF(z,h,alt);float top=-1e30f;int id=0;
 for(int j=0;j<26;j++){float v=dot32(finalW[int(alt)][j],h);if(v>top){id=j;top=v;}}
 return id;
}
inline int jointF(float &support){
 float costs[26],z[154],best=1e30f,next=1e30f,mean=0,var=0;
 for(int j=0;j<26;j++){
  float lo=1e30f,hi=lo;
  for(int i=j*12;i<(j+1)*12;i++){
   float cost=distance(bankD[i]);if(cost<lo){hi=lo;lo=cost;}else if(cost<hi)hi=cost;
  }
  float cost=costs[j]=.5f*(lo+hi);
  if(cost<best){next=best;best=cost;nearestAZ=j;}else if(cost<next)next=cost;
  z[128+j]=-logf(fmaxf(1e-6f,cost));mean+=z[128+j]/26;
 }
 for(int j=128;j<154;j++){z[j]-=mean;var+=z[j]*z[j]/26;}
 for(int j=128;j<154;j++)z[j]/=fmaxf(.01f,sqrtf(var));
 for(int k=0;k<128;k++)z[k]=(syen::b[k]-muF[k])/sdF[k];
 otherNet=classifyF(z,true);int id=classifyF(z,false);
 marginF=(next-best)/fmaxf(next,1e-6f);
 support=id==nearestAZ?marginF:(best-costs[id])/fmaxf(1e-6f,costs[id]);
 return id;
}
}
