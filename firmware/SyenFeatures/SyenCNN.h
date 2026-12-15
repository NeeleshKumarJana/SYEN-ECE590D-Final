#pragma once
#include "Weights.h"
// Portable CPU implementation for the fixed SYEN 6x256 student only.
// Uses time-major scratch to avoid round-trip transpose/reshape nodes.
namespace syen {
static int8_t a[6144], b[6144], skip[4096];
inline int8_t quant(int32_t x,int32_t m,int shift,int zp) {
  // Fixed point requantization. High multiply with nearest rounding, then
  // divide by power of two with half cases rounded away from zero.
  int64_t product=int64_t(x)*m;
  int32_t high=int32_t((product+1073741824LL)>>31);
  int result=high;
  if(shift) {
    int mask=(1<<shift)-1;
    result=(high>>shift)+((high & mask)>((mask>>1)+(high<0)));
  }
  result+=zp;
  return int8_t(result>127?127:result< -128?-128:result);
}
inline void conv(const int8_t* src,int8_t* dst,int len,int channels,int filters,
                 int width,int stride,int pad,const int8_t* weights,
                 const int32_t* biases,const int32_t* multiplier,const uint8_t* shift,
                 int iz,int oz,const int8_t* activation=nullptr) {
  int n=(len+2*pad-width)/stride+1;
  for(int t=0;t<n;t++){
    int first=t*stride-pad;
    int lo=first<0?-first:0, hi=first+width>len?len-first:width;
    int count=(hi-lo)*channels;
    const int8_t* signal=src+(first+lo)*channels;
    for(int f=0;f<filters;f++){
      int32_t sum=biases[f];
      const int8_t* w=weights+(f*width+lo)*channels;
      for(int k=0;k<count;k++) sum+=(int(signal[k])-iz)*int(w[k]);
      int8_t y;
      if(filters==52) { // Per-channel fully connected reference uses one rounding.
        int d=31+shift[f];
        int v=int((int64_t(sum)*multiplier[f]+(1LL<<(d-1)))>>d)+oz;
        y=int8_t(v>127?127:v< -128?-128:v);
      } else y=quant(sum,multiplier[f],shift[f],oz);
      *dst++=activation?activation[int(y)+128]:y;
    }
  }
}
inline void merge(int n,const int8_t* table) {
  for(int j=0;j<n;j++) a[j]=table[(int(a[j])+128)*256+int(skip[j])+128];
}
#define SYEN_COEFF(j) w##j,b##j,m##j,r##j,in##j,out##j
// Input is 1536 signed bytes in contiguous [channel][time] order.
// blocks = ceil(valid_length / 16). Output = all 52 quantized logits.
inline bool infer(const int8_t* imu,int blocks,int8_t* logits) {
  if(blocks<1 || blocks>16) return false;
  for(int t=0;t<256;t++) for(int c=0;c<6;c++) b[t*6+c]=imu[c*256+t];
  conv(b,a,256,6,48,7,2,3,SYEN_COEFF(5),lut6);
  conv(a,skip,128,48,64,1,2,0,SYEN_COEFF(11));
  conv(a,b,128,48,64,5,2,2,SYEN_COEFF(17),lut19);
  conv(b,a,64,64,64,3,1,1,SYEN_COEFF(20));
  merge(4096,lut23);
  conv(a,skip,64,64,96,1,2,0,SYEN_COEFF(26));
  conv(a,b,64,64,96,5,2,2,SYEN_COEFF(32),lut33);
  conv(b,a,32,96,96,3,1,1,SYEN_COEFF(34));
  merge(3072,lut37);
  conv(a,skip,32,96,128,1,2,0,SYEN_COEFF(40));
  conv(a,b,32,96,128,5,2,2,SYEN_COEFF(46),lut47);
  conv(b,a,16,128,128,3,1,1,SYEN_COEFF(48));
  merge(2048,lut51);
  for(int c=0;c<128;c++){
    int sum=0;
    for(int t=0;t<blocks;t++) sum+=int(a[128*t+c])+128;
    b[c]=poolLUT[sum];
  }
  conv(b,logits,1,128,52,1,1,0,SYEN_COEFF(55));
  return true;
}
#undef SYEN_COEFF
}
