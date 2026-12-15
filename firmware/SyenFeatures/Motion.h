#pragma once
#include "Adapt.h"
namespace motion {
static bool detected=false;
static int hits=0,quiet=0,onset=0;
inline void reset(){detected=false;hits=quiet=onset=0;}
// Called exactly once per fresh sample. 104 Hz.
inline int update(int n){
 if(n<10)return 0;
 float acc=0,gyro=0;
 for(int c=0;c<3;c++){
  float dv=0,g=0;
  for(int k=n-3;k<n;k++){
   dv+=personal::x[k][c]-personal::x[k-6][c];
   g+=personal::x[k][c+3];
  }
  acc+=dv*dv/9;gyro+=g*g/9;
 }
 if(!detected){
  if(n<36)return 0;
  hits=(acc>.36f||gyro>.0324f)?hits+1:0;
  if(hits>=3){detected=true;onset=n;return 1;}
  if(n>=156)return -1;
 }else{
  quiet=(acc<.16f && gyro<.0196f)?quiet+1:0;
  if(n-onset>=55 && quiet>=47)return 2;
 }
 return n>=380?-2:0;
}
}
