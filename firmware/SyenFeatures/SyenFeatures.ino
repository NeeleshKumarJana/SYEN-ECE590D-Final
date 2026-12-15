// SparkFun LSM6DSO, Teensy 4.1, USB Serial. No external sensor library.
#include <Wire.h>
#include "Motion.h"
uint32_t started=0,lastSeen=0,lastPoll=0,lastStatus=0,pairs=0,errors=0,prior=0,worst=0;
int nSamples=0;
bool held=false, active=false, adaptive=false, cue=false;
uint32_t ticks[384];
const uint8_t addr=0x6B;
float latest[6]={};

bool readIMU(uint8_t reg,uint8_t* data,uint8_t n) {
  Wire.beginTransmission(addr); Wire.write(reg);
  if(Wire.endTransmission(false)!=0 || Wire.requestFrom(addr,n)!=n) return false;
  for(int i=0;i<n;i++) data[i]=Wire.read();
  return true;
}
bool writeIMU(uint8_t reg,uint8_t value) {
  Wire.beginTransmission(addr); Wire.write(reg); Wire.write(value);
  return Wire.endTransmission()==0;
}
void fatal(const char *reason) {
  while(true) { if(Serial) {Serial.println(reason);} delay(900); }
}
void setup() {
  Serial.begin(115200);
  if(!personal::cnnTest()) fatal("ERR CNN_SELF_TEST");
  if(!personal::fitAZ()) fatal("ERR TRAIN_LOSS");
  Wire.begin(); Wire.setClock(100000); delay(200);
  uint8_t id=0, cfg[3]={};
  if(!readIMU(0x0F,&id,1)) fatal("ERR NO_ACK 0x6B");
  if(id!=0x6C) fatal("ERR EXPECTED WHO_AM_I 0x6C");
  if(!writeIMU(0x12,0x01)) fatal("ERR RESET");
  delay(100);
  // Block update and address increment, 104 Hz +/-4g, 104 Hz +/-500 dps.
  if(!writeIMU(0x12,0x44)||!writeIMU(0x10,0x48)||!writeIMU(0x11,0x44)||
     !readIMU(0x10,cfg,3)||cfg[0]!=0x48||cfg[1]!=0x44||cfg[2]!=0x44)
     fatal("ERR LSM6DSO_CONFIG");
  delay(150);
  lastStatus=millis()-12000;
}
void pollIMU() {
  if(uint32_t(micros()-lastPoll)<1000) return;
  lastPoll=micros();
  uint8_t st=0, buf[12];
  if(!readIMU(0x1E,&st,1)){errors++;return;}
  if((st&3)!=3) return;
  if(!readIMU(0x22,buf,12)){errors++;return;}
  for(int i=0;i<6;i++) {
    int16_t raw=int16_t(uint16_t(buf[2*i])|(uint16_t(buf[2*i+1])<<8));
    if(i<3) latest[i+3]=raw*(0.0175f*0.01745329252f);
    else latest[i-3]=raw*(0.000122f*9.80665f);
  }
  pairs++; lastSeen=millis();
  uint32_t us=micros()-started;
  if(active && us<4000000UL && nSamples<384){
    if(us-prior>worst)worst=us-prior;
    prior=us;
    for(int c=0;c<6;c++)personal::x[nSamples][c]=latest[c];
    ticks[nSamples]=us; nSamples++;
  }
}
void showAZ(){
  Serial.print("SYFEAT1 "); Serial.print(AZ_CFG);Serial.print(" ");Serial.print(AZ_TAG);
  Serial.print(" ASK1 N=");Serial.print(AZ_COUNT);Serial.print(" CE=");Serial.print(personal::startCE,4);
  Serial.print("/");Serial.print(personal::endCE,4);
  Serial.println(lastSeen && millis()-lastSeen<200?" READY":" WAIT");
}
void finishAZ(){
 using namespace personal;
 if(nSamples<60||worst>50000||errors||(!adaptive && (nSamples<225||nSamples>255||prior<2350000))){
   Serial.println("RETRY timing");return;
 }
 float power=0;
 for(int c=0;c<6;c++){
   float avg=0;for(int i=0;i<nSamples;i++)avg+=x[i][c]/nSamples;
   for(int i=0;i<nSamples;i++){float v=(x[i][c]-avg)/(c<3?2.f:.6f);power+=v*v;}
 }
 if(power/nSamples<.01f){Serial.println("RETRY little motion");return;}
 uint32_t t=micros();extract(nSamples);encode();
 int orig=0,full=0;
 for(int j=1;j<26;j++)if(logits[classId[j]]>logits[classId[orig]])orig=j;
 for(int j=1;j<52;j++)if(logits[j]>logits[full])full=j;
#if AZ_COUNT

 uint32_t elapsed=micros()-t;t=micros();float support; int guess=jointF(support);
 uint32_t dt=micros()-t;
 Serial.print("TRACE");for(int i=0;i<48;i++)for(int c=0;c<6;c++){Serial.print(" ");Serial.print(refined[i][c],5);}Serial.println();
 Serial.print("FINAL=");Serial.print(alphabet[guess]);Serial.print(" distance_net=");Serial.print(alphabet[otherNet]);Serial.print(" margin=");Serial.print(marginF,6);Serial.print(" support=");Serial.print(support,5);
 Serial.print(" student_us=");Serial.print(elapsed);Serial.print(" score_us=");Serial.print(dt);
#else
 (void)t;Serial.print("ENROLL");
#endif
 Serial.print(" dtw=");Serial.print(alphabet[nearestAZ]);
 Serial.print(" original26=");Serial.print(alphabet[orig]);Serial.print(" original52=");Serial.print(allLabels[full]);
 Serial.print(" start=");Serial.print(first);Serial.print(" end=");Serial.print(last);
 Serial.print(" n=");Serial.println(nSamples);
 }
void loop(){
 int previous=nSamples;
 pollIMU();
 if(active){
  uint32_t us=micros()-started;
  if(!cue && us>=350000){cue=true;Serial.println("GO");}
  int event=adaptive && previous!=nSamples?motion::update(nSamples):0;
  if(event==1)Serial.println("MOVING");
  if(errors || worst>50000 || us-prior>80000 || event<0 || us>=3900000){
   active=false;Serial.println(event==-1?"RETRY no motion":event==-2?"RETRY still moving":"RETRY sensor timing");return;
  }
  if(!adaptive && us>=2100000 && cue && !held){held=true;Serial.println("HOLD");}
  if(event==2 || (!adaptive && us>=2400000)){
   active=false;Serial.println("STOP");
   if(adaptive){
    int drop=motion::onset>32?motion::onset-32:0;
    nSamples-=drop;
    for(int i=0;i<nSamples;i++)for(int c=0;c<6;c++)personal::x[i][c]=personal::x[i+drop][c];
   }
   finishAZ();lastStatus=millis();
  }
  return;
 }
 if(!Serial.available())return;
 int ch=Serial.read();
 if(ch=='?'){showAZ();return;}
 if(ch=='!'||ch=='F'){
  if(!lastSeen||millis()-lastSeen>=200){Serial.println("RETRY sensor");return;}
  nSamples=0;prior=worst=errors=0;adaptive=ch=='!';cue=held=false;motion::reset();
  Serial.println("STILL");started=micros();active=true;
 }
}
