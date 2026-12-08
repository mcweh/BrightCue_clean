#pragma once
#include "config.h"
#include <Wire.h>
#include <Arduino_BMI270_BMM150.h>
#include <RTClib.h>
#include <math.h>
// Nonblocking Modbus RTU for processed DFRobot SEN0518. No debug prints or long
// library waits on the USB port; valid replies require address, length and CRC.
namespace Optical {
static uint8_t buf[32]; static unsigned used=0; static bool waiting=false, started=false;
static uint32_t deadline=0,lastRequest=0,lastGood=0; static int hr=-1,spo2=-1; static bool valid=false;
inline uint16_t crc(const uint8_t* p,unsigned n) { uint16_t v=0xffff; while(n--){v^=*p++;for(int i=0;i<8;i++)v=(v&1)?(v>>1)^0xa001:v>>1;}return v; }
inline void send(bool start,uint32_t now) {
  while(Serial1.available()) Serial1.read();
  // Registers are word-addressed over UART: byte register 0x20/2 or 0x0C/2.
  uint8_t a[11]={0x20,0x10,0,0x10,0,1,2,0,1,0,0}; unsigned n=9;
  if(!start) {a[1]=3;a[3]=6;a[5]=4;n=6;}
  uint16_t c=crc(a,n); a[n++]=c&255;a[n++]=c>>8; Serial1.write(a,n);
  used=0;waiting=true;deadline=now+500;lastRequest=now;
}
inline void begin(){if(ENABLE_PPG){Serial1.begin(9600);lastRequest=millis()-4000;}}
inline void poll(uint32_t now) {
  if(!ENABLE_PPG)return;
  if(waiting){
    while(Serial1.available() && used<sizeof(buf))buf[used++]=Serial1.read();
    unsigned need=started?13:8;
    if(used>=need){
      uint16_t c=crc(buf,need-2); bool ok=buf[0]==0x20 && buf[need-2]==(c&255) && buf[need-1]==(c>>8);
      if(!started) started=ok && buf[1]==0x10 && buf[2]==0 && buf[3]==0x10 && buf[4]==0 && buf[5]==1;
      else { valid=false; if(ok && buf[1]==3 && buf[2]==8) {
        uint32_t h=(uint32_t(buf[5])<<24)|(uint32_t(buf[6])<<16)|(uint32_t(buf[7])<<8)|buf[8];
        int s=buf[3]; if(h>=30 && h<=240 && s>=1 && s<=100){hr=int(h);spo2=s;valid=true;lastGood=now;}
      }}
      waiting=false;
    } else if(int32_t(now-deadline)>=0){waiting=false;valid=false;if(started)started=false;}
  }
  if(!waiting && now-lastRequest>=4000)send(!started,now);
}
inline bool fresh(uint32_t now){return valid && now-lastGood<=6000;}
}
namespace Sensors {
static RTC_DS3231 rtc; static bool rtcOK=false,imuOK=false;
static float ax=NAN,ay=NAN,az=NAN,gx=NAN,gy=NAN,gz=NAN,mx=NAN,my=NAN,mz=NAN;
static uint32_t at=0,gt=0,mt=0,steps=0,lastStep=0;
static bool aSeen=false,gSeen=false,mSeen=false,armed=true;
static uint8_t consecutive=0;
inline bool readReg(uint8_t addr,uint8_t reg,uint8_t* out,uint8_t n){
  Wire.beginTransmission(addr);Wire.write(reg);if(Wire.endTransmission(false)!=0)return false;
  if(Wire.requestFrom(addr,n)!=n){while(Wire.available())Wire.read();return false;}
  for(unsigned i=0;i<n;i++)out[i]=Wire.read();return true;
}
inline void begin(){Wire.begin();Wire.setClock(100000);
  // Initialize AM-057 temperature sensor
if (!TEMP_IS_TMP117) {
    Wire.beginTransmission(TEMP_ADDR);
    Wire.write(0x01);
    Wire.write(0x00);
    Wire.endTransmission();
}
  
  rtcOK=rtc.begin();imuOK=IMU.begin();Optical::begin();}
inline float temp() {
    uint8_t b[2];

    if (!readReg(TEMP_ADDR, 0x00, b, 2))
        return NAN;

    uint16_t raw = ((uint16_t)b[0] << 8) | b[1];

    float t;

    if (TEMP_IS_TMP117) {
        t = (int16_t)raw / 128.0f;
    } else {
        // AM-057 module-specific upper-bit correction
        t = (raw & 0x3FFF) / 256.0f;
    }

    if (t < 0.0f || t > 50.0f)
        return NAN;

    return t;
}
inline bool stamp(char* dst,size_t size){dst[0]=0;uint8_t status;
  if(!rtcOK || !readReg(RTC_ADDR,0x0f,&status,1) || (status&0x80))return false;
  DateTime t=rtc.now();if(!t.isValid())return false;
  snprintf(dst,size,"%04u-%02u-%02uT%02u:%02u:%02uZ",unsigned(t.year()),unsigned(t.month()),unsigned(t.day()),unsigned(t.hour()),unsigned(t.minute()),unsigned(t.second()));return true;
}
inline void poll(uint32_t now){
  Optical::poll(now); if(!imuOK)return;
  if(IMU.accelerationAvailable()&&IMU.readAcceleration(ax,ay,az)){
    if(!aSeen || now-at>100){consecutive=0;armed=true;}
    at=now;aSeen=true;
    float deviation=fabsf(sqrtf(ax*ax+ay*ay+az*az)-1.0f);
    if(deviation>STEP_THRESHOLD_G){if(consecutive<255)++consecutive;
      if(armed && consecutive>=STEP_CONSECUTIVE && now-lastStep>=STEP_REFRACTORY_MS){++steps;lastStep=now;armed=false;}}
    else{consecutive=0;armed=true;}
  }
  if(IMU.gyroscopeAvailable()&&IMU.readGyroscope(gx,gy,gz)){gt=now;gSeen=true;}
  if(IMU.magneticFieldAvailable()&&IMU.readMagneticField(mx,my,mz)){mt=now;mSeen=true;}
}
}
