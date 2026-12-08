#include "config.h"
#include "protocol.h"
#include "microphone.h"
#include "sensors.h"
#include "speaker.h"
#include "storage.h"

// USB modes: idle, S (legacy PCM1), M (PCM1 + BIO1), B (BIO1 only), X stop.
// P plays test prompt; disabled during the initial WAV/SD bench session.
// F finalizes SD recording; X still stops only USB streaming.
static char mode=0;
static Mic::Stats stats;
static Mic::Frame audioFrame;
static uint32_t lastBio=0,bioSeq=0,firstSeq=0;
static bool haveFirst=false;
static bool micOK=false;
static char row[512];

// snprintf float support varies by embedded libc; dtostrf is not portable to
// all mbed releases. Print through a bounded in-memory Print implementation.
class RowWriter: public Print {
  char* dst; size_t cap,used=0;
public:
  RowWriter(char* p,size_t n):dst(p),cap(n){dst[0]=0;}
  size_t write(uint8_t c) override {if(used+1>=cap)return 0;dst[used++]=char(c);dst[used]=0;return 1;}
  using Print::write;
  void comma(){write(',');}
  void f(float v,int digits=3){if(isfinite(v))print(v,digits);comma();}
  void u(uint32_t v){print(v);comma();}
  void b(bool v){u(v?1:0);}
};
void buildBio(uint32_t now){
  char stamp[24];bool clock=Sensors::stamp(stamp,sizeof(stamp));float t=Sensors::temp();
  // Read ages using current time after I2C; timestamps remain the snapshot start.
  bool a=Sensors::aSeen&&now-Sensors::at<500,g=Sensors::gSeen&&now-Sensors::gt<500,m=Sensors::mSeen&&now-Sensors::mt<500;
  bool p=Optical::fresh(now);
  RowWriter w(row,sizeof(row));w.u(now);w.print(stamp);w.comma();w.b(clock);
  w.f(p?float(Optical::hr):NAN,0);w.f(p?float(Optical::spo2):NAN,0);w.b(p);
  if(p)w.print(now-Optical::lastGood);w.comma();w.f(t,3);w.b(isfinite(t));
  w.f(a?Sensors::ax:NAN,4);w.f(a?Sensors::ay:NAN,4);w.f(a?Sensors::az:NAN,4);
  w.f(g?Sensors::gx:NAN);w.f(g?Sensors::gy:NAN);w.f(g?Sensors::gz:NAN);w.b(a&&g);
  w.f(m?Sensors::mx:NAN);w.f(m?Sensors::my:NAN);w.f(m?Sensors::mz:NAN);w.b(m);
  if(a)w.print(Sensors::steps);w.comma();w.b(a);w.u(stats.frames);w.u(Mic::drops);
  w.f(stats.rms(),2);w.f(stats.samples?float(stats.peak):NAN,0);w.f(stats.zcr(),5);
  w.b(Speaker::active);w.print(Storage::ok?1:0);
  stats=Mic::Stats{};
}
void commands(){
  if(!Serial){mode=0;return;}
  while(Serial.available()){
    char c=Serial.read();
    if(c=='X'){mode=0;continue;}
    if(c=='F'){Storage::finish(millis(),Mic::drops,"serial_stop");continue;}
    if(c=='P'){if(mode!='S' && !(ENABLE_WAV && Storage::active))Speaker::play();continue;}
    if(mode)continue;
    if(c=='S'||c=='M'||c=='B'){
      if(Storage::active){Serial.println("SD_RECORDING_ACTIVE");continue;}
      if((c=='S'||c=='M')&&!micOK){Serial.println("MIC_FAILED");continue;}
      if(!Storage::active)Mic::discardPending();haveFirst=false;bioSeq=0;stats=Mic::Stats{};
      lastBio=millis();Serial.println("START");mode=c;
    }
    if(c=='?'){Serial.print("BrightCue standalone power-on mic=");Serial.print(micOK);Serial.print(" imu=");Serial.print(Sensors::imuOK);Serial.print(" rtc=");Serial.print(Sensors::rtcOK);Serial.print(" sd=");Serial.print(Storage::ok);Serial.print(" finished=");Serial.print(Storage::finished);Serial.print(" failed=");Serial.print(Storage::failed);Serial.print(" file=");Serial.print(Storage::csvName);Serial.print(" reason=");Serial.println(Storage::errorReason);}
  }
}
void setup(){
  Serial.begin(115200);Speaker::begin();Sensors::begin();Storage::begin();Storage::start(millis());micOK=Mic::begin();lastBio=millis();
  if(Storage::active && ENABLE_WAV && !micOK){Storage::fail("mic_init");Storage::finish(lastBio,Mic::drops,"mic_init");}
}
void loop(){
  static uint32_t previousLoop=0;
  if(Storage::active && previousLoop)Storage::loopGapTime.add(previousLoop);
  previousLoop=micros();
  bool measure=Storage::active;
  Mic::phase=Mic::COMMANDS;uint32_t started=micros();commands();if(measure)Storage::commandTime.add(started);
  Mic::phase=Mic::SPEAKER;started=micros();Speaker::poll(millis());if(measure)Storage::speakerTime.add(started);
  Mic::phase=Mic::SENSORS;started=micros();Sensors::poll(millis());if(measure)Storage::sensorTime.add(started);
  Mic::phase=Mic::IDLE;
  // No time-limit stop: recording follows power, not USB.
  // Drain a bounded number each pass so sensor and prompt polling stay responsive.
  for(unsigned i=0;i<8&&Mic::pop(audioFrame);i++){
    Mic::phase=Mic::AUDIO_STATS;started=micros();stats.add(audioFrame);if(Storage::active)Storage::statsTime.add(started);
    Mic::phase=Mic::AUDIO_STORAGE;Storage::audio(audioFrame.pcm,audioFrame.seq,audioFrame.ms);
    Mic::phase=Mic::USB_AUDIO;
    if(mode=='S'||mode=='M'){
      if(!haveFirst){firstSeq=audioFrame.seq;haveFirst=true;}
      if(!sendPacket("PCM1",audioFrame.seq-firstSeq,audioFrame.ms,audioFrame.pcm,sizeof(audioFrame.pcm)))mode=0;
    }
    Mic::phase=Mic::SPEAKER;started=micros();Speaker::poll(millis());if(Storage::active)Storage::speakerTime.add(started);
    Mic::phase=Mic::IDLE;
  }
  uint32_t now=millis();
  if(now-lastBio>=BIO_INTERVAL_MS){lastBio=now;memset(row,0,sizeof(row));Mic::phase=Mic::BIO_BUILD;started=micros();buildBio(now);if(Storage::active)Storage::bioTime.add(started);
    Mic::phase=Mic::USB_BIO;
    if(mode=='M'||mode=='B')if(!sendPacket("BIO1",bioSeq++,now,row,sizeof(row)))mode=0;
    Mic::phase=Mic::CSV_STORAGE;if(!Speaker::active)Storage::append(row, now);
    Mic::phase=Mic::IDLE;
  }
  // Rotate at a segment boundary without restarting PDM or resetting uptime.
  // Queued microphone frames remain in the ring during file close/open.
  if(Storage::segmentFull()){
    Storage::finish(millis(),Mic::drops,"segment_rollover");
    if(!Storage::failed){
      Storage::begin();Storage::start(millis());
      if(Storage::active && !Storage::ok)Storage::finish(millis(),Mic::drops,"storage_fault");
    }
  }
  // On SD errors or missing microphone frames, close files rather than silently
  // producing a discontinuous WAV with misleading timestamps.
  if(Storage::active && !Storage::ok)
    Storage::finish(millis(),Mic::drops,"storage_fault");
}
