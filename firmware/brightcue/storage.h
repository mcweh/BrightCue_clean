#pragma once
#include "config.h"
#include "microphone.h"
#include <SPI.h>
#include <SD.h>
#include <string.h>
#include <stdio.h>

namespace Storage {
static bool ok=false, active=false, finished=false, failed=false;
static File csv, wav;
static char csvName[13], wavName[13], metaName[13];
static const char* errorReason="none";
static uint32_t sessionStart=0, lastFlush=0, dataBytes=0, csvRows=0;
static uint32_t firstSeq=0, firstEndMs=0, lastSeq=0, lastEndMs=0;
static bool haveAudio=false;
constexpr size_t FRAME_BYTES=FRAME_SAMPLES*sizeof(int16_t);
static_assert(FRAME_BYTES==1024, "Review WAV buffering if frame size changes");
static uint8_t audioBuffer[4096];
static size_t used=0;
struct Timing {
  uint32_t count=0, maxUs=0, maxAtMs=0;
  uint64_t totalUs=0;
  void add(uint32_t start) {
    uint32_t elapsed=micros()-start; ++count; totalUs+=elapsed;
    if(elapsed>maxUs){maxUs=elapsed;maxAtMs=millis();}
  }
};
static Timing writeTime, csvTime, checkpointTime, sensorTime, bioTime, speakerTime, statsTime, commandTime, loopGapTime;
inline void printTiming(File& f,const char* label,const Timing& t){
  f.print(label);f.print("_count=");f.println(t.count);
  f.print(label);f.print("_max_us=");f.println(t.maxUs);
  f.print(label);f.print("_max_at_ms=");f.println(t.maxAtMs);
  f.print(label);f.print("_mean_us=");f.println(t.count?uint32_t(t.totalUs/t.count):0);
}
inline const char* phaseName(uint8_t p){
  switch(p){
    case Mic::COMMANDS:return "commands";case Mic::SPEAKER:return "speaker";
    case Mic::SENSORS:return "sensor_poll";case Mic::AUDIO_STATS:return "audio_stats";
    case Mic::AUDIO_STORAGE:return "audio_storage";case Mic::USB_AUDIO:return "usb_audio";
    case Mic::BIO_BUILD:return "bio_build";case Mic::USB_BIO:return "usb_bio";
    case Mic::CSV_STORAGE:return "csv_storage";case Mic::FINALIZE:return "finalize";
    default:return "idle";
  }
}

inline void fail(const char* reason) {
  if(!failed) errorReason=reason;
  failed=true; ok=false;
}
inline void put16(uint8_t* p,uint16_t v){p[0]=v;p[1]=v>>8;}
inline void put32(uint8_t* p,uint32_t v){for(unsigned i=0;i<4;++i)p[i]=v>>(8*i);}
inline bool header(uint32_t bytes) {
  uint8_t h[44]={};
  memcpy(h,"RIFF",4);put32(h+4,36+bytes);memcpy(h+8,"WAVEfmt ",8);
  put32(h+16,16);put16(h+20,1);put16(h+22,1);put32(h+24,SAMPLE_RATE);
  put32(h+28,SAMPLE_RATE*2);put16(h+32,2);put16(h+34,16);
  memcpy(h+36,"data",4);put32(h+40,bytes);
  // WAV is opened without O_APPEND; rewriting the first 44 bytes is required.
  return wav.seek(0) && wav.write(h,sizeof(h))==sizeof(h) &&
         !wav.getWriteError() && wav.seek(44+bytes);
}
inline void begin() {
  // Reinitialize per-segment state without restarting the running microphone.
  ok=active=finished=failed=false; errorReason="none";
  sessionStart=lastFlush=dataBytes=csvRows=0;
  firstSeq=firstEndMs=lastSeq=lastEndMs=0; haveAudio=false; used=0;
  writeTime=csvTime=checkpointTime=sensorTime=bioTime=speakerTime=statsTime=commandTime=loopGapTime=Timing{};
  pinMode(SD_CS_PIN,OUTPUT);digitalWrite(SD_CS_PIN,HIGH);
  if(!ENABLE_SD)return;
  static bool mounted=false;
  if(!mounted){if(!SD.begin(SD_CS_PIN)){fail("sd_init");return;}mounted=true;}
  bool found=false;
  static unsigned nextNumber=1;
  for(unsigned n=nextNumber;n<=9999;++n){
    snprintf(csvName,sizeof(csvName),"S%04u.CSV",n);
    snprintf(wavName,sizeof(wavName),"S%04u.WAV",n);
    snprintf(metaName,sizeof(metaName),"S%04u.TXT",n);
    if(!SD.exists(csvName)&&!SD.exists(wavName)&&!SD.exists(metaName)){found=true;nextNumber=n+1;break;}
  }
  if(!found){fail("session_names_exhausted");return;}
  csv=SD.open(csvName,FILE_WRITE);
  if(!csv){fail("csv_open");return;}
  if(csv.println(BIO_HEADER)!=strlen(BIO_HEADER)+2 || csv.getWriteError()){
    fail("csv_header");csv.close();return;
  }
  csv.flush();
  if(csv.getWriteError()){fail("csv_header_flush");csv.close();return;}
  if(ENABLE_WAV){
    // Arduino SD FILE_WRITE includes O_APPEND; do not use it for WAV.
    wav=SD.open(wavName,O_READ|O_WRITE|O_CREAT);
    if(!wav || !header(0)){
      fail("wav_open_or_header");if(wav)wav.close();csv.close();return;
    }
    wav.flush();
    if(wav.getWriteError()){fail("wav_header_flush");wav.close();csv.close();return;}
  }
  active=true;ok=true;
}
inline bool closeMeta(File& meta){
  meta.flush(); bool good=!meta.getWriteError(); meta.close(); return good;
}
inline void start(uint32_t now){
  if(!active)return;
  sessionStart=now;lastFlush=now;
  File meta=SD.open(metaName,FILE_WRITE);
  if(!meta){fail("metadata_start_open");return;}
  meta.print("session=");meta.println(csvName);
  meta.println("status=recording");
  meta.print("session_start_uptime_ms=");meta.println(sessionStart);
  meta.print("wav_enabled=");meta.println(ENABLE_WAV?1:0);
  meta.print("sample_rate_hz=");meta.println(SAMPLE_RATE);
  meta.print("frame_samples=");meta.println(FRAME_SAMPLES);
  if(!closeMeta(meta))fail("metadata_start_write");
}
inline bool anchor(uint32_t seq,uint32_t endMs){
  File meta=SD.open(metaName,FILE_WRITE);
  if(!meta)return false;
  meta.print("first_frame_seq=");meta.println(seq);
  meta.print("first_frame_end_uptime_ms=");meta.println(endMs);
  return closeMeta(meta);
}
inline bool saveCheckpoint(){
  File meta=SD.open(metaName,FILE_WRITE);
  if(!meta)return false;
  // A complete line is a commit marker, written AFTER WAV and CSV flushes.
  meta.print("checkpoint=");meta.print(dataBytes);meta.print(',');
  meta.print(csvRows);meta.print(',');meta.print(lastEndMs);meta.print(',');meta.println(lastSeq);
  return closeMeta(meta);
}
inline bool segmentFull(){return active && ok && ENABLE_WAV && dataBytes+used>=SEGMENT_PCM_BYTES;}
inline bool drainAudio(){
  if(!used)return true;
  size_t requested=used;
  uint32_t started=micros();
  size_t written=wav.write(audioBuffer,requested);
  writeTime.add(started);
  used=0; // do not retry a partial write and duplicate samples
  if(written<=requested)dataBytes+=written;
  if(written!=requested || wav.getWriteError()){fail("wav_write");return false;}
  return true;
}
inline void audio(const int16_t* pcm,uint32_t seq,uint32_t endMs){
  if(!ok||!ENABLE_WAV)return;
  if(haveAudio && seq!=lastSeq+1){fail("audio_sequence_gap");return;}
  if(!haveAudio){firstSeq=seq;firstEndMs=endMs;haveAudio=true;
    if(!anchor(seq,endMs)){fail("metadata_anchor");return;}
  }
  lastSeq=seq;lastEndMs=endMs;
  memcpy(audioBuffer+used,pcm,FRAME_BYTES);used+=FRAME_BYTES;
  if(used==sizeof(audioBuffer))drainAudio();
}
inline void append(const char* row,uint32_t now){
  if(!ok)return;
  uint32_t started=micros();
  size_t written=csv.println(row);csvTime.add(started);
  if(written!=strlen(row)+2 || csv.getWriteError()){fail("csv_write");return;}
  ++csvRows;
  if(now-lastFlush>=(checkpointTime.count?SD_CHECKPOINT_MS:5000UL)){
    uint32_t checkpointStarted=micros();
    if(ENABLE_WAV && (!drainAudio() || !header(dataBytes))){checkpointTime.add(checkpointStarted);fail("wav_checkpoint");return;}
    if(ENABLE_WAV)wav.flush();
    csv.flush();
    if(csv.getWriteError() || (ENABLE_WAV && wav.getWriteError()))fail("checkpoint_flush");
    else if(!saveCheckpoint())fail("metadata_checkpoint");
    lastFlush=millis();checkpointTime.add(checkpointStarted);
  }
}
inline void finish(uint32_t now,uint32_t micDrops,const char* reason){
  if(!active)return;
  ok=false;active=false;
  // Snapshot before finalization, which may itself stall the microphone.
  const Timing sessionWrites=writeTime;
  const uint32_t dropMs=Mic::firstDropMs;
  const unsigned pending=Mic::maxPending;
  const uint8_t dropPhase=Mic::firstDropPhase;
  Mic::phase=Mic::FINALIZE;
  if(ENABLE_WAV){
    // A discontinuity invalidates the session. Still save the contiguous prefix
    // that was already buffered, unless a previous write failed.
    if(!failed || !strcmp(errorReason,"audio_sequence_gap"))drainAudio();
    if(!haveAudio || !dataBytes)fail("no_audio");
    if(dataBytes%FRAME_BYTES)fail("partial_audio_frame");
    if(micDrops)fail("mic_drops");
    if(wav){
      if(!header(dataBytes & ~1UL))fail("wav_final_header");
      wav.flush();if(wav.getWriteError())fail("wav_final_flush");wav.close();
    }else fail("wav_not_open");
  }
  if(csv){csv.flush();if(csv.getWriteError())fail("csv_final_flush");csv.close();}
  else fail("csv_not_open");
  // Append final status. Only end_of_metadata=1 confirms normal finalization.
  File meta=SD.open(metaName,FILE_WRITE);
  if(meta){
    meta.print("session=");meta.println(csvName);
    meta.print("status=");meta.println(failed?"failed":"complete");
    meta.print("stop_reason=");meta.println(failed?errorReason:reason);
    meta.print("session_start_uptime_ms=");meta.println(sessionStart);
    meta.print("session_stop_uptime_ms=");meta.println(now);
    meta.print("csv_rows=");meta.println(csvRows);
    meta.print("wav_enabled=");meta.println(ENABLE_WAV?1:0);
    meta.print("sample_rate_hz=");meta.println(SAMPLE_RATE);
    meta.print("frame_samples=");meta.println(FRAME_SAMPLES);
    meta.print("first_frame_seq=");meta.println(firstSeq);
    meta.print("first_frame_end_uptime_ms=");meta.println(firstEndMs);
    meta.print("last_accepted_frame_end_uptime_ms=");meta.println(lastEndMs);
    meta.print("pcm_bytes_written=");meta.println(dataBytes);
    meta.print("audio_frames_written=");meta.println(dataBytes/FRAME_BYTES);
    meta.print("mic_drops_at_stop=");meta.println(micDrops);
    meta.print("ring_capacity_frames=");meta.println(Mic::N-1);
    meta.print("ring_peak_frames=");meta.println(pending);
    meta.print("first_drop_uptime_ms=");meta.println(dropMs);
    meta.print("first_drop_phase=");meta.println(micDrops?phaseName(dropPhase):"none");
    printTiming(meta,"wav_write",sessionWrites);
    printTiming(meta,"csv_write",csvTime);
    printTiming(meta,"checkpoint",checkpointTime);
    printTiming(meta,"sensor_poll",sensorTime);
    printTiming(meta,"bio_build",bioTime);
    printTiming(meta,"speaker_poll",speakerTime);
    printTiming(meta,"audio_stats",statsTime);
    printTiming(meta,"commands",commandTime);
    printTiming(meta,"loop_gap",loopGapTime);
    meta.println("end_of_metadata=1");
    meta.flush();if(meta.getWriteError())fail("metadata_write");meta.close();
  }else fail("metadata_open");
  finished=true;
}
}
