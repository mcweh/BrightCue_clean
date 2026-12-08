#pragma once
#include "config.h"
#include <nrf.h>
#include <string.h>
#include <math.h>
// External PDM: dedicated EasyDMA double buffer, IRQ copies into bounded ring.
// Do not include the Arduino PDM library simultaneously; it owns this peripheral.
namespace Mic {
constexpr unsigned N=64; // 63 usable frames, ~2.016 s of backlog
struct Frame { uint32_t seq, ms; int16_t pcm[FRAME_SAMPLES]; };
alignas(4) static int16_t dma[2][FRAME_SAMPLES];
static Frame ring[N];
static volatile unsigned head=0,tail=0,startedIndex=0,endedIndex=0;
static volatile uint32_t sequence=0,drops=0;
static volatile unsigned warmup=3;
static bool running=false;
// Diagnostic only: phase set by main loop, sampled by the ISR on first drop.
enum Phase : uint8_t { IDLE, COMMANDS, SPEAKER, SENSORS, AUDIO_STATS, AUDIO_STORAGE, USB_AUDIO, BIO_BUILD, USB_BIO, CSV_STORAGE, FINALIZE };
static volatile uint8_t phase=IDLE, firstDropPhase=IDLE;
static volatile uint32_t firstDropMs=0;
static volatile unsigned maxPending=0;
static void irq() {
  // END belongs to the oldest buffer; STARTED requests the following buffer.
  if(NRF_PDM->EVENTS_END) {
    NRF_PDM->EVENTS_END=0;
    unsigned completed=endedIndex; endedIndex^=1;
    uint32_t now=millis();
    // Timestamp captured at DMA completion (not at USB send time).
    if(warmup) --warmup;
    else {
      unsigned h=head, n=(h+1)%N; uint32_t s=sequence++;
      if(n==tail) { if(!drops){firstDropMs=now;firstDropPhase=phase;} ++drops; }
      else { ring[h].seq=s; ring[h].ms=now; memcpy(ring[h].pcm,dma[completed],sizeof(dma[0])); __DMB(); head=n; unsigned depth=(n+N-tail)%N; if(depth>maxPending)maxPending=depth; }
    }
  }
  if(NRF_PDM->EVENTS_STARTED) {
    NRF_PDM->EVENTS_STARTED=0;
    startedIndex^=1;
    NRF_PDM->SAMPLE.PTR=uint32_t(dma[startedIndex]);
    NRF_PDM->SAMPLE.MAXCNT=FRAME_SAMPLES;
  }
  if(NRF_PDM->EVENTS_STOPPED) NRF_PDM->EVENTS_STOPPED=0;
  __DSB();
}
inline bool begin() {
  if(!ENABLE_MIC) return false;
  pinMode(MIC_CLK,OUTPUT); digitalWrite(MIC_CLK,LOW); pinMode(MIC_DATA,INPUT);
  NRF_CLOCK->EVENTS_HFCLKSTARTED=0; NRF_CLOCK->TASKS_HFCLKSTART=1;
  uint32_t t=millis();
  while(!(NRF_CLOCK->HFCLKSTAT & CLOCK_HFCLKSTAT_STATE_Msk) && millis()-t<100) {}
  if(!(NRF_CLOCK->HFCLKSTAT & CLOCK_HFCLKSTAT_STATE_Msk)) return false;
  NRF_PDM->ENABLE=0; NRF_PDM->INTENCLR=0xffffffffu;
  NRF_PDM->PSEL.CLK=uint32_t(digitalPinToPinName(MIC_CLK));
  NRF_PDM->PSEL.DIN=uint32_t(digitalPinToPinName(MIC_DATA));
  NRF_PDM->MODE=3; // mono, left falling edge, as in prior external mic test
  NRF_PDM->PDMCLKCTRL=0x0A000000UL; NRF_PDM->RATIO=1; // 1.28 MHz / 80
  NRF_PDM->GAINL=0x28; NRF_PDM->GAINR=0x28;
  NRF_PDM->EVENTS_STARTED=0; NRF_PDM->EVENTS_END=0; NRF_PDM->EVENTS_STOPPED=0;
  NRF_PDM->SAMPLE.PTR=uint32_t(dma[0]); NRF_PDM->SAMPLE.MAXCNT=FRAME_SAMPLES;
  NVIC_DisableIRQ(PDM_IRQn); NVIC_ClearPendingIRQ(PDM_IRQn);
  NVIC_SetVector(PDM_IRQn,uint32_t(&irq)); NVIC_SetPriority(PDM_IRQn,7);
  NRF_PDM->INTENSET=PDM_INTENSET_STARTED_Msk|PDM_INTENSET_END_Msk|PDM_INTENSET_STOPPED_Msk;
  NVIC_EnableIRQ(PDM_IRQn); NRF_PDM->ENABLE=1; NRF_PDM->TASKS_START=1;
  running=true; return true;
}
inline bool pop(Frame& frame) {
  unsigned t=tail; if(t==head) return false;
  __DMB(); frame=ring[t]; __DMB(); tail=(t+1)%N; return true;
}
inline void discardPending() { if(!running)return; NVIC_DisableIRQ(PDM_IRQn); tail=head; NVIC_EnableIRQ(PDM_IRQn); }
struct Stats {
    uint32_t frames = 0;
    uint32_t samples = 0;
    uint32_t crossings = 0;
    uint32_t peak = 0;
    uint64_t squares = 0;

    void add(const Frame& f) {
        ++frames;
        samples += FRAME_SAMPLES;

        for (unsigned i = 0; i < FRAME_SAMPLES; ++i) {
            int32_t x = f.pcm[i];
            uint32_t a = x < 0 ? -x : x;

            if (a > peak)
                peak = a;

            squares += uint32_t(x * x);

            if (i && ((x < 0) != (f.pcm[i-1] < 0)))
                ++crossings;
        }
    }

    float rms() const {
        return samples
            ? sqrtf(float(squares) / float(samples))
            : NAN;
    }

    float zcr() const {
        return frames
            ? float(crossings) /
              (frames * (FRAME_SAMPLES - 1))
            : NAN;
    }
};
}
