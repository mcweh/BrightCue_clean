#pragma once
#include "config.h"
#include "prompt_audio.h"
#include <nrf.h>
namespace Speaker {
constexpr unsigned BLOCK=512;
alignas(4) static uint32_t buffer[2][BLOCK];
static bool active=false,stopping=false;
static unsigned pos=0,which=0,queued=0;
static uint32_t stopAt=0;
constexpr unsigned AUDIO_BLOCKS=(PROMPT_SAMPLES+BLOCK-1)/BLOCK;
inline void fill(unsigned b){for(unsigned i=0;i<BLOCK;i++){uint16_t s=pos<PROMPT_SAMPLES?uint16_t(PROMPT_PCM[pos++]):0;buffer[b][i]=uint32_t(s)|(uint32_t(s)<<16);}}
inline void quiet(){pinMode(SPK_BCLK,OUTPUT);digitalWrite(SPK_BCLK,LOW);pinMode(SPK_LRCLK,OUTPUT);digitalWrite(SPK_LRCLK,LOW);pinMode(SPK_DATA,OUTPUT);digitalWrite(SPK_DATA,LOW);}
inline void begin(){if(ENABLE_SPEAKER)quiet();}
inline void play(){if(!ENABLE_SPEAKER||active)return;
  pos=0;which=0;queued=1;stopping=false;fill(0);
  NRF_I2S->ENABLE=0;NRF_I2S->INTENCLR=0xffffffffu;
  NRF_I2S->PSEL.SCK=uint32_t(digitalPinToPinName(SPK_BCLK));
  NRF_I2S->PSEL.LRCK=uint32_t(digitalPinToPinName(SPK_LRCLK));
  NRF_I2S->PSEL.SDOUT=uint32_t(digitalPinToPinName(SPK_DATA));
  NRF_I2S->PSEL.MCK=0xffffffffu;NRF_I2S->PSEL.SDIN=0xffffffffu;
  NRF_I2S->CONFIG.MODE=I2S_CONFIG_MODE_MODE_Master;
  NRF_I2S->CONFIG.RXEN=0;NRF_I2S->CONFIG.TXEN=1;NRF_I2S->CONFIG.MCKEN=1;
  NRF_I2S->CONFIG.MCKFREQ=I2S_CONFIG_MCKFREQ_MCKFREQ_32MDIV31;
  NRF_I2S->CONFIG.RATIO=I2S_CONFIG_RATIO_RATIO_64X;
  NRF_I2S->CONFIG.SWIDTH=I2S_CONFIG_SWIDTH_SWIDTH_16Bit;
  NRF_I2S->CONFIG.ALIGN=I2S_CONFIG_ALIGN_ALIGN_Left;
  NRF_I2S->CONFIG.FORMAT=I2S_CONFIG_FORMAT_FORMAT_I2S;
  NRF_I2S->CONFIG.CHANNELS=I2S_CONFIG_CHANNELS_CHANNELS_Stereo;
  NRF_I2S->TXD.PTR=uint32_t(buffer[0]);NRF_I2S->RXTXD.MAXCNT=BLOCK;
  NRF_I2S->EVENTS_TXPTRUPD=0;NRF_I2S->EVENTS_STOPPED=0;
  active=true;NRF_I2S->ENABLE=1;NRF_I2S->TASKS_START=1;
}
inline void poll(uint32_t now){if(!active)return;
  if(stopping){if(NRF_I2S->EVENTS_STOPPED||now-stopAt>=100){NRF_I2S->ENABLE=0;quiet();active=false;stopping=false;}return;}
  if(NRF_I2S->EVENTS_TXPTRUPD){NRF_I2S->EVENTS_TXPTRUPD=0;
    if(queued>=AUDIO_BLOCKS+2){NRF_I2S->TASKS_STOP=1;stopping=true;stopAt=now;return;}
    which^=1;fill(which);NRF_I2S->TXD.PTR=uint32_t(buffer[which]);++queued;
  }
}
}
