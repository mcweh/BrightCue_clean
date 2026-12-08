#pragma once
#include <Arduino.h>
// Nano 33 BLE Sense Rev2, 3.3 V logic. Only change after checking wiring.
constexpr uint8_t MIC_CLK=4, MIC_DATA=5;
constexpr uint8_t SPK_BCLK=7, SPK_LRCLK=8, SPK_DATA=9;
constexpr uint8_t SD_CS_PIN=10;
constexpr uint8_t TEMP_ADDR=0x48, RTC_ADDR=0x68;
constexpr bool TEMP_IS_TMP117=false; // AM-057 assumed MAX30205; verify marking
constexpr bool ENABLE_SD=true;
// Opt-in raw recording for controlled, consented bench tests.
constexpr bool ENABLE_WAV=true;
// 1-hour segments; each boot starts a new numbered file set.
// No elapsed-time stop. Keep each WAV well below RIFF/FAT32 limits.
constexpr uint32_t SEGMENT_PCM_BYTES=115200000UL;
constexpr uint32_t SD_CHECKPOINT_MS=15000UL; // shorter than bench diagnostic; validate on hardware
constexpr bool ENABLE_MIC=true, ENABLE_SPEAKER=true, ENABLE_PPG=true;
constexpr uint32_t SAMPLE_RATE=16000, FRAME_SAMPLES=512, BIO_INTERVAL_MS=1000;
constexpr float STEP_THRESHOLD_G=0.15f;
constexpr uint8_t STEP_CONSECUTIVE=5;
constexpr uint32_t STEP_REFRACTORY_MS=300;
constexpr char BIO_HEADER[]="uptime_ms,rtc_utc,rtc_valid,hr_bpm,spo2_pct,ppg_valid,ppg_age_ms,temp_c,temp_valid,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,imu_valid,mx_ut,my_ut,mz_ut,mag_valid,steps,step_valid,mic_frames,mic_drops,rms,peak,zcr,prompt_active,sd_ok";
