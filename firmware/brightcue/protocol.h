#pragma once
#include <Arduino.h>
#include <string.h>
inline uint32_t crc32Bytes(const void* data, size_t size) {
  uint32_t crc=0xffffffffu; auto p=static_cast<const uint8_t*>(data);
  while(size--) { crc^=*p++; for(int i=0;i<8;i++) crc=(crc>>1)^((crc&1)?0xedb88320u:0); }
  return ~crc;
}
struct PacketHeader { char magic[4]; uint32_t seq, ms, crc; };
static_assert(sizeof(PacketHeader)==16,"Unexpected USB header size");
inline bool sendPacket(const char* magic,uint32_t seq,uint32_t ms,const void* payload,size_t size) {
  if(!Serial) return false;
  PacketHeader h{}; memcpy(h.magic,magic,4); h.seq=seq; h.ms=ms; h.crc=crc32Bytes(payload,size);
  return Serial.write(reinterpret_cast<const uint8_t*>(&h),sizeof(h))==sizeof(h) &&
         Serial.write(static_cast<const uint8_t*>(payload),size)==size;
}
