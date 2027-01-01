// Packed (clustered) convolution weights: format and unpacking. Written by scripts/pack_weights.py.
//
// A clustered layer has at most 2^bits different int8 values per output channel, so each weight is stored as an
// index of `bits` bits into a small table of int8 values. The table is per channel because the INT8 models are
// quantized per channel: one shared float centroid is a different int8 value in every channel.
//
// Content of the weight buffer of a packed tensor (the tensor keeps its original shape and type):
//   byte 0      format version (1)
//   byte 1      bits per weight, 1..7
//   bytes 2-3   number of output channels C (little-endian)
//   C tables    of 2^bits int8 values
//   C rows      of ceil(N * bits / 8) bytes, N = weights per channel; indices are packed from the lowest bit up
// The model lists the packed tensors in its metadata entry "PACKED_WEIGHTS" (int32 tensor indices).
#pragma once
#include <cstdint>

namespace packed {

constexpr int kVersion = 1;
constexpr int kHeaderBytes = 4;
constexpr const char* kMetadataName = "PACKED_WEIGHTS";

constexpr int row_bytes(int per_channel, int bits) { return (per_channel * bits + 7) / 8; }

// src points behind the header. constexpr so that the packing script's output can be checked at compile time.
constexpr void unpack(const uint8_t* src, int bits, int channels, int per_channel, int8_t* dst) {
  const int entries = 1 << bits;
  const uint8_t* table = src;
  const uint8_t* row = src + channels * entries;
  const int bytes = row_bytes(per_channel, bits);
  for (int c = 0; c < channels; c++, table += entries, row += bytes) {
    const uint8_t* p = row;
    int n = per_channel;
    if (bits == 4) {
      for (; n >= 2; n -= 2, dst += 2) {
        const uint32_t v = *p++;
        dst[0] = static_cast<int8_t>(table[v & 15]);
        dst[1] = static_cast<int8_t>(table[v >> 4]);
      }
    } else if (bits == 3) {
      for (; n >= 8; n -= 8, dst += 8, p += 3) {
        const uint32_t v = p[0] | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
        dst[0] = static_cast<int8_t>(table[v & 7]);
        dst[1] = static_cast<int8_t>(table[(v >> 3) & 7]);
        dst[2] = static_cast<int8_t>(table[(v >> 6) & 7]);
        dst[3] = static_cast<int8_t>(table[(v >> 9) & 7]);
        dst[4] = static_cast<int8_t>(table[(v >> 12) & 7]);
        dst[5] = static_cast<int8_t>(table[(v >> 15) & 7]);
        dst[6] = static_cast<int8_t>(table[(v >> 18) & 7]);
        dst[7] = static_cast<int8_t>(table[v >> 21]);
      }
    }
    uint32_t acc = 0;                       // other widths, and the rest of a row
    int have = 0;
    for (; n > 0; n--) {
      if (have < bits) { acc |= static_cast<uint32_t>(*p++) << have; have += 8; }
      *dst++ = static_cast<int8_t>(table[acc & (entries - 1)]);
      acc >>= bits;
      have -= bits;
    }
  }
}

}  // namespace packed
