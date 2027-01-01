// vww_bench: runs an INT8 or FP32 .tflite model with TensorFlow Lite Micro on the ESP32-S3 and measures it.
//
// The model is not compiled into the firmware: it lives in the "model" flash partition (written by the laptop
// with esptool, see scripts/mcu_run.py) behind a 64-byte header, and is memory-mapped from flash. So one firmware
// build serves every model. Three builds exist: ESP-NN kernels on (default), off (TFLM reference kernels), and
// "packed": ESP-NN plus CONV_2D with packed (clustered) weights (CONFIG_VWW_PACKED_WEIGHTS, packed_conv.h).
//
// Protocol on UART0 (USB-UART bridge, CONFIG_ESP_CONSOLE_UART_BAUDRATE). Commands are text lines; replies are
// lines starting with '@' (anything else on the line, e.g. boot or TFLM log text, is to be ignored by the host).
//   PING                     -> @PONG
//   INFO                     -> @INFO {json}
//   INIT auto|internal|psram -> rebuilds the interpreter with the arena in that memory -> @INFO {json} | @ERR ...
//   RUN <npixels> <crc32>    followed by <npixels> raw uint8 pixels (H*W*C, as a camera would deliver them)
//                            -> @OUT <rx_us> <pre_us> <invoke_us> <post_us> <pred> <prob_ppm> <out0> <out1> ...
//                            rx  = receiving the image over UART + CRC check (data loading)
//                            pre = uint8 -> input tensor: INT8 model: quantization (256-entry table, round half
//                                  away from 0); FP32 model: the pixel value as float32 (the models scale inside)
//                            invoke = pure inference;  post = dequantize outputs (INT8), softmax, argmax (ties ->
//                            higher class index); prob_ppm = softmax probability of <pred> * 1e6.
//                            <out i> = raw output values: integers (INT8 model) or floats %.9g (FP32). | @ERR ...
//   BENCH <n>                -> one warm-up Invoke, then n timed Invokes on the current input tensor
//                            -> @BENCH <n> <mean_us> <min_us> <max_us> <std_us>
//   PROFILE <n>              -> per-operator times: the interpreter is rebuilt on the same arena with a profiler,
//                            one warm-up Invoke, then n Invokes; one line per operator (graph order)
//                            -> @OP <index> <op name> <mean_us>   ...   then @PROF <n> <ops> <sum_of_ops_us>
//                            <invoke_mean_us>; afterwards the interpreter is rebuilt without the profiler, so
//                            BENCH / RUN timings are not affected (the profiler itself costs ~1 us per operator).
//   RESET                    -> restarts the chip
// After boot: @READY {json} (same content as INFO).
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>

#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_rom_crc.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#ifdef CONFIG_VWW_PACKED_WEIGHTS
#include "packed_conv.h"
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {

constexpr const char* kFirmware = "vww_bench 6";   // 3: FP32 models; 4: PROFILE; 5: whole-application memory in INFO;
                                                   // 6: packed-weights build
constexpr uart_port_t kUart = UART_NUM_0;
constexpr uint32_t kMagic = 0x4D575756;            // "VWWM" (little-endian)
constexpr size_t kInternalReserve = 24 * 1024;     // internal RAM left free when the arena goes there
constexpr size_t kPsramArenaMax = 7 * 1024 * 1024;

#ifdef CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN
constexpr bool kEspNn = true;
#else
constexpr bool kEspNn = false;
#endif

struct ModelHeader {      // written by scripts/mcu_run.py; the .tflite follows at offset 64 (16-byte aligned)
  uint32_t magic;
  uint32_t version;
  uint32_t size;          // .tflite size in bytes
  uint32_t crc32;         // zlib CRC-32 of the .tflite
  char name[48];
};
static_assert(sizeof(ModelHeader) == 64, "header must be 64 bytes");

ModelHeader g_hdr = {};
const uint8_t* g_model_data = nullptr;
bool g_model_crc_ok = false;
char g_model_err[64] = "";

using Resolver = tflite::MicroMutableOpResolver<28>;
alignas(Resolver) uint8_t g_resolver_mem[sizeof(Resolver)];
Resolver* g_resolver = nullptr;
alignas(tflite::MicroInterpreter) uint8_t g_interp_mem[sizeof(tflite::MicroInterpreter)];
tflite::MicroInterpreter* g_interp = nullptr;
uint8_t* g_arena = nullptr;
size_t g_arena_size = 0;
const char* g_arena_loc = "none";
int8_t g_lut[256];        // uint8 pixel -> quantized input value (built after AllocateTensors; INT8 models)

char g_buf[1536];

// Per-operator timer for PROFILE: TFLM opens one event per operator during Invoke (tag = operator name).
class OpTimer : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMaxOps = 256;
  void Clear() { ops_ = 0; next_ = 0; for (int i = 0; i < kMaxOps; i++) sum_us_[i] = 0; }
  void StartInvoke() { next_ = 0; }
  uint32_t BeginEvent(const char* tag) override {
    int i = next_++;
    if (i < kMaxOps) { tag_[i] = tag; t0_[i] = esp_timer_get_time(); }
    return static_cast<uint32_t>(i);
  }
  void EndEvent(uint32_t h) override {
    if (h >= kMaxOps) return;
    sum_us_[h] += static_cast<double>(esp_timer_get_time() - t0_[h]);
    if (static_cast<int>(h) + 1 > ops_) ops_ = static_cast<int>(h) + 1;
  }
  int ops() const { return ops_; }
  const char* tag(int i) const { return tag_[i]; }
  double sum_us(int i) const { return sum_us_[i]; }

 private:
  const char* tag_[kMaxOps] = {};
  int64_t t0_[kMaxOps] = {};
  double sum_us_[kMaxOps] = {};
  int ops_ = 0, next_ = 0;
};
OpTimer g_prof;

void reply(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(g_buf, sizeof(g_buf) - 1, fmt, ap);
  va_end(ap);
  if (n < 0) return;
  if (n > static_cast<int>(sizeof(g_buf)) - 2) n = sizeof(g_buf) - 2;
  g_buf[n++] = '\n';
  uart_write_bytes(kUart, g_buf, n);
  uart_wait_tx_done(kUart, pdMS_TO_TICKS(1000));
}

void register_ops(Resolver& r) {
  // Every builtin operator our models may use (conv nets with pooling/GAP heads, residual adds, activations).
#ifdef CONFIG_VWW_PACKED_WEIGHTS
  r.AddConv2D(packed::Register_CONV_2D_PACKED());
#else
  r.AddConv2D();
#endif
  r.AddDepthwiseConv2D();
  r.AddFullyConnected();
  r.AddAdd();
  r.AddMul();
  r.AddSub();
  r.AddMean();
  r.AddMaxPool2D();
  r.AddAveragePool2D();
  r.AddPad();
  r.AddPadV2();
  r.AddReshape();
  r.AddSqueeze();
  r.AddRelu();
  r.AddRelu6();
  r.AddLogistic();
  r.AddSoftmax();
  r.AddHardSwish();
  r.AddConcatenation();
  r.AddQuantize();
  r.AddDequantize();
  r.AddStridedSlice();
  r.AddShape();
  r.AddPack();
  r.AddMaximum();
  r.AddMinimum();
  r.AddReduceMax();
  r.AddLeakyRelu();
}

void load_model() {
  const esp_partition_t* part =
      esp_partition_find_first(ESP_PARTITION_TYPE_DATA, static_cast<esp_partition_subtype_t>(0x40), "model");
  if (!part) { snprintf(g_model_err, sizeof(g_model_err), "no model partition"); return; }
  if (esp_partition_read(part, 0, &g_hdr, sizeof(g_hdr)) != ESP_OK) {
    snprintf(g_model_err, sizeof(g_model_err), "partition read failed"); return;
  }
  g_hdr.name[sizeof(g_hdr.name) - 1] = 0;
  if (g_hdr.magic != kMagic) { snprintf(g_model_err, sizeof(g_model_err), "no model written"); return; }
  if (g_hdr.size == 0 || g_hdr.size > part->size - sizeof(ModelHeader)) {
    snprintf(g_model_err, sizeof(g_model_err), "bad model size"); return;
  }
  const void* base = nullptr;
  esp_partition_mmap_handle_t handle;
  if (esp_partition_mmap(part, 0, sizeof(ModelHeader) + g_hdr.size, ESP_PARTITION_MMAP_DATA, &base, &handle) !=
      ESP_OK) {
    snprintf(g_model_err, sizeof(g_model_err), "mmap failed"); return;
  }
  g_model_data = static_cast<const uint8_t*>(base) + sizeof(ModelHeader);
  g_model_crc_ok = esp_rom_crc32_le(0, g_model_data, g_hdr.size) == g_hdr.crc32;
  if (!g_model_crc_ok) snprintf(g_model_err, sizeof(g_model_err), "model crc mismatch");
}

void free_interpreter() {
  if (g_interp) { g_interp->~MicroInterpreter(); g_interp = nullptr; }
  if (g_arena) { heap_caps_free(g_arena); g_arena = nullptr; }
  g_arena_size = 0;
  g_arena_loc = "none";
}

bool try_arena(uint32_t caps, size_t size, const char* loc) {
  g_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, size, caps));
  if (!g_arena) return false;
  g_arena_size = size;
  g_interp = new (g_interp_mem) tflite::MicroInterpreter(tflite::GetModel(g_model_data), *g_resolver, g_arena, size);
  if (g_interp->AllocateTensors() == kTfLiteOk) {
    g_arena_loc = loc;
    const TfLiteTensor* in = g_interp->input(0);
    if (in->type == kTfLiteFloat32) return true;   // FP32 model: no quantization table
    int lo = in->type == kTfLiteUInt8 ? 0 : -128, hi = in->type == kTfLiteUInt8 ? 255 : 127;
    for (int p = 0; p < 256; p++) {       // same rule as src/tflite_utils.input_lut on the PC
      long q = static_cast<long>(std::floor(p / static_cast<double>(in->params.scale) + 0.5)) + in->params.zero_point;
      g_lut[p] = static_cast<int8_t>(q < lo ? lo : (q > hi ? hi : q));
    }
    return true;
  }
  free_interpreter();
  return false;
}

// mode: "auto" (internal RAM if the model fits, otherwise PSRAM), "internal" or "psram".
const char* init_interpreter(const char* mode) {
  free_interpreter();
  if (!g_model_data || !g_model_crc_ok) return g_model_err[0] ? g_model_err : "no model";
  if (tflite::GetModel(g_model_data)->version() != TFLITE_SCHEMA_VERSION) return "schema version mismatch";
#ifdef CONFIG_VWW_PACKED_WEIGHTS
  if (!packed::read_model(tflite::GetModel(g_model_data))) return "bad PACKED_WEIGHTS metadata";
#endif
  bool want_int = strcmp(mode, "psram") != 0, want_ps = strcmp(mode, "internal") != 0;
  if (want_int) {
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (largest > kInternalReserve + 1024 && try_arena(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT,
                                                       largest - kInternalReserve, "internal"))
      return nullptr;
  }
  if (want_ps) {
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    size_t size = largest > kPsramArenaMax ? kPsramArenaMax : largest;
    if (size > 1024 && try_arena(MALLOC_CAP_SPIRAM, size, "psram")) return nullptr;
  }
  return "AllocateTensors failed (arena too small or unsupported op)";
}

const char* type_name(TfLiteType t) {
  switch (t) {
    case kTfLiteInt8: return "int8";
    case kTfLiteUInt8: return "uint8";
    case kTfLiteFloat32: return "float32";
    case kTfLiteInt16: return "int16";
    case kTfLiteInt32: return "int32";
    default: return "other";
  }
}

int tensor_json(char* p, size_t cap, const TfLiteTensor* t) {
  int n = snprintf(p, cap, "{\"shape\":[");
  for (int i = 0; i < t->dims->size; i++) n += snprintf(p + n, cap - n, "%s%d", i ? "," : "", t->dims->data[i]);
  n += snprintf(p + n, cap - n, "],\"type\":\"%s\",\"bytes\":%u,\"scale\":%.9g,\"zero_point\":%d}",
                type_name(t->type), static_cast<unsigned>(t->bytes), static_cast<double>(t->params.scale),
                static_cast<int>(t->params.zero_point));
  return n;
}

void send_info(const char* tag) {
  static char js[1400];
  size_t cap = sizeof(js);
  int n = snprintf(js, cap,
                   "{\"firmware\":\"%s\",\"idf\":\"%s\",\"esp_nn\":%s,\"cpu_mhz\":%d,\"model\":\"%s\","
                   "\"model_bytes\":%u,\"model_crc32\":%" PRIu32 ",\"model_ok\":%s,\"model_error\":\"%s\","
                   "\"arena_loc\":\"%s\",\"arena_size\":%u,\"arena_used_bytes\":%u,",
                   kFirmware, esp_get_idf_version(), kEspNn ? "true" : "false", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
                   g_hdr.magic == kMagic ? g_hdr.name : "", static_cast<unsigned>(g_hdr.size), g_hdr.crc32,
                   g_model_crc_ok ? "true" : "false", g_model_err, g_arena_loc,
                   static_cast<unsigned>(g_arena_size),
                   static_cast<unsigned>(g_interp ? g_interp->arena_used_bytes() : 0));
  if (g_interp) {
    n += snprintf(js + n, cap - n, "\"input\":");
    n += tensor_json(js + n, cap - n, g_interp->input(0));
    n += snprintf(js + n, cap - n, ",\"output\":");
    n += tensor_json(js + n, cap - n, g_interp->output(0));
    n += snprintf(js + n, cap - n, ",");
  }
#ifdef CONFIG_VWW_PACKED_WEIGHTS
  n += snprintf(js + n, cap - n, "\"packed_weights\":true,\"packed_tensors\":%d,\"packed_tensors_prepared\":%d,",
                packed::listed(), packed::prepared());
#endif
  // Whole-application memory (vww_bench 5): the heap of the running application, not only the arena. Static RAM
  // (.data/.bss/IRAM) and the flash image are build-time numbers: `idf.py size` (results/firmware/size_*.json).
  // heap_internal_min_free is the lowest free internal heap since boot (includes the arena and every Invoke so far).
  const uint32_t ram8 = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  snprintf(js + n, cap - n,
           "\"heap_internal_total\":%u,\"heap_internal_free\":%u,\"heap_internal_min_free\":%u,"
           "\"heap_internal_largest\":%u,\"heap_psram_total\":%u,\"heap_psram_free\":%u,"
           "\"heap_psram_min_free\":%u,\"arena_internal_reserve\":%u,\"main_stack_free_min\":%u}",
           static_cast<unsigned>(heap_caps_get_total_size(ram8)),
           static_cast<unsigned>(heap_caps_get_free_size(ram8)),
           static_cast<unsigned>(heap_caps_get_minimum_free_size(ram8)),
           static_cast<unsigned>(heap_caps_get_largest_free_block(ram8)),
           static_cast<unsigned>(heap_caps_get_total_size(MALLOC_CAP_SPIRAM)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
           static_cast<unsigned>(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM)),
           static_cast<unsigned>(kInternalReserve),
           static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
  reply("@%s %s", tag, js);
}

int read_line(char* buf, int cap) {
  int n = 0;
  for (;;) {
    uint8_t c;
    if (uart_read_bytes(kUart, &c, 1, portMAX_DELAY) != 1) continue;
    if (c == '\n') break;
    if (c == '\r') continue;
    if (n < cap - 1) buf[n++] = static_cast<char>(c);
  }
  buf[n] = 0;
  return n;
}

// Reads exactly len bytes into dst (dst == nullptr: discard). Returns false on a 5 s gap.
bool read_exact(uint8_t* dst, size_t len) {
  static uint8_t sink[256];
  size_t got = 0;
  while (got < len) {
    size_t want = len - got;
    uint8_t* p = dst ? dst + got : sink;
    if (!dst && want > sizeof(sink)) want = sizeof(sink);
    int r = uart_read_bytes(kUart, p, want, pdMS_TO_TICKS(5000));
    if (r <= 0) return false;
    got += r;
  }
  return true;
}

void cmd_run(const char* line) {
  unsigned len = 0;
  uint32_t crc = 0;
  if (sscanf(line, "RUN %u %" SCNu32, &len, &crc) != 2) { reply("@ERR bad RUN syntax"); return; }
  if (!g_interp) { read_exact(nullptr, len); reply("@ERR no interpreter"); return; }
  TfLiteTensor* in = g_interp->input(0);
  const bool in_float = in->type == kTfLiteFloat32;
  if (!in_float && in->type != kTfLiteInt8 && in->type != kTfLiteUInt8) {
    read_exact(nullptr, len); reply("@ERR input type"); return;
  }
  const size_t pixels = in_float ? in->bytes / sizeof(float) : in->bytes;
  if (len != pixels) { read_exact(nullptr, len); reply("@ERR input needs %u pixels", (unsigned)pixels); return; }
  // 1) data loading: receive the raw pixels into the input tensor buffer, check the CRC. FP32 model: into the last
  //    quarter of the float buffer, so that the conversion in 2) can run in place from the front.
  uint8_t* px = in->data.uint8 + (in_float ? 3 * pixels : 0);
  int64_t t0 = esp_timer_get_time();
  if (!read_exact(px, len)) { reply("@ERR input timeout"); return; }
  if (esp_rom_crc32_le(0, px, len) != crc) { reply("@ERR input crc"); return; }
  // 2) preprocessing, in place: INT8 model: uint8 pixel -> quantized input value; FP32 model: pixel -> float32.
  //    (float i occupies bytes 4i..4i+3, which are below the not yet converted pixels 3N+i+1.. for every i < N)
  int64_t t1 = esp_timer_get_time();
  if (in_float) {
    float* f = in->data.f;
    for (size_t i = 0; i < pixels; i++) { uint8_t v = px[i]; f[i] = static_cast<float>(v); }
  } else {
    for (unsigned i = 0; i < len; i++) px[i] = static_cast<uint8_t>(g_lut[px[i]]);
  }
  // 3) pure inference
  int64_t t2 = esp_timer_get_time();
  TfLiteStatus st = g_interp->Invoke();
  int64_t t3 = esp_timer_get_time();
  if (st != kTfLiteOk) { reply("@ERR invoke failed"); return; }
  // 4) postprocessing: dequantize (INT8), softmax, argmax (ties -> higher index, as on the PC)
  const TfLiteTensor* out = g_interp->output(0);
  const bool out_float = out->type == kTfLiteFloat32;
  constexpr int kMaxOut = 64;
  int count = out_float ? static_cast<int>(out->bytes / sizeof(float))
                        : (out->type == kTfLiteInt8 ? static_cast<int>(out->bytes) : 0);
  if (count > kMaxOut) count = kMaxOut;
  float z[kMaxOut] = {}, zmax = -1e30f, sum = 0.f;
  for (int i = 0; i < count; i++) {
    z[i] = out_float ? out->data.f[i] : (out->data.int8[i] - out->params.zero_point) * out->params.scale;
    if (z[i] > zmax) zmax = z[i];
  }
  for (int i = 0; i < count; i++) { z[i] = std::exp(z[i] - zmax); sum += z[i]; }
  int pred = 0;
  for (int i = 0; i < count; i++) { z[i] /= sum; if (z[i] >= z[pred]) pred = i; }
  int64_t t4 = esp_timer_get_time();
  int n = snprintf(g_buf, sizeof(g_buf), "@OUT %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %d %ld", t1 - t0,
                   t2 - t1, t3 - t2, t4 - t3, pred, count ? std::lround(z[pred] * 1e6) : 0L);
  for (int i = 0; i < count && n < 900; i++) {
    if (out_float) n += snprintf(g_buf + n, sizeof(g_buf) - n, " %.9g", static_cast<double>(out->data.f[i]));
    else n += snprintf(g_buf + n, sizeof(g_buf) - n, " %d", out->data.int8[i]);
  }
  g_buf[n++] = '\n';
  uart_write_bytes(kUart, g_buf, n);
}

void cmd_bench(const char* line) {
  int n = 0;
  if (sscanf(line, "BENCH %d", &n) != 1 || n < 1) { reply("@ERR bad BENCH syntax"); return; }
  if (!g_interp) { reply("@ERR no interpreter"); return; }
  if (g_interp->Invoke() != kTfLiteOk) { reply("@ERR invoke failed"); return; }   // warm-up (caches, scratch)
  double sum = 0, sum2 = 0;
  int64_t mn = INT64_MAX, mx = 0;
  for (int i = 0; i < n; i++) {
    int64_t t0 = esp_timer_get_time();
    g_interp->Invoke();
    int64_t dt = esp_timer_get_time() - t0;
    sum += dt;
    sum2 += static_cast<double>(dt) * dt;
    if (dt < mn) mn = dt;
    if (dt > mx) mx = dt;
  }
  double mean = sum / n, var = sum2 / n - mean * mean;
  reply("@BENCH %d %.1f %" PRId64 " %" PRId64 " %.1f", n, mean, mn, mx, var > 0 ? std::sqrt(var) : 0.0);
}

// Rebuilds the interpreter on the current arena, with or without the profiler (same model, same arena).
bool rebuild_interpreter(tflite::MicroProfilerInterface* profiler) {
  if (g_interp) { g_interp->~MicroInterpreter(); g_interp = nullptr; }
  g_interp = new (g_interp_mem) tflite::MicroInterpreter(tflite::GetModel(g_model_data), *g_resolver, g_arena,
                                                         g_arena_size, nullptr, profiler);
  return g_interp->AllocateTensors() == kTfLiteOk;
}

void cmd_profile(const char* line) {
  int n = 0;
  if (sscanf(line, "PROFILE %d", &n) != 1 || n < 1) { reply("@ERR bad PROFILE syntax"); return; }
  if (!g_interp || !g_arena) { reply("@ERR no interpreter"); return; }
  if (!rebuild_interpreter(&g_prof)) { reply("@ERR AllocateTensors with profiler failed"); rebuild_interpreter(nullptr); return; }
  g_prof.StartInvoke();
  bool ok = g_interp->Invoke() == kTfLiteOk;                  // warm-up
  g_prof.Clear();
  double total = 0;
  for (int i = 0; ok && i < n; i++) {
    g_prof.StartInvoke();
    int64_t t0 = esp_timer_get_time();
    ok = g_interp->Invoke() == kTfLiteOk;
    total += static_cast<double>(esp_timer_get_time() - t0);
  }
  if (!ok) { reply("@ERR invoke failed"); rebuild_interpreter(nullptr); return; }
  double sum_ops = 0;
  for (int i = 0; i < g_prof.ops(); i++) {
    double us = g_prof.sum_us(i) / n;
    sum_ops += us;
    reply("@OP %d %s %.1f", i, g_prof.tag(i) ? g_prof.tag(i) : "?", us);
  }
  reply("@PROF %d %d %.1f %.1f", n, g_prof.ops(), sum_ops, total / n);
  if (!rebuild_interpreter(nullptr)) reply("@ERR rebuild without profiler failed");
}

}  // namespace

extern "C" void app_main(void) {
  esp_log_level_set("*", ESP_LOG_WARN);
  uart_driver_install(kUart, 16 * 1024, 0, 0, nullptr, 0);
  uart_set_baudrate(kUart, CONFIG_ESP_CONSOLE_UART_BAUDRATE);

  g_resolver = new (g_resolver_mem) Resolver();
  register_ops(*g_resolver);
  load_model();
  const char* err = init_interpreter("auto");
  if (err && !g_model_err[0]) snprintf(g_model_err, sizeof(g_model_err), "%s", err);
  send_info("READY");

  static char line[128];
  for (;;) {
    read_line(line, sizeof(line));
    if (!strcmp(line, "PING")) {
      reply("@PONG");
    } else if (!strcmp(line, "INFO")) {
      send_info("INFO");
    } else if (!strncmp(line, "INIT ", 5)) {
      const char* e = init_interpreter(line + 5);
      if (e) reply("@ERR %s", e); else send_info("INFO");
    } else if (!strncmp(line, "RUN ", 4)) {
      cmd_run(line);
    } else if (!strncmp(line, "BENCH ", 6)) {
      cmd_bench(line);
    } else if (!strncmp(line, "PROFILE ", 8)) {
      cmd_profile(line);
    } else if (!strcmp(line, "RESET")) {
      reply("@BYE");
      esp_restart();
    } else if (line[0]) {
      reply("@ERR unknown command");
    }
  }
}
