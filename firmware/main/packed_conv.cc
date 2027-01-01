#include "packed_conv.h"

#include <cstring>

#include "packed_weights.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace packed {
namespace {

constexpr int kWeights = 1;      // input 1 of CONV_2D
constexpr int kMaxPacked = 32;

struct Entry {
  int32_t tensor;
  int scratch;                   // scratch buffer index, -1 until Prepare
};
Entry g_entries[kMaxPacked];
int g_count = 0;
TFLMRegistration g_base = {};    // the kernel of the build

Entry* find(const TfLiteNode* node) {
  const int32_t t = node->inputs->data[kWeights];
  for (int i = 0; i < g_count; i++)
    if (g_entries[i].tensor == t) return &g_entries[i];
  return nullptr;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(g_base.prepare(context, node));
  Entry* e = find(node);
  if (!e) return kTfLiteOk;
  const TfLiteEvalTensor* w = tflite::micro::GetEvalInput(context, node, kWeights);
  const uint8_t* h = static_cast<const uint8_t*>(w->data.data);
  const int channels = w->dims->data[0], bits = h[1];
  if (w->type != kTfLiteInt8 || h[0] != kVersion || bits < 1 || bits > 7 || (h[2] | (h[3] << 8)) != channels) {
    MicroPrintf("packed weights: bad header in tensor %d", static_cast<int>(e->tensor));
    return kTfLiteError;
  }
  return context->RequestScratchBufferInArena(context, tflite::micro::GetTensorShape(w).FlatSize(), &e->scratch);
}

TfLiteStatus Invoke(TfLiteContext* context, TfLiteNode* node) {
  const Entry* e = find(node);
  if (!e) return g_base.invoke(context, node);
  TfLiteEvalTensor* w = const_cast<TfLiteEvalTensor*>(tflite::micro::GetEvalInput(context, node, kWeights));
  void* const stored = w->data.data;
  const uint8_t* h = static_cast<const uint8_t*>(stored);
  int8_t* full = static_cast<int8_t*>(context->GetScratchBuffer(context, e->scratch));
  const int channels = w->dims->data[0];
  unpack(h + kHeaderBytes, h[1], channels, tflite::micro::GetTensorShape(w).FlatSize() / channels, full);
  w->data.data = full;
  const TfLiteStatus st = g_base.invoke(context, node);
  w->data.data = stored;
  return st;
}

}  // namespace

bool read_model(const tflite::Model* model) {
  g_count = 0;
  if (!model->metadata()) return true;
  for (const tflite::Metadata* m : *model->metadata()) {
    if (!m->name() || strcmp(m->name()->c_str(), kMetadataName) != 0) continue;
    const auto* data = model->buffers()->Get(m->buffer())->data();
    if (!data || data->size() % sizeof(int32_t) || data->size() / sizeof(int32_t) > kMaxPacked) return false;
    g_count = data->size() / sizeof(int32_t);
    for (int i = 0; i < g_count; i++) {
      memcpy(&g_entries[i].tensor, data->data() + i * sizeof(int32_t), sizeof(int32_t));
      g_entries[i].scratch = -1;
    }
  }
  return true;
}

int listed() { return g_count; }

int prepared() {
  int n = 0;
  for (int i = 0; i < g_count; i++) n += g_entries[i].scratch >= 0;
  return n;
}

TFLMRegistration Register_CONV_2D_PACKED() {
  g_base = tflite::Register_CONV_2D();
  TFLMRegistration r = g_base;
  r.prepare = Prepare;
  r.invoke = Invoke;
  return r;
}

}  // namespace packed
