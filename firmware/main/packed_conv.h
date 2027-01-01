// CONV_2D that accepts packed (clustered) weights, see packed_weights.h. Only in the "packed" build.
#pragma once
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace packed {

// Reads the list of packed tensors from the model metadata. Returns false if the entry is malformed.
bool read_model(const tflite::Model* model);

// Number of packed tensors in the model, and how many of them the prepared interpreter unpacks.
int listed();
int prepared();

// The regular CONV_2D kernel of the build (ESP-NN) with an unpacking step in front of it: packed weights are expanded
// into a scratch buffer of the arena at every Invoke. Layers with ordinary weights go straight to the kernel.
TFLMRegistration Register_CONV_2D_PACKED();

}  // namespace packed
