"""Quantization-aware training (QAT, tensorflow-model-optimization) for the trained float models.

QAT (Jacob et al. 2018) fine-tunes a trained float model with simulated INT8 quantization: fake-quantization
operations round the weights (per channel) and the activations (ranges learned as moving averages of min / max) to
int8 levels in every forward pass, the gradient passes through the rounding unchanged (straight-through estimator),
and BatchNorm is folded into the preceding convolution as in the deployed model. The TFLite converter then turns the
QAT model into a fully INT8 model with the learned ranges, without a calibration set.

The default tfmot 8-bit scheme supports every layer of EdgeDCNet9 except the input Rescaling(1/255) layer; it gets
an output-only quantize config (no weights; its output is quantized like any other activation), so the deployed
graph stays the same as the PTQ model (MUL -> PAD -> CONV ...).
"""
import contextlib

import tensorflow as tf
import tf_keras as keras
import tensorflow_model_optimization as tfmot

_q = tfmot.quantization.keras


class OutputQuantizeConfig(_q.QuantizeConfig):
    """For layers without weights that tfmot does not know (Rescaling): only the output is fake-quantized."""

    def get_weights_and_quantizers(self, layer):
        return []

    def get_activations_and_quantizers(self, layer):
        return []

    def set_quantize_weights(self, layer, quantize_weights):
        pass

    def set_quantize_activations(self, layer, quantize_activations):
        pass

    def get_output_quantizers(self, layer):
        return [_q.quantizers.MovingAverageQuantizer(num_bits=8, per_axis=False, symmetric=False,
                                                     narrow_range=False)]

    def get_config(self):
        return {}


CUSTOM_CONFIGS = {keras.layers.Rescaling: OutputQuantizeConfig}


def quantize_scope():
    """Context for loading a saved QAT model (custom quantize config + tfmot layers)."""
    return _q.quantize_scope({'OutputQuantizeConfig': OutputQuantizeConfig})


def qat_model(model):
    """QAT version of a trained float Keras model (functional, BatchNorm after the convolutions): every layer is
    annotated with the default 8-bit scheme, Rescaling with OutputQuantizeConfig. Returns a new model that shares
    nothing with `model` (weights are copied)."""
    def annotate(layer):
        cfg = CUSTOM_CONFIGS.get(type(layer))
        if cfg is not None:
            return _q.quantize_annotate_layer(layer.__class__.from_config(layer.get_config()), cfg())
        return _q.quantize_annotate_layer(layer.__class__.from_config(layer.get_config()))

    annotated = keras.models.clone_model(model, clone_function=lambda l: annotate(l) if not isinstance(
        l, keras.layers.InputLayer) else l.__class__.from_config(l.get_config()))
    for src, dst in zip(model.layers, annotated.layers):
        w = src.get_weights()
        if w:
            dst.set_weights(w)
    with quantize_scope():
        return _q.quantize_apply(annotated)


def is_qat_model(model):
    return any(isinstance(l, (_q.QuantizeWrapper, _q.QuantizeWrapperV2)) if hasattr(_q, 'QuantizeWrapperV2')
               else isinstance(l, _q.QuantizeWrapper) for l in model.layers)


def load_qat_model(path):
    from . import models   # Windows H5 path fix
    with quantize_scope():
        return models.load_model(path)


def convert_qat_int8(model):
    """Fully INT8 .tflite (int8 input and output, batch 1) from a QAT model: the ranges come from the training, no
    representative dataset is needed. Returns the flatbuffer bytes."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    # supported_ops is left at its default: with TFLITE_BUILTINS_INT8 the TF 2.21 converter demands a representative
    # dataset before it has looked at the graph (and would then calibrate); the fake-quant ops of the QAT graph
    # already make every op integer (checked: the result has no float tensor, see check_all_int8)
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def float_tensors(tflite_bytes):
    """Names of the float32 tensors of a .tflite model (empty for a fully integer model)."""
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    return [t['name'] for t in interp.get_tensor_details() if t['dtype'] == tf.float32.as_numpy_dtype]
