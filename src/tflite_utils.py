"""TFLite conversion (full-integer INT8, or unquantized FP32) and evaluation in the TFLite interpreter.

Conventions: models take raw pixels (float32 in [0, 255]) and output 2 logits. After INT8 conversion the input and
output tensors are int8. With a calibration set that spans the full pixel range the input quantization is exactly
scale = 1, zero_point = -128, i.e. q = pixel - 128 (checked by `input_is_pixel_minus_128`). An FP32 model takes the
raw pixels as float32 and returns float32 logits; the helpers below handle both.
"""
import json

import numpy as np
import tensorflow as tf


def convert_int8(model, calib_images):
    """Converts a Keras model to a fully INT8 .tflite (int8 input and output), batch size fixed to 1.

    calib_images: uint8 or float array (N, H, W, 3) of raw training pixels used as the representative dataset.
    Returns the flatbuffer bytes.
    """
    shape = [1] + list(model.input_shape[1:])

    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def serve(x):
        return model(x, training=False)

    def representative():
        for img in calib_images:
            yield [np.asarray(img, np.float32)[None]]

    conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def convert_float32(model):
    """Converts a Keras model to an unquantized FP32 .tflite (float32 weights, activations, input and output),
    batch size fixed to 1. BatchNorm is still folded into the convolutions. Returns the flatbuffer bytes."""
    shape = [1] + list(model.input_shape[1:])

    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def serve(x):
        return model(x, training=False)

    conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    return conv.convert()


def make_interpreter(tflite_path_or_bytes, reference_kernels=False):
    """TFLite interpreter. reference_kernels=True uses the slow reference kernels (closest to TFLM)."""
    kw = {}
    if reference_kernels:
        kw['experimental_op_resolver_type'] = tf.lite.experimental.OpResolverType.BUILTIN_REF
    else:
        kw['experimental_op_resolver_type'] = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    if isinstance(tflite_path_or_bytes, (bytes, bytearray)):
        interp = tf.lite.Interpreter(model_content=bytes(tflite_path_or_bytes), **kw)
    else:
        interp = tf.lite.Interpreter(model_path=str(tflite_path_or_bytes), **kw)
    interp.allocate_tensors()
    return interp


def io_details(interp):
    """Quantization and shape of the (single) input and output tensor."""
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    return {'input_shape': [int(v) for v in i['shape']], 'input_dtype': np.dtype(i['dtype']).name,
            'input_scale': float(i['quantization'][0]), 'input_zero_point': int(i['quantization'][1]),
            'output_shape': [int(v) for v in o['shape']], 'output_dtype': np.dtype(o['dtype']).name,
            'output_scale': float(o['quantization'][0]), 'output_zero_point': int(o['quantization'][1])}


def input_is_pixel_minus_128(d):
    return d['input_dtype'] == 'int8' and d['input_scale'] == 1.0 and d['input_zero_point'] == -128


def is_float(d, which='input'):
    return d[f'{which}_dtype'] == 'float32'


def input_lut(d):
    """uint8 pixel -> input tensor value, for all 256 pixel values. INT8 model: rounding half away from zero (as
    TFLite's Quantize op and the MCU firmware do), so PC and MCU get bit-identical input tensors. FP32 model: the
    pixel value itself as float32."""
    if is_float(d):
        return np.arange(256, dtype=np.float32)
    p = np.arange(256, dtype=np.float64)
    q = np.floor(p / d['input_scale'] + 0.5) + d['input_zero_point']
    return np.clip(q, -128, 127).astype(np.int8)


def quantize_input(x_uint8, d):
    """Raw uint8 pixels -> the int8 input tensor values (the same mapping runs on the MCU)."""
    return input_lut(d)[np.asarray(x_uint8)]


def dequantize_output(q, d):
    if is_float(d, 'output'):
        return np.asarray(q, np.float32)
    return (np.asarray(q, np.float32) - d['output_zero_point']) * d['output_scale']


def postprocess(q, d):
    """Outputs of one image (int8, or float32 for an FP32 model) -> (predicted class, its softmax probability). Ties go to the higher class index
    (for 2 classes: person if p(person) >= 0.5), same rule as metrics.binary_metrics and the firmware."""
    z = dequantize_output(q, d).astype(np.float64)
    e = np.exp(z - z.max())
    p = e / e.sum()
    k = len(p) - 1 - int(np.argmax(p[::-1]))
    return k, float(p[k])


TIMING_STAGES = ('load', 'preprocess', 'input_copy', 'invoke', 'output_copy', 'postprocess', 'write')


def run_timed(interp, x_uint8, d, progress_every=0):
    """Runs the interpreter image by image on raw uint8 images (N, H, W, C), timing every stage per image.

    Stages: load (read the raw image, x may be memory-mapped from disk), preprocess (uint8 -> int8 tensor),
    input_copy (set_tensor), invoke (pure inference), output_copy (get_tensor), postprocess (dequantize, softmax,
    decision), write (store the result). Returns (outputs (N, C): int8, or float32 for an FP32 model, predictions
    (N,), times_ns {stage: (N,)}).
    """
    import time
    clock = time.perf_counter_ns
    i_idx, o_idx = interp.get_input_details()[0]['index'], interp.get_output_details()[0]['index']
    lut = input_lut(d)
    n_img, n_out = len(x_uint8), d['output_shape'][-1]
    out = np.empty((n_img, n_out), np.float32 if is_float(d, 'output') else np.int8)
    pred = np.empty(n_img, np.int8)
    t = {s: np.empty(n_img, np.int64) for s in TIMING_STAGES}
    for n in range(n_img):
        t0 = clock()
        img = np.array(x_uint8[n])                       # load
        t1 = clock()
        xq = lut[img][None]                              # preprocess
        t2 = clock()
        interp.set_tensor(i_idx, xq)                     # input copy
        t3 = clock()
        interp.invoke()                                  # pure inference
        t4 = clock()
        q = interp.get_tensor(o_idx)[0]                  # output copy
        t5 = clock()
        k, _ = postprocess(q, d)                         # postprocess
        t6 = clock()
        out[n], pred[n] = q, k                           # write
        t7 = clock()
        for s, a, b in zip(TIMING_STAGES, (t0, t1, t2, t3, t4, t5, t6), (t1, t2, t3, t4, t5, t6, t7)):
            t[s][n] = b - a
        if progress_every and (n + 1) % progress_every == 0:
            print(f'  {n + 1}/{n_img}', flush=True)
    return out, pred, t


def timing_summary_ms(times_ns):
    """{stage: {mean, median, p95, min, max} in ms} plus grouped totals (data I/O, pre, inference, post)."""
    def stats(a):
        a = np.asarray(a, np.float64) / 1e6
        return {'mean': round(float(a.mean()), 4), 'median': round(float(np.median(a)), 4),
                'p95': round(float(np.percentile(a, 95)), 4), 'min': round(float(a.min()), 4),
                'max': round(float(a.max()), 4)}
    s = {k: stats(v) for k, v in times_ns.items()}
    g = lambda *ks: sum(np.asarray(times_ns[k], np.int64) for k in ks if k in times_ns)
    s['grouped'] = {'data_io': stats(g('load', 'input_copy', 'output_copy', 'write')),
                    'preprocess': stats(g('preprocess')), 'inference': stats(g('invoke')),
                    'postprocess': stats(g('postprocess')), 'total': stats(g(*times_ns))}
    return s


def tflite_ops(tflite_path_or_bytes):
    """Sorted list of the builtin operators used by a .tflite model."""
    from tensorflow.lite.python import schema_py_generated as schema
    buf = tflite_path_or_bytes if isinstance(tflite_path_or_bytes, (bytes, bytearray)) else open(
        tflite_path_or_bytes, 'rb').read()
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytes(buf), 0))
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith('_')}
    return sorted({names.get(max(c.builtinCode, c.deprecatedBuiltinCode), str(c.builtinCode)) for c in m.operatorCodes})


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
