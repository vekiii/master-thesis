"""Full-integer (INT8) TFLite conversion and evaluation in the TFLite interpreter.

Conventions: models take raw pixels (float32 in [0, 255]) and output 2 logits. After conversion the input and output
tensors are int8. With a calibration set that spans the full pixel range the input quantization is exactly
scale = 1, zero_point = -128, i.e. q = pixel - 128 (checked by `input_is_pixel_minus_128`).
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


def quantize_input(x_uint8, d):
    """Raw uint8 pixels -> the int8 input tensor values (exactly what is sent to the MCU)."""
    x = np.asarray(x_uint8)
    if input_is_pixel_minus_128(d):
        return (x.astype(np.int16) - 128).astype(np.int8)
    q = np.round(x.astype(np.float64) / d['input_scale']) + d['input_zero_point']
    return np.clip(q, -128, 127).astype(np.int8)


def dequantize_output(q, d):
    return (np.asarray(q, np.float32) - d['output_zero_point']) * d['output_scale']


def run_int8(interp, x_int8, progress_every=0):
    """Runs the interpreter image by image on int8 inputs (N, H, W, C). Returns int8 outputs (N, 2)."""
    i, o = interp.get_input_details()[0]['index'], interp.get_output_details()[0]['index']
    out = np.empty((len(x_int8), interp.get_output_details()[0]['shape'][-1]), np.int8)
    for n, x in enumerate(x_int8):
        interp.set_tensor(i, x[None])
        interp.invoke()
        out[n] = interp.get_tensor(o)[0]
        if progress_every and (n + 1) % progress_every == 0:
            print(f'  {n + 1}/{len(x_int8)}', flush=True)
    return out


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
