"""Converts trained Keras models (.keras) to .tflite: fully INT8 (PTQ, int8 input/output) and unquantized FP32.

For every model and format a .tflite and a JSON (I/O types and quantization, operator list, size, parameters) are
written next to the Keras model: <model>_int8.tflite / .json and <model>_fp32.tflite / .json. BatchNorm layers are
folded into the preceding convolutions in both formats.

INT8 calibration: the fixed calibration set of the model's input size (prepare_eval_data.py: 1500 training images,
750 with a person and 750 without, the same image_ids for 96 and 160 and for every model).

Conversion check (no test images are used): the Keras model and the .tflite model are run on the calibration images
and their decisions are compared ('calib_check' in the JSON). It only catches a broken conversion; the accuracy of
the .tflite model comes from eval_tflite.py on the test split.

--deploy (2026-12-22): converts the deployment version of the model instead (src/models.deploy_variant: the input
Rescaling(1/255) folded into the stem kernel, GlobalMaxPooling2D / GlobalAveragePooling2D replaced by a pooling over
the whole map + Flatten) - the same function and weights, without two operators that are slow on the ESP32-S3 (input
MUL ~9.6 ms, REDUCE_MAX ~3.8 ms). Before converting, the deployment model is checked against the original Keras model
on the calibration images (max |logit difference|). Files: <model>_<fmt>_deploy.tflite / .json, so the results go to
results/<run>/<fmt>_deploy_pc.json, ..._deploy_mcu_<variant>.json.

Usage:
  python scripts/convert_tflite.py "G:/My Drive/master_rad/models/student/edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25.keras"
  python scripts/convert_tflite.py <model1.keras> <model2.keras> ... [--formats int8 fp32] [--deploy]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from common import RESULTS, data_dir, load_calib


def training_info(run):
    """Fields of results/<run>/training.json that describe the deployed model (empty if there is none)."""
    p = RESULTS / run / 'training.json'
    if not p.exists():
        return {}
    j = json.loads(p.read_text())
    m, c = j.get('model', {}), j.get('config', {})
    return {k: v for k, v in {'params_deployed': m.get('params_deployed'), 'output': c.get('output'),
                              'model_name': m.get('name')}.items() if v is not None}


def calib_check(model, interp, io, calib, output):
    """Keras vs .tflite on the calibration images: decision agreement and P(person) differences."""
    from src import metrics, tflite_utils as tu
    p_keras = metrics.person_probability(model.predict(np.asarray(calib, np.float32), batch_size=64, verbose=0),
                                         output=output)
    q, _, _ = tu.run_timed(interp, calib, io)
    p_tfl = metrics.person_probability(tu.dequantize_output(q, io), output=output)
    agree = float(np.mean((p_keras >= 0.5) == (p_tfl >= 0.5)))
    return {'images': int(len(calib)), 'decision_agreement': round(agree, 4),
            'max_abs_p_person_diff': round(float(np.max(np.abs(p_keras - p_tfl))), 6),
            'mean_abs_p_person_diff': round(float(np.mean(np.abs(p_keras - p_tfl))), 6)}


def convert_one(src, formats, deploy=False):
    from src import models, tflite_utils as tu

    src = Path(src)
    info = training_info(src.stem)
    output = info.get('output', 'logits')
    model = models.load_model(src)
    size = int(model.input_shape[1])
    calib = load_calib(size)
    calib_ids = np.load(data_dir(size) / 'id_calib.npy')
    print(f'\n{model.name}: input {model.input_shape}, {model.count_params():,} params (Keras); '
          f'calibration {calib.shape}')
    deploy_check = None
    if deploy:
        original = model
        model = models.deploy_variant(original)
        a = original.predict(np.asarray(calib, np.float32), batch_size=64, verbose=0)
        b = model.predict(np.asarray(calib, np.float32), batch_size=64, verbose=0)
        removed = sorted({type(l).__name__ for l in original.layers} - {type(l).__name__ for l in model.layers})
        deploy_check = {'images': int(len(calib)), 'max_abs_logit_diff_vs_original': float(np.max(np.abs(a - b))),
                        'same_decisions': int(np.sum(np.argmax(a, 1) == np.argmax(b, 1))),
                        'removed_layer_types': removed,
                        'params_original': int(original.count_params()), 'params_deploy': int(model.count_params())}
        print('deployment variant vs original Keras model on the calibration images:', deploy_check)
        if deploy_check['max_abs_logit_diff_vs_original'] > 1e-3:
            raise SystemExit('the deployment variant does not reproduce the original model')
    metas = {}
    for fmt in formats:
        out = src.with_name(f'{src.stem}_{fmt}{"_deploy" if deploy else ""}.tflite')
        t0 = time.time()
        buf = tu.convert_int8(model, calib) if fmt == 'int8' else tu.convert_float32(model)
        convert_time = round(time.time() - t0, 1)
        out.write_bytes(buf)
        interp = tu.make_interpreter(buf)
        io = tu.io_details(interp)
        meta = {'source': str(src), 'tflite': str(out), 'format': fmt, 'bytes': len(buf),
                'sha256': hashlib.sha256(buf).hexdigest(), 'params': int(model.count_params()), **info,
                'io': io, 'ops': tu.tflite_ops(buf), 'convert_time_s': convert_time,
                **({'deploy_variant': deploy_check} if deploy else {})}
        if fmt == 'int8':
            meta.update({'calibration_images': int(len(calib)),
                         'calibration_ids_sha256': hashlib.sha256(calib_ids.tobytes()).hexdigest(),
                         'input_is_pixel_minus_128': tu.input_is_pixel_minus_128(io)})
        meta['calib_check'] = calib_check(model, interp, io, calib, output)
        tu.save_json(meta, out.with_suffix('.json'))
        print(f'[{fmt}] wrote {out} ({len(buf) / 1024:.1f} KiB) in {convert_time} s')
        print(f'[{fmt}] io:', io)
        print(f'[{fmt}] ops:', meta['ops'])
        print(f'[{fmt}] Keras vs .tflite on the calibration images:', meta['calib_check'])
        if fmt == 'int8' and not meta['input_is_pixel_minus_128']:
            print('NOTE: input quantization is not pixel-128; inputs are quantized with the generic formula')
        min_agree = 0.95 if fmt == 'int8' else 0.999
        if meta['calib_check']['decision_agreement'] < min_agree:
            print(f'WARNING: Keras and .tflite disagree on more than {100 * (1 - min_agree):g} % of the calibration '
                  'images: check the conversion')
        metas[fmt] = meta
    return metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keras_models', nargs='+')
    ap.add_argument('--formats', nargs='+', choices=['int8', 'fp32'], default=['int8', 'fp32'])
    ap.add_argument('--deploy', action='store_true',
                    help='convert the deployment variant (Rescaling folded into the stem, global pooling as a pool)')
    args = ap.parse_args()
    for src in args.keras_models:
        convert_one(src, args.formats, deploy=args.deploy)


if __name__ == '__main__':
    main()
