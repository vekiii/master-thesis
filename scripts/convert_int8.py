"""Converts a trained Keras model (.keras) to a fully INT8 .tflite (PTQ, int8 input/output).

The .tflite and a small JSON with its I/O quantization and operator list are written next to the Keras model
(or to --out). Calibration: the cached representative set of the model's input size (prepare_eval_data.py).

Usage: python scripts/convert_int8.py "G:/My Drive/master_rad/models/teacher/teacher_mobilenetv2_160_seed25.keras"
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from common import load_calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keras_model')
    ap.add_argument('--out', help='output .tflite path (default: <model>_int8.tflite next to the input)')
    args = ap.parse_args()

    from src import models, tflite_utils as tu

    src = Path(args.keras_model)
    out = Path(args.out) if args.out else src.with_name(src.stem + '_int8.tflite')
    model = models.load_model(src)
    size = int(model.input_shape[1])
    calib = load_calib(size)
    print(f'{model.name}: input {model.input_shape}, {model.count_params():,} params; calibration {calib.shape}')

    t0 = time.time()
    buf = tu.convert_int8(model, calib)
    out.write_bytes(buf)
    interp = tu.make_interpreter(buf)
    io = tu.io_details(interp)
    meta = {'source': str(src), 'tflite': str(out), 'bytes': len(buf), 'sha256': hashlib.sha256(buf).hexdigest(),
            'params': int(model.count_params()), 'calibration_images': int(len(calib)),
            'io': io, 'input_is_pixel_minus_128': tu.input_is_pixel_minus_128(io), 'ops': tu.tflite_ops(buf),
            'convert_time_s': round(time.time() - t0, 1)}
    tu.save_json(meta, out.with_suffix('.json'))
    print(f'wrote {out} ({len(buf) / 1024:.1f} KiB) in {meta["convert_time_s"]} s')
    print('io:', io)
    print('ops:', meta['ops'])
    if not meta['input_is_pixel_minus_128']:
        print('NOTE: input quantization is not pixel-128; inputs are quantized with the generic formula')
    return meta


if __name__ == '__main__':
    main()
