"""Evaluates an INT8 .tflite on the VWW test split in the Python TFLite interpreter (laptop).

Smoke test (not recorded):  python scripts/eval_tflite.py <model.tflite> --limit 50
Full test (recorded):       python scripts/eval_tflite.py <model.tflite>
  -> results/<model>_pc.json (metrics, I/O quantization, timing) and results/<model>_pc_outputs.csv
     (image_id, label, int8 outputs per image; used later to check the MCU outputs image by image).
Default: TFLite reference kernels (closest to TFLM; on this laptop also faster than the optimized int8 kernels).
--optimized-kernels uses the builtin optimized kernels (no delegates) instead.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from common import RESULTS, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tflite')
    ap.add_argument('--limit', type=int, default=0, help='only the first N test images (smoke test, not saved)')
    ap.add_argument('--optimized-kernels', action='store_true')
    args = ap.parse_args()

    import platform
    import tensorflow as tf
    from src import metrics, tflite_utils as tu

    path = Path(args.tflite)
    interp = tu.make_interpreter(path, reference_kernels=not args.optimized_kernels)
    io = tu.io_details(interp)
    size = io['input_shape'][1]
    x, y, ids = load_split(size, 'test')
    if args.limit:
        x, y, ids = x[:args.limit], y[:args.limit], ids[:args.limit]
    xq = tu.quantize_input(x, io)

    t0 = time.time()
    q = tu.run_int8(interp, xq, progress_every=0 if args.limit else 1000)
    dt = time.time() - t0
    m = metrics.binary_metrics(y, tu.dequantize_output(q, io))
    print(f'{path.name}: {len(x)} images in {dt:.1f} s ({1000 * dt / len(x):.2f} ms/image on the laptop)')
    print(m)
    if args.limit:
        print('smoke test only: nothing saved')
        return

    RESULTS.mkdir(exist_ok=True)
    stem = path.stem
    with open(RESULTS / f'{stem}_pc_outputs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'label', 'q0', 'q1'])
        w.writerows(zip(ids.tolist(), y.tolist(), q[:, 0].tolist(), q[:, 1].tolist()))
    tu.save_json({'model': stem, 'tflite_bytes': path.stat().st_size, 'split': 'test', 'where': 'PC',
                  'interpreter': 'tf.lite.Interpreter ' + ('builtin optimized kernels, no delegates' if args.optimized_kernels
                                                           else 'reference kernels'),
                  'io': io, 'ops': tu.tflite_ops(path), 'metrics': m,
                  'pc_ms_per_image': round(1000 * dt / len(x), 3),
                  'env': {'python': platform.python_version(), 'tensorflow': tf.__version__,
                          'cpu': platform.processor()}},
                 RESULTS / f'{stem}_pc.json')
    print('saved', RESULTS / f'{stem}_pc.json')


if __name__ == '__main__':
    main()
