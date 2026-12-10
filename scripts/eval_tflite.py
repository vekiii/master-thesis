"""Evaluates an INT8 .tflite on the VWW test split in the Python TFLite interpreter (laptop).

Smoke test (not recorded):  python scripts/eval_tflite.py <model.tflite> --limit 50
Full test (recorded):       python scripts/eval_tflite.py <model.tflite>      (INT8 or FP32 .tflite)
  -> results/<run>/<artifact>_pc.json         metrics, I/O quantization, per-stage timing summary
     results/<run>/<artifact>_pc_outputs.csv  per image: image_id, label, outputs q0/q1 (int8, or float32 logits for FP32), prediction, stage times (us)
     If results/<run>/test_outputs_float32.csv exists (training notebooks from 07 on), the INT8 decisions are
     compared image by image with the float32 Keras model ('vs_float32' in the JSON: agreement, flips, accuracy
     change, McNemar exact p-value).
     (e.g. teacher_..._seed25_int8.tflite -> results/teacher_..._seed25/int8_pc.json, ..._fp32.tflite -> fp32_pc.json)

Timing is per image and per stage: load (read the raw image from disk), preprocess (uint8 -> int8, or -> float32
for FP32), input_copy,
invoke (pure inference), output_copy, postprocess (dequantize, softmax, decision), write. PC times describe the
laptop, not the target; the target numbers come from scripts/mcu_run.py.
Default: TFLite reference kernels (closest to TFLM). --optimized-kernels uses the builtin optimized kernels.
"""
import argparse
import csv
import time
from pathlib import Path

import json

import numpy as np

from common import load_split, results_dir


def model_output_type(run_dir):
    """'logits' or 'sigmoid' (original EdgeDCNet9 head) from results/<run>/training.json; default 'logits'."""
    p = run_dir / 'training.json'
    return json.loads(p.read_text()).get('config', {}).get('output', 'logits') if p.exists() else 'logits'


def compare_with_float(run_dir, ids, y, pred, artifact):
    """Image-by-image comparison of the decisions with the float32 model's.

    Reference: test_outputs_float32.csv (Keras model, saved by the training notebook). If it does not exist (teacher,
    notebooks before 07), an INT8 model is compared with the FP32 .tflite outputs (fp32_pc_outputs.csv), if evaluated.
    """
    import pandas as pd
    from scipy.stats import binomtest
    p = run_dir / 'test_outputs_float32.csv'
    if not p.exists() and artifact.startswith('int8'):
        p = run_dir / 'fp32_pc_outputs.csv'
    if not p.exists():
        return None
    f = pd.read_csv(p)
    assert np.array_equal(f['image_id'].to_numpy(), ids) and np.array_equal(f['label'].to_numpy(), y), \
        f'test order mismatch with {p.name}'
    pf, pq, y = f['pred'].to_numpy(), np.asarray(pred, int), np.asarray(y, int)
    ok_f, ok_q = pf == y, pq == y
    b, c = int((ok_f & ~ok_q).sum()), int((~ok_f & ok_q).sum())      # float right only / INT8 right only
    return {'reference': p.name, 'decision_agreement': round(float(np.mean(pf == pq)), 5), 'flips': int((pf != pq).sum()),
            'float_correct_int8_wrong': b, 'float_wrong_int8_correct': c,
            'accuracy_float32': round(float(ok_f.mean()), 5), 'accuracy_int8': round(float(ok_q.mean()), 5),
            'accuracy_change_pp': round(100 * float(ok_q.mean() - ok_f.mean()), 3),
            'mcnemar_exact_p': round(float(binomtest(b, b + c, 0.5).pvalue), 5) if b + c else 1.0}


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
    x, y, ids = load_split(io['input_shape'][1], 'test')
    if args.limit:
        x, y, ids = x[:args.limit], y[:args.limit], ids[:args.limit]

    t0 = time.time()
    q, pred, times = tu.run_timed(interp, x, io, progress_every=0 if args.limit else 1000)
    wall = time.time() - t0
    out_dir, artifact = results_dir(path.stem)
    output = model_output_type(out_dir)
    fmt_out = (lambda v: f'{float(v):.6g}') if tu.is_float(io, 'output') else int
    m = metrics.binary_metrics(y, tu.dequantize_output(q, io), output=output)
    timing = tu.timing_summary_ms(times)
    print(f'{path.name}: {len(x)} images, wall {wall:.1f} s')
    for k, v in timing['grouped'].items():
        print(f'  {k:>11}: mean {v["mean"]:.3f} ms  median {v["median"]:.3f}  p95 {v["p95"]:.3f}')
    print(m)
    if args.limit:
        print('smoke test only: nothing saved')
        return

    vs_float = compare_with_float(out_dir, ids, y, pred, artifact)
    if vs_float:
        print('vs float32:', vs_float)
    with open(out_dir / f'{artifact}_pc_outputs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'label', 'q0', 'q1', 'pred'] + [f'{s}_us' for s in tu.TIMING_STAGES])
        for n in range(len(ids)):
            w.writerow([int(ids[n]), int(y[n])] + [fmt_out(v) for v in q[n, :2]] + [int(pred[n])] +
                       [round(times[s][n] / 1000, 1) for s in tu.TIMING_STAGES])
    tu.save_json({'model': path.stem, 'tflite_bytes': path.stat().st_size, 'split': 'test', 'where': 'PC',
                  'interpreter': 'tf.lite.Interpreter ' + ('builtin optimized kernels, no delegates'
                                                           if args.optimized_kernels else 'reference kernels'),
                  'io': io, 'ops': tu.tflite_ops(path), 'output': output, 'metrics': m,
                  'vs_float32': vs_float, 'timing_ms': timing,
                  'wall_s': round(wall, 1),
                  'env': {'python': platform.python_version(), 'tensorflow': tf.__version__,
                          'cpu': platform.processor()}},
                 out_dir / f'{artifact}_pc.json')
    print('saved', out_dir / f'{artifact}_pc.json')


if __name__ == '__main__':
    main()
