"""Evaluates an INT8 .tflite on the VWW test split in the Python TFLite interpreter (laptop).

Smoke test (not recorded):  python scripts/eval_tflite.py <model.tflite> --limit 50
Full test (recorded):       python scripts/eval_tflite.py <model.tflite>
  -> results/<run>/<artifact>_pc.json         metrics, I/O quantization, per-stage timing summary
     results/<run>/<artifact>_pc_outputs.csv  per image: image_id, label, int8 outputs, prediction, stage times (us)
     (e.g. teacher_..._seed25_int8.tflite -> results/teacher_..._seed25/int8_pc.json)

Timing is per image and per stage: load (read the raw image from disk), preprocess (uint8 -> int8), input_copy,
invoke (pure inference), output_copy, postprocess (dequantize, softmax, decision), write. PC times describe the
laptop, not the target; the target numbers come from scripts/mcu_run.py.
Default: TFLite reference kernels (closest to TFLM). --optimized-kernels uses the builtin optimized kernels.
"""
import argparse
import csv
import time
from pathlib import Path

from common import load_split, results_dir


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
    m = metrics.binary_metrics(y, tu.dequantize_output(q, io))
    timing = tu.timing_summary_ms(times)
    print(f'{path.name}: {len(x)} images, wall {wall:.1f} s')
    for k, v in timing['grouped'].items():
        print(f'  {k:>11}: mean {v["mean"]:.3f} ms  median {v["median"]:.3f}  p95 {v["p95"]:.3f}')
    print(m)
    if args.limit:
        print('smoke test only: nothing saved')
        return

    out_dir, artifact = results_dir(path.stem)
    with open(out_dir / f'{artifact}_pc_outputs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'label', 'q0', 'q1', 'pred'] + [f'{s}_us' for s in tu.TIMING_STAGES])
        for n in range(len(ids)):
            w.writerow([int(ids[n]), int(y[n]), int(q[n, 0]), int(q[n, 1]), int(pred[n])] +
                       [round(times[s][n] / 1000, 1) for s in tu.TIMING_STAGES])
    tu.save_json({'model': path.stem, 'tflite_bytes': path.stat().st_size, 'split': 'test', 'where': 'PC',
                  'interpreter': 'tf.lite.Interpreter ' + ('builtin optimized kernels, no delegates'
                                                           if args.optimized_kernels else 'reference kernels'),
                  'io': io, 'ops': tu.tflite_ops(path), 'metrics': m, 'timing_ms': timing,
                  'wall_s': round(wall, 1),
                  'env': {'python': platform.python_version(), 'tensorflow': tf.__version__,
                          'cpu': platform.processor()}},
                 out_dir / f'{artifact}_pc.json')
    print('saved', out_dir / f'{artifact}_pc.json')


if __name__ == '__main__':
    main()
