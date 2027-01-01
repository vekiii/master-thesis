"""Writes a copy of a .tflite without the tensor names: a smaller file in flash, the same network.

The converter stores a name for every tensor: the full path of the Keras layers in it, up to ~500 characters. The
interpreter does not need them (neither the Python one nor TFLM), but they take about 20 KB of each file. Weights,
quantization, graph and operators stay as they are; no training and no new quantization are involved.

Before writing, the script checks that nothing except the names changed (every other field of the model is compared)
and that the outputs are identical on the calibration images. If either check fails, nothing is written.

  python scripts/strip_names.py <model.tflite> [<model2.tflite> ...] [--images 1500] [--out-dir <folder>]
  -> <model>_nonames.tflite + .json next to the original, which is not changed. Results of the new file go to
     results/<run>/<artifact>_nonames_* (eval_tflite.py / mcu_run.py as usual).
mcu_run.py --profile cannot name the layers of a stripped file; profile the original instead.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from common import load_calib

SUFFIX = '_nonames'


def unpack(buf):
    from tensorflow.lite.python import schema_py_generated as schema
    return schema.ModelT.InitFromObj(schema.Model.GetRootAs(bytearray(buf), 0))


def pack(model):
    import flatbuffers
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), b'TFL3')
    return bytes(b.Output())


def differences(a, b, path='model'):
    """Paths of all fields in which two unpacked models differ."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return [] if a is not None and b is not None and np.array_equal(a, b) else [path]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f'{path}[{i}]')]
    if hasattr(a, '__dict__') and type(a) is type(b):
        return [d for k in vars(a) for d in differences(getattr(a, k), getattr(b, k), f'{path}.{k}')]
    return [] if a == b else [path]


def strip_one(src, images, out_dir):
    from src import tflite_utils as tu

    src = Path(src)
    if src.stem.endswith(SUFFIX):
        raise SystemExit(f'{src.name} has no tensor names already')
    buf = src.read_bytes()
    model = unpack(buf)
    chars = 0
    for graph in model.subgraphs:
        for t in graph.tensors:
            chars += len(t.name or b'')
            t.name = None
    new = pack(model)

    changed = differences(unpack(buf), unpack(new))
    other = [p for p in changed if not (p.startswith('model.subgraphs[') and p.endswith('].name') and '.tensors[' in p)]
    if other:
        raise SystemExit(f'{src.name}: fields other than the tensor names changed, nothing written: {other[:10]}')

    a, b = (tu.make_interpreter(m, reference_kernels=True) for m in (buf, new))
    io = tu.io_details(a)
    if io != tu.io_details(b):
        raise SystemExit(f'{src.name}: input/output description changed, nothing written')
    calib = load_calib(io['input_shape'][1])[:images]
    same = np.array_equal(tu.run_timed(a, calib, io)[0], tu.run_timed(b, calib, io)[0])
    if not same:
        raise SystemExit(f'{src.name}: outputs differ on the calibration images, nothing written')

    out = (Path(out_dir) if out_dir else src.parent) / f'{src.stem}{SUFFIX}.tflite'
    out.write_bytes(new)
    meta = {'model': out.stem, 'source': src.name, 'source_sha256': hashlib.sha256(buf).hexdigest(),
            'sha256': hashlib.sha256(new).hexdigest(),
            'tflite_bytes_source': len(buf), 'tflite_bytes': len(new), 'saved_bytes': len(buf) - len(new),
            'gzip_bytes_source': len(gzip.compress(buf, 9, mtime=0)), 'gzip_bytes': len(gzip.compress(new, 9, mtime=0)),
            'tensor_names_removed': len(changed), 'name_characters': chars, 'io': io, 'ops': tu.tflite_ops(new),
            'check': {'changed_fields': 'tensor names only', 'images': int(len(calib)), 'identical_outputs': True}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'{out.name}\n  {len(buf):,} B -> {len(new):,} B ({100 * (len(new) / len(buf) - 1):+.1f} %), gzip '
          f'{meta["gzip_bytes_source"]:,} B -> {meta["gzip_bytes"]:,} B; outputs identical on {len(calib)} '
          f'calibration images')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tflite', nargs='+')
    ap.add_argument('--images', type=int, default=1500, help='calibration images for the output check')
    ap.add_argument('--out-dir', help='write there instead of next to the original')
    args = ap.parse_args()
    for src in args.tflite:
        strip_one(src, args.images, args.out_dir)


if __name__ == '__main__':
    main()
