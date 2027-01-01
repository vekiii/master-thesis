"""Runs an INT8 or FP32 .tflite on the ESP32-S3 (firmware/vww_bench 3+) over the USB-UART bridge and measures it.

  python scripts/mcu_run.py --flash-firmware espnn|ref|packed  write a firmware build (ESP-NN, TFLM reference, or
                                                               ESP-NN + packed weights for <model>_packed.tflite)
  python scripts/mcu_run.py <model.tflite> --limit 50          smoke test (not recorded)
  python scripts/mcu_run.py <model.tflite>                     full test split (recorded in results/)
  python scripts/mcu_run.py <model.tflite> --bench-only        latency/RAM only (one image + timed Invokes)
  python scripts/mcu_run.py <model.tflite> --profile 20         per-operator times (firmware vww_bench 4+), saved as
                                                                results/<run>/<artifact>_mcu_<variant>_profile.json

The model is written to the "model" flash partition only if the board does not already hold it (CRC check).
Every test image is sent as raw uint8 pixels; the board quantizes them with the same table as the PC
(src/tflite_utils.input_lut), so both get bit-identical input tensors (FP32 model: the board converts the pixels to
float32, as the PC does). The board returns the raw outputs (int8, or float32 for an FP32 model), its decision and
the stage times. Outputs are compared image by image with results/<run>/<artifact>_pc_outputs.csv.
A packed file (scripts/pack_weights.py) is compared with its unpacked file, which the PC interpreter can read.
Without saved PC outputs, up to 50 images are compared with the interpreter directly.
Results (full runs): results/<run>/<artifact>_mcu_<espnn|ref|packed>.json and ..._outputs.csv, with per-image stage times:
load (laptop disk), rx (UART receive + CRC on the board), preprocess, invoke (pure inference), postprocess (board),
link (rest of the round trip). The board receives raw uint8 pixels and quantizes them itself.
"""
import argparse
import csv
import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from common import CACHE, PROJECT, load_split, results_dir

PORT = 'COM3'
BAUD = 2_000_000
MODEL_OFFSET = 0x400000
MAGIC = 0x4D575756                      # "VWWM", must match firmware/main/main.cc
FIRMWARE_DIRS = {'espnn': PROJECT / 'firmware' / 'build', 'ref': PROJECT / 'firmware' / 'build_ref',
                 'packed': PROJECT / 'firmware' / 'build_packed'}
PACKED = '_packed'


def esptool(port, *args, cwd=None):
    cmd = [sys.executable, '-m', 'esptool', '--chip', 'esp32s3', '-p', port, '-b', '2000000', *args]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'esptool failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')


def flash_firmware(port, variant):
    build = FIRMWARE_DIRS[variant]
    if not (build / 'flash_args').exists():
        raise FileNotFoundError(f'{build} has no build; build the firmware first (see firmware/README.md)')
    t0 = time.time()
    esptool(port, 'write-flash', '@flash_args', cwd=build)
    print(f'firmware "{variant}" written in {time.time() - t0:.0f} s')


def model_blob(buf, name):
    header = struct.pack('<IIII48s', MAGIC, 1, len(buf), zlib.crc32(buf), name.encode()[:47])
    return header + buf


class Board:
    def __init__(self, port):
        import serial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, BAUD, 0.5
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()

    def close(self):
        self.ser.close()

    def read_reply(self, timeout):
        """Next line starting with '@' (other lines are boot/log noise). Returns (tag, rest)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode('ascii', 'replace').strip()
            at = line.find('@')                  # boot noise (e.g. NUL bytes) can precede a reply on its line
            if at >= 0:
                line = line[at:]
                tag, _, rest = line[1:].partition(' ')
                return tag, rest
        raise TimeoutError('no reply from the board')

    def reset(self, timeout=10):
        self.ser.reset_input_buffer()
        self.ser.rts = True                      # EN low
        time.sleep(0.1)
        self.ser.rts = False
        tag, rest = self.read_reply(timeout)
        if tag != 'READY':
            raise RuntimeError(f'unexpected {tag} {rest}')
        return json.loads(rest)

    def command(self, line, timeout=30):
        self.ser.write((line + '\n').encode())
        return self.read_reply(timeout)

    def info(self):
        tag, rest = self.command('INFO')
        return json.loads(rest)

    def run(self, pixels, timeout=120):
        """Sends one raw uint8 image. Returns the device stage times (us), prediction, probability, raw outputs
        (ints for an INT8 model, floats for an FP32 model)."""
        self.ser.write(f'RUN {len(pixels)} {zlib.crc32(pixels)}\n'.encode() + pixels)
        tag, rest = self.read_reply(timeout)
        if tag != 'OUT':
            raise RuntimeError(f'RUN failed: {tag} {rest}')
        t = rest.split()
        v = [int(a) for a in t[:6]]
        return {'rx': v[0], 'preprocess': v[1], 'invoke': v[2], 'postprocess': v[3]}, v[4], v[5] / 1e6, \
            [float(a) for a in t[6:]]

    def bench(self, n, timeout):
        tag, rest = self.command(f'BENCH {n}', timeout=timeout)
        if tag != 'BENCH':
            raise RuntimeError(f'BENCH failed: {tag} {rest}')
        n, mean, mn, mx, std = rest.split()
        return {'n': int(n), 'mean_us': float(mean), 'min_us': int(mn), 'max_us': int(mx), 'std_us': float(std)}


def profile(board, n, timeout=300):
    """PROFILE n (firmware vww_bench 4+): mean time per operator in graph order. Returns (ops, summary) with ops a
    list of {'index', 'op', 'us'} and summary {'n', 'ops', 'sum_ops_us', 'invoke_us'}."""
    board.ser.write(f'PROFILE {n}\n'.encode())
    ops = []
    while True:
        tag, rest = board.read_reply(timeout)
        if tag == 'OP':
            i, op, us = rest.split()
            ops.append({'index': int(i), 'op': op, 'us': float(us)})
        elif tag == 'PROF':
            n_, k, sum_ops, inv = rest.split()
            return ops, {'n': int(n_), 'ops': int(k), 'sum_ops_us': float(sum_ops), 'invoke_us': float(inv)}
        elif tag == 'ERR':
            raise RuntimeError(f'PROFILE failed: {rest}')


def op_layers(interp):
    """Name of each operator of a .tflite (graph order) from its first output tensor: the Keras layer name when the
    tensor name contains one (e.g. 'b3_pw_relu6'), else the raw tensor name."""
    det = {t['index']: t['name'] for t in interp.get_tensor_details()}
    names = []
    for op in interp._get_ops_details():
        t = det.get(op['outputs'][0], '?').split(';')[0]
        parts = t.split('/')
        names.append(parts[1] if len(parts) > 1 else t)
    return names


def ensure_model(port, path):
    """Opens the board and makes sure it runs this .tflite (writes it if the CRC differs). Returns (board, info)."""
    buf = Path(path).read_bytes()
    board = Board(port)
    info = board.reset()
    if Path(path).stem.endswith(PACKED) and not info.get('packed_weights'):
        board.close()
        raise SystemExit('this file has packed weights: first run  mcu_run.py --flash-firmware packed')
    if info.get('model_crc32') == zlib.crc32(buf) and info.get('model_ok') and info.get('model_bytes') == len(buf):
        return board, info
    board.close()
    blob = model_blob(buf, Path(path).stem)
    tmp = CACHE / 'model_partition.bin'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(blob)
    t0 = time.time()
    esptool(port, 'write-flash', hex(MODEL_OFFSET), str(tmp))
    print(f'model written to flash ({len(blob) / 1024:.1f} KiB) in {time.time() - t0:.0f} s')
    board = Board(port)
    info = board.reset()
    if info.get('model_crc32') != zlib.crc32(buf) or not info.get('model_ok'):
        raise RuntimeError(f'board did not accept the model: {info}')
    return board, info


def load_pc_outputs(out_dir, artifact):
    """Per-image outputs of the same .tflite in the PC interpreter: {image_id: (out0, out1, pred)}."""
    p = out_dir / f'{artifact}_pc_outputs.csv'
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return {int(r['image_id']): (float(r['q0']), float(r['q1']), int(r['pred'])) for r in rows}


# Per-image stages: 'load' and 'link' are measured on the laptop, the rest on the board (esp_timer).
#   load        laptop reads the raw image from disk
#   rx          board receives the image over UART and checks the CRC (data loading on the board)
#   preprocess  board: uint8 -> int8 input tensor
#   invoke      board: pure inference
#   postprocess board: dequantize, softmax, decision
#   link        rest of the round trip: command parsing, sending the reply back, USB latency (data writing)
STAGES = ('load', 'rx', 'preprocess', 'invoke', 'postprocess', 'link')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tflite', nargs='?')
    ap.add_argument('--flash-firmware', choices=list(FIRMWARE_DIRS))
    ap.add_argument('--port', default=PORT)
    ap.add_argument('--limit', type=int, default=0, help='first N test images only (smoke test, not saved)')
    ap.add_argument('--bench', type=int, default=50, help='timed consecutive Invokes for the latency (default 50)')
    ap.add_argument('--bench-only', action='store_true')
    ap.add_argument('--arena', choices=['auto', 'internal', 'psram'], default='auto')
    ap.add_argument('--profile', type=int, default=0, help='per-operator times over N Invokes (no test images)')
    args = ap.parse_args()

    if args.flash_firmware:
        flash_firmware(args.port, args.flash_firmware)
        if not args.tflite:
            b = Board(args.port)
            print(json.dumps(b.reset(), indent=1))
            b.close()
            return
    if not args.tflite:
        ap.error('give a .tflite (or --flash-firmware)')

    from src import metrics, tflite_utils as tu

    path = Path(args.tflite)
    packed = path.stem.endswith(PACKED)
    pc_path = path.with_name(path.stem[:-len(PACKED)] + '.tflite') if packed else path
    interp = tu.make_interpreter(pc_path, reference_kernels=True)
    io = tu.io_details(interp)
    board, info = ensure_model(args.port, path)
    if args.arena != 'auto':
        tag, rest = board.command(f'INIT {args.arena}')
        if tag != 'INFO':
            raise RuntimeError(f'INIT {args.arena}: {rest}')
        info = json.loads(rest)
    variant = 'packed' if info.get('packed_weights') else ('espnn' if info['esp_nn'] else 'ref')
    fp32 = tu.is_float(io)
    if fp32 and variant == 'espnn':
        print('note: FP32 model on the ESP-NN build: ESP-NN only accelerates int8, float ops use the TFLM reference '
              'kernels in both builds (results are saved as _mcu_espnn).')
    print(f'board: {info["firmware"]}, ESP-IDF {info["idf"]}, {variant}, {info["cpu_mhz"]} MHz | model '
          f'{info["model"]} ({info["model_bytes"]} B) | arena {info["arena_loc"]}: {info["arena_used_bytes"]} B used')
    if 'input' not in info:
        raise RuntimeError(f'the board has no interpreter: {info.get("model_error")}')
    if packed:
        print(f'packed weights: {info["packed_tensors_prepared"]} of {info["packed_tensors"]} tensors are unpacked')
        assert info['packed_tensors'] == info['packed_tensors_prepared'] > 0
    assert info['input']['type'] == io['input_dtype'], (info['input']['type'], io['input_dtype'])
    assert info['input']['bytes'] == int(np.prod(io['input_shape'])) * (4 if fp32 else 1), 'input size mismatch'
    if not fp32:
        assert abs(info['input']['scale'] - io['input_scale']) < 1e-6 and \
            info['input']['zero_point'] == io['input_zero_point']

    if args.profile:
        ops, summ = profile(board, args.profile)
        board.close()
        names = op_layers(interp)
        for o in ops:
            o['layer'] = names[o['index']] if o['index'] < len(names) else '?'
        print(f'{"#":>3} {"operator":<18} {"layer":<22} {"us":>9} {"share":>6}')
        for o in ops:
            print(f'{o["index"]:>3} {o["op"]:<18} {o["layer"]:<22} {o["us"]:9.1f} {100 * o["us"] / summ["sum_ops_us"]:5.1f}%')
        by_op = {}
        for o in ops:
            by_op[o['op']] = by_op.get(o['op'], 0) + o['us']
        print('per operator type:', {k: round(v / 1000, 3) for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])},
              'ms')
        print(f'sum of operators {summ["sum_ops_us"] / 1000:.3f} ms, Invoke with profiler {summ["invoke_us"] / 1000:.3f} ms '
              f'({summ["n"]} runs)')
        out_dir, artifact = results_dir(path.stem)
        res = {'model': path.stem, 'variant': variant, 'board': info, 'summary': summ, 'ops': ops,
               'per_op_type_us': by_op}
        tu.save_json(res, out_dir / f'{artifact}_mcu_{variant}_profile.json')
        print('saved', out_dir / f'{artifact}_mcu_{variant}_profile.json')
        return

    x, y, ids = load_split(io['input_shape'][1], 'test')
    n = 1 if args.bench_only else (args.limit or len(x))
    y, ids = y[:n], ids[:n]

    q = np.zeros((n, io['output_shape'][-1]), np.float32 if tu.is_float(io, 'output') else np.int8)
    pred = np.zeros(n, np.int8)
    times = {s: np.zeros(n, np.int64) for s in STAGES}           # microseconds
    t_start = time.time()
    for i in range(n):
        t0 = time.perf_counter_ns()
        img = np.array(x[i])                                     # load (laptop disk)
        t1 = time.perf_counter_ns()
        dev, k, _, out = board.run(img.tobytes())
        t2 = time.perf_counter_ns()
        q[i], pred[i] = out, k
        times['load'][i] = (t1 - t0) // 1000
        for s in ('rx', 'preprocess', 'invoke', 'postprocess'):
            times[s][i] = dev[s]
        times['link'][i] = (t2 - t1) // 1000 - sum(dev.values())
        if (i + 1) % 250 == 0:
            el = time.time() - t_start
            print(f'  {i + 1}/{n}  {el / (i + 1):.2f} s/image, ETA {(n - i - 1) * el / (i + 1) / 60:.0f} min', flush=True)
    wall = time.time() - t_start

    bench_timeout = 60 + args.bench * max(1.0, 3 * times['invoke'].max() / 1e6)
    bench = board.bench(args.bench, timeout=bench_timeout) if args.bench else None
    board.close()

    timing = tu.timing_summary_ms({s: times[s] * 1000 for s in STAGES})      # us -> ns for the helper
    timing['grouped'] = {k: v for k, v in timing['grouped'].items() if k != 'data_io'}
    timing['grouped']['data_io'] = tu.timing_summary_ms(
        {'io': (times['load'] + times['rx'] + times['link']) * 1000})['io']
    res = {'model': path.stem, 'where': 'ESP32-S3', 'variant': variant, 'board': info,
           'tflite_bytes': path.stat().st_size, 'images': n, 'arena_mode': args.arena,
           'latency_bench_us': bench, 'timing_ms': timing, 'wall_s': round(wall, 1)}
    out_dir, artifact = results_dir(path.stem)
    pc = load_pc_outputs(out_dir, artifact[:-len(PACKED)] if packed else artifact)
    if pc is None and n <= 50:
        pq, pp, _ = tu.run_timed(interp, x[:n], io)
        pc = {int(i): (float(a[0]), float(a[1]), int(k)) for i, a, k in zip(ids, pq, pp)}
    if pc is not None:
        ref = np.array([pc[int(i)][:2] for i in ids], np.float64)
        ref_pred = np.array([pc[int(i)][2] for i in ids])
        if tu.is_float(io, 'output'):
            # the PC CSV keeps 6 decimals; float kernels on the two machines may differ in the last bits
            diff = np.abs(q.astype(np.float64) - ref)
            res['match_pc'] = {'images': n, 'same_decision': int((ref_pred == pred).sum()),
                               'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean()),
                               'within_1e-4': int((diff.max(axis=1) <= 1e-4).sum())}
        else:
            diff = np.abs(q.astype(int) - ref.astype(int))
            res['match_pc'] = {'identical_images': int((diff.max(axis=1) == 0).sum()), 'images': n,
                               'same_decision': int((ref_pred == pred).sum()), 'max_abs_diff_lsb': int(diff.max())}
    pc_pred = np.array([tu.postprocess(r, io)[0] for r in q], np.int8)
    res['postprocess_matches_pc_rule'] = bool((pc_pred == pred).all())
    if not args.bench_only:
        res['metrics'] = metrics.binary_metrics(y, tu.dequantize_output(q, io))

    print(f'{n} image(s), wall {wall:.0f} s; per-image stage means (ms):')
    for s in STAGES:
        print(f'  {s:>11}: {timing[s]["mean"]:.3f}')
    if bench:
        print(f'bench ({bench["n"]} consecutive Invokes): mean {bench["mean_us"] / 1000:.3f} ms, '
              f'min {bench["min_us"] / 1000:.3f}, max {bench["max_us"] / 1000:.3f}, std {bench["std_us"] / 1000:.3f}')
    if 'match_pc' in res:
        print('outputs vs PC interpreter:', res['match_pc'])
    print('board decisions follow the PC postprocess rule:', res['postprocess_matches_pc_rule'])
    if 'metrics' in res:
        print(res['metrics'])

    if args.limit:
        print('smoke test only: nothing saved')
        return
    suffix = f'{artifact}_mcu_{variant}' + ('' if args.arena == 'auto' else f'_{args.arena}') + \
             ('_bench' if args.bench_only else '')
    if not args.bench_only:
        with open(out_dir / f'{suffix}_outputs.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'label', 'q0', 'q1', 'pred'] + [f'{s}_us' for s in STAGES])
            fmt = (lambda v: f'{float(v):.6f}') if tu.is_float(io, 'output') else int
            for i in range(n):
                w.writerow([int(ids[i]), int(y[i]), fmt(q[i, 0]), fmt(q[i, 1]), int(pred[i])] +
                           [int(times[s][i]) for s in STAGES])
    tu.save_json(res, out_dir / f'{suffix}.json')
    print('saved', out_dir / f'{suffix}.json')


if __name__ == '__main__':
    main()
