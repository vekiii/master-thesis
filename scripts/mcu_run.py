"""Runs an INT8 .tflite on the ESP32-S3 (firmware/vww_bench) over the USB-UART bridge and measures it.

  python scripts/mcu_run.py --flash-firmware espnn|ref         write a firmware build (ESP-NN or TFLM reference)
  python scripts/mcu_run.py <model.tflite> --limit 50          smoke test (not recorded)
  python scripts/mcu_run.py <model.tflite>                     full test split (recorded in results/)
  python scripts/mcu_run.py <model.tflite> --bench-only        latency/RAM only (one image + timed Invokes)

The model is written to the "model" flash partition only if the board does not already hold it (CRC check).
Every test image is sent as the int8 input tensor (exactly the bytes the PC interpreter gets); the board returns
the int8 outputs and the Invoke time. Outputs are compared image by image with results/<model>_pc_outputs.csv.
Results (full runs): results/<model>_mcu_<espnn|ref>.json and ..._outputs.csv.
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

from common import CACHE, PROJECT, RESULTS, load_split

PORT = 'COM3'
BAUD = 2_000_000
MODEL_OFFSET = 0x400000
MAGIC = 0x4D575756                      # "VWWM", must match firmware/main/main.cc
FIRMWARE_DIRS = {'espnn': PROJECT / 'firmware' / 'build', 'ref': PROJECT / 'firmware' / 'build_ref'}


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

    def run(self, data, timeout=120):
        self.ser.write(f'RUN {len(data)} {zlib.crc32(data)}\n'.encode() + data)
        tag, rest = self.read_reply(timeout)
        if tag != 'OUT':
            raise RuntimeError(f'RUN failed: {tag} {rest}')
        v = [int(t) for t in rest.split()]
        return v[0], v[1:]

    def bench(self, n, timeout):
        tag, rest = self.command(f'BENCH {n}', timeout=timeout)
        if tag != 'BENCH':
            raise RuntimeError(f'BENCH failed: {tag} {rest}')
        n, mean, mn, mx, std = rest.split()
        return {'n': int(n), 'mean_us': float(mean), 'min_us': int(mn), 'max_us': int(mx), 'std_us': float(std)}


def ensure_model(port, path):
    """Opens the board and makes sure it runs this .tflite (writes it if the CRC differs). Returns (board, info)."""
    buf = Path(path).read_bytes()
    board = Board(port)
    info = board.reset()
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


def load_pc_outputs(stem):
    p = RESULTS / f'{stem}_pc_outputs.csv'
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return {int(r['image_id']): (int(r['q0']), int(r['q1'])) for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tflite', nargs='?')
    ap.add_argument('--flash-firmware', choices=list(FIRMWARE_DIRS))
    ap.add_argument('--port', default=PORT)
    ap.add_argument('--limit', type=int, default=0, help='first N test images only (smoke test, not saved)')
    ap.add_argument('--bench', type=int, default=50, help='timed Invokes for the latency (default 50)')
    ap.add_argument('--bench-only', action='store_true')
    ap.add_argument('--arena', choices=['auto', 'internal', 'psram'], default='auto')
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
    stem = path.stem
    interp = tu.make_interpreter(path, reference_kernels=True)
    io = tu.io_details(interp)
    board, info = ensure_model(args.port, path)
    if args.arena != 'auto':
        tag, rest = board.command(f'INIT {args.arena}')
        if tag != 'INFO':
            raise RuntimeError(f'INIT {args.arena}: {rest}')
        info = json.loads(rest)
    variant = 'espnn' if info['esp_nn'] else 'ref'
    print(f'board: {info["firmware"]}, ESP-IDF {info["idf"]}, {variant}, {info["cpu_mhz"]} MHz | model '
          f'{info["model"]} ({info["model_bytes"]} B) | arena {info["arena_loc"]}: {info["arena_used_bytes"]} B used')
    assert info['input']['bytes'] == int(np.prod(io['input_shape'])), 'input size mismatch'
    assert abs(info['input']['scale'] - io['input_scale']) < 1e-6 and info['input']['zero_point'] == io['input_zero_point']

    size = io['input_shape'][1]
    x, y, ids = load_split(size, 'test')
    n = 1 if args.bench_only else (args.limit or len(x))
    x, y, ids = x[:n], y[:n], ids[:n]

    q = np.zeros((n, io['output_shape'][-1]), np.int8)
    invoke_us = np.zeros(n, np.int64)
    t0 = time.time()
    for i in range(n):
        us, out = board.run(tu.quantize_input(x[i], io).tobytes())
        invoke_us[i], q[i] = us, out
        if (i + 1) % 250 == 0:
            el = time.time() - t0
            print(f'  {i + 1}/{n}  {el / (i + 1):.2f} s/image, ETA {(n - i - 1) * el / (i + 1) / 60:.0f} min', flush=True)
    wall = time.time() - t0

    bench_timeout = 60 + args.bench * max(1.0, 3 * invoke_us.max() / 1e6)
    bench = board.bench(args.bench, timeout=bench_timeout) if args.bench else None
    board.close()

    res = {'model': stem, 'where': 'ESP32-S3', 'variant': variant, 'board': info,
           'tflite_bytes': path.stat().st_size, 'images': n, 'arena_mode': args.arena,
           'latency_bench_us': bench,
           'invoke_us_per_image': {'mean': float(invoke_us.mean()), 'min': int(invoke_us.min()),
                                   'max': int(invoke_us.max())},
           'wall_s': round(wall, 1)}
    pc = load_pc_outputs(stem)               # read at the end: the PC run may finish while this one is running
    if pc is not None:
        ref = np.array([pc[int(i)] for i in ids], np.int8)
        diff = np.abs(q.astype(int) - ref.astype(int))
        res['match_pc'] = {'identical_images': int((diff.max(axis=1) == 0).sum()), 'images': n,
                           'max_abs_diff_lsb': int(diff.max())}
    if not args.bench_only:
        res['metrics'] = metrics.binary_metrics(y, tu.dequantize_output(q, io))

    print(f'invoke: mean {invoke_us.mean() / 1000:.2f} ms over {n} image(s); wall {wall:.0f} s')
    if bench:
        print(f'bench ({bench["n"]} Invokes): mean {bench["mean_us"] / 1000:.2f} ms, min {bench["min_us"] / 1000:.2f}, '
              f'max {bench["max_us"] / 1000:.2f}, std {bench["std_us"] / 1000:.3f} ms')
    if 'match_pc' in res:
        print('vs PC interpreter:', res['match_pc'])
    if 'metrics' in res:
        print(res['metrics'])

    if args.limit:
        print('smoke test only: nothing saved')
        return
    RESULTS.mkdir(exist_ok=True)
    suffix = f'_mcu_{variant}' + ('' if args.arena == 'auto' else f'_{args.arena}') + ('_bench' if args.bench_only else '')
    if not args.bench_only:
        with open(RESULTS / f'{stem}{suffix}_outputs.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'label', 'q0', 'q1', 'invoke_us'])
            w.writerows(zip(ids.tolist(), y.tolist(), q[:, 0].tolist(), q[:, 1].tolist(), invoke_us.tolist()))
    tu.save_json(res, RESULTS / f'{stem}{suffix}.json')
    print('saved', RESULTS / f'{stem}{suffix}.json')


if __name__ == '__main__':
    main()
