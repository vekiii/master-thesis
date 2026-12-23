"""Latency table for structured pruning: untrained width variants of the stride-1 student measured on the ESP32-S3.

Latency and arena depend on the shape of the network, not on its weight values, so untrained variants (INT8, random
weights) give the real cost of every layer width on the board. The table is the cost used by the global pruning
ranking, and it shows whether ESP-NN prefers channel counts that match its SIMD width.

  python scripts/latency_sweep.py build                 make the variants (Keras -> INT8 .tflite) in the cache
  python scripts/latency_sweep.py build --only base,b3_w12
  python scripts/latency_sweep.py bench                 measure every variant not measured yet (latency + arena)
  python scripts/latency_sweep.py bench --redo          measure all again
  python scripts/latency_sweep.py report                print the table (also written as a CSV)
  python scripts/latency_sweep.py profile               per-operator times of base, ref_09, base_samepad
  python scripts/latency_sweep.py profile --only no_b3  (firmware vww_bench 4+)
  add --deploy to any command: the same variants in their deployment form (src/models.deploy_variant: input
  Rescaling folded into the stem, global pooling head -> MaxPool2D), kept apart from the plain ones

Variants (architecture of models 27/28/38/40: stem 8, channels 8-16-16-32-32-64-64-128-128, strides 1,1,1,2,1,2,1,2,1,
GMP head, BN folded): `base`; one unit narrowed at a time, the others at full width (`<unit>_w<width>`, units stem and
b1..b9, a unit = the output channels of that 1x1 convolution / of the stem, which also sets the width of the next
depthwise layer); `all_x0.75` and `all_x0.5` (every unit scaled, to check whether the single-unit savings add up);
`ref_09` (the 09 architecture, strides 1,2,1,2,1,2,1,2,1 + MaxPool head) and `base` are sanity checks against the
trained models measured before (09: 23.37 ms, 40: 42.79 ms).
Second round (2026-12-22): `all_half8` / `late_half8` (every unit / units b4..b9 halved, all widths multiples of 8:
the real ceiling of channel pruning and whether single-unit savings add up); `no_b1`, `no_b3`, `no_b5`, `no_b7`,
`no_b9` (one stride-1 block removed = depth pruning; in = out channels, so nothing else changes); `base_samepad`,
`ref_09_samepad` (stride-1 depthwise convs with padding='same' and no PAD operation – identical function and
weights). `build` only makes variants that are not built yet (`--rebuild` to make all again).

The INT8 files go to <cache>/latency_sweep/ (not committed); the results to results/latency_sweep/
(variants.json, latency_<espnn|ref>.csv). --deploy (2026-12-23): <cache>/latency_sweep/deploy/, variants_deploy.json,
latency_<espnn|ref>_deploy.csv, profile_<variant>_deploy_<espnn|ref>.json – the cost table for pruning the deployed
model (the input MUL and the REDUCE_MAX are gone there, so e.g. narrowing b9 saves less). Weights: Keras initialization (seed 25); the BatchNorm statistics are set
from 256 calibration images so that the activations, and hence the quantization ranges, are realistic.
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib
from pathlib import Path

from common import CACHE, PROJECT, RESULTS, load_calib

OUT_RESULTS = RESULTS / 'latency_sweep'


def paths(deploy):
    """(models dir, variants json, suffix) of the plain or the deployment-form variants."""
    if deploy:
        return CACHE / 'latency_sweep' / 'deploy', OUT_RESULTS / 'variants_deploy.json', '_deploy'
    return CACHE / 'latency_sweep', OUT_RESULTS / 'variants.json', ''

BASE = dict(stem=8, channels=(8, 16, 16, 32, 32, 64, 64, 128, 128), strides=(1, 1, 1, 2, 1, 2, 1, 2, 1), head='gmp')
UNITS = ['stem'] + [f'b{i}' for i in range(1, 10)]
WIDTHS = {'stem': (4, 6, 7), 'b1': (4, 6, 7),
          'b2': (8, 12, 14, 15), 'b3': (8, 12, 14, 15),
          'b4': (16, 24, 28, 31), 'b5': (16, 24, 28, 31),
          'b6': (32, 48, 56, 63), 'b7': (32, 48, 56, 63),
          'b8': (64, 96, 112, 127), 'b9': (64, 96, 112, 127)}
IMG = 96


def widths_of(cfg):
    return [cfg['stem']] + list(cfg['channels'])


def make_cfg(widths, strides=BASE['strides'], head=BASE['head'], pad_mode='explicit'):
    return dict(stem=int(widths[0]), channels=tuple(int(w) for w in widths[1:]), strides=tuple(strides), head=head,
                pad_mode=pad_mode)


def drop_block(cfg, block):
    """cfg without block <block> (1-based); only for stride-1 blocks whose input and output widths are equal."""
    i = block - 1
    ws = widths_of(cfg)
    assert cfg['strides'][i] == 1 and ws[block] == ws[block - 1], (block, ws, cfg['strides'])
    return make_cfg(ws[:block] + ws[block + 1:], cfg['strides'][:i] + cfg['strides'][i + 1:], cfg['head'],
                    cfg.get('pad_mode', 'explicit'))


def variant_list():
    v = {'base': BASE}
    full = widths_of(BASE)
    for u, unit in enumerate(UNITS):
        for w in WIDTHS[unit]:
            ws = list(full)
            ws[u] = w
            v[f'{unit}_w{w}'] = make_cfg(ws)
    for f in (0.75, 0.5):
        v[f'all_x{f:g}'] = make_cfg([max(4, int(round(c * f))) for c in full])
    v['ref_09'] = make_cfg(full, strides=(1, 2, 1, 2, 1, 2, 1, 2, 1), head='maxpool')
    # second round: real ceiling of channel pruning, depth pruning, PAD removal
    v['all_half8'] = make_cfg([8, 8, 8, 8, 16, 16, 32, 32, 64, 64])
    v['late_half8'] = make_cfg([8, 8, 16, 16, 16, 16, 32, 32, 64, 64])
    base = make_cfg(full)
    for b in (1, 3, 5, 7, 9):
        v[f'no_b{b}'] = drop_block(base, b)
    v['base_samepad'] = make_cfg(full, pad_mode='same_stride1')
    v['ref_09_samepad'] = make_cfg(full, strides=(1, 2, 1, 2, 1, 2, 1, 2, 1), head='maxpool', pad_mode='same_stride1')
    return v
SECOND_ROUND = ['all_half8', 'late_half8', 'no_b1', 'no_b3', 'no_b5', 'no_b7', 'no_b9', 'base_samepad',
                'ref_09_samepad']


def macs(cfg):
    """Multiply-accumulates of one inference (conv + depthwise + dense; BN folded, ReLU6/pad/pool not counted)."""
    h = IMG // 2                                    # padded stem, 3x3 stride 2 -> 48x48
    total = h * h * 9 * 3 * cfg['stem']
    c_in = cfg['stem']
    for c_out, s in zip(cfg['channels'], cfg['strides']):
        h = h // s                                  # ZeroPadding2D(1) + 3x3 valid: stride 1 keeps, stride 2 halves
        total += h * h * 9 * c_in + h * h * c_in * c_out
        c_in = c_out
    head_in = c_in if cfg['head'] in ('gmp', 'maxpool') else c_in
    return total + head_in * 2


def build_model(cfg, keras, models, calib):
    keras.utils.set_random_seed(25)
    m = models.build_edgedcnet9(IMG, output='logits', dropout=0.1, batchnorm=True, head=cfg['head'],
                                stem_filters=cfg['stem'], stem_pad=True, channels=cfg['channels'],
                                strides=cfg['strides'], pad_mode=cfg.get('pad_mode', 'explicit'))
    bns = [l for l in m.layers if isinstance(l, keras.layers.BatchNormalization)]
    for l in bns:                                   # one training-mode pass with momentum 0 = exact batch statistics
        l.momentum = 0.0
    m(calib[:256].astype('float32'), training=True)
    for l in bns:
        l.momentum = 0.99
    return m


def cmd_build(args):
    os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    sys.path.insert(0, str(PROJECT))
    import tf_keras as keras
    from src import models, tflite_utils as tu

    out_models, variants_json, sfx = paths(args.deploy)
    variants = variant_list()
    names = args.only.split(',') if args.only else list(variants)
    unknown = [n for n in names if n not in variants]
    if unknown:
        raise SystemExit(f'unknown variants: {unknown}; known: {list(variants)}')
    calib = load_calib(IMG)
    out_models.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    meta = json.loads(variants_json.read_text()) if variants_json.exists() else {}
    if not args.rebuild:
        names = [n for n in names if not (n in meta and Path(meta[n]['tflite']).exists())]
        print(f'{len(names)} variant(s) to build (already built ones skipped; --rebuild to make all)')
    for i, name in enumerate(names):
        cfg = variants[name]
        path = out_models / f'{name}{sfx}_int8.tflite'
        t0 = time.time()
        m = build_model(cfg, keras, models, calib)
        if args.deploy:
            m = models.deploy_variant(m)
        tfl = tu.convert_int8(m, calib[:args.calib])
        path.write_bytes(tfl)
        n_bn = sum(int(l.gamma.shape[0]) for l in m.layers if isinstance(l, keras.layers.BatchNormalization))
        meta[name] = {'widths': widths_of(cfg), 'strides': list(cfg['strides']), 'head': cfg['head'],
                      'pad_mode': cfg.get('pad_mode', 'explicit'), 'blocks': len(cfg['channels']),
                      'deploy': bool(args.deploy),
                      'macs': macs(cfg), 'params_deployed': int(m.count_params()) - 3 * n_bn,
                      'tflite': str(path), 'tflite_bytes': len(tfl), 'crc32': zlib.crc32(tfl)}
        print(f'[{i + 1}/{len(names)}] {name:>12}: widths {widths_of(cfg)}  {meta[name]["macs"] / 1e6:.2f} M MAC  '
              f'{meta[name]["params_deployed"]:,} params  {len(tfl):,} B  ({time.time() - t0:.0f} s)', flush=True)
        keras.backend.clear_session()
    variants_json.write_text(json.dumps(meta, indent=1))
    print('wrote', variants_json)


def read_csv(path):
    if not path.exists():
        return {}
    with open(path, newline='') as f:
        return {r['variant']: r for r in csv.DictReader(f)}


FIELDS = ['variant', 'widths', 'strides', 'head', 'macs', 'params_deployed', 'tflite_bytes', 'latency_ms', 'min_ms',
          'max_ms', 'std_ms', 'n', 'arena_bytes', 'arena_loc', 'firmware', 'measured_at']


def cmd_bench(args):
    from mcu_run import ensure_model
    _, variants_json, sfx = paths(args.deploy)
    if not variants_json.exists():
        raise SystemExit('run "build" first' + (' --deploy' if args.deploy else ''))
    meta = json.loads(variants_json.read_text())
    names = args.only.split(',') if args.only else list(meta)
    out = None
    done = {}
    for i, name in enumerate(names):
        m = meta[name]
        path = Path(m['tflite'])
        if not path.exists() or zlib.crc32(path.read_bytes()) != m['crc32']:
            raise SystemExit(f'{path} missing or changed: run "build --only {name}{" --deploy" if args.deploy else ""}" again')
        board, info = ensure_model(args.port, path)
        variant = 'espnn' if info['esp_nn'] else 'ref'
        if out is None:
            out = OUT_RESULTS / f'latency_{variant}{sfx}.csv'
            done = read_csv(out)
        if name in done and not args.redo:
            board.close()
            print(f'[{i + 1}/{len(names)}] {name}: already measured ({done[name]["latency_ms"]} ms), skipped')
            continue
        if 'input' not in info:
            board.close()
            raise RuntimeError(f'{name}: the board has no interpreter: {info.get("model_error")}')
        b = board.bench(args.bench, timeout=120)
        board.close()
        done[name] = {'variant': name, 'widths': ' '.join(map(str, m['widths'])),
                      'strides': ' '.join(map(str, m['strides'])), 'head': m['head'], 'macs': m['macs'],
                      'params_deployed': m['params_deployed'], 'tflite_bytes': m['tflite_bytes'],
                      'latency_ms': f'{b["mean_us"] / 1000:.3f}', 'min_ms': f'{b["min_us"] / 1000:.3f}',
                      'max_ms': f'{b["max_us"] / 1000:.3f}', 'std_ms': f'{b["std_us"] / 1000:.4f}', 'n': b['n'],
                      'arena_bytes': info['arena_used_bytes'], 'arena_loc': info['arena_loc'],
                      'firmware': f'{info["firmware"]} {variant}', 'measured_at': time.strftime('%Y-%m-%d %H:%M')}
        print(f'[{i + 1}/{len(names)}] {name:>12}: {b["mean_us"] / 1000:7.3f} ms  arena {info["arena_used_bytes"]:,} B '
              f'({info["arena_loc"]})  {m["macs"] / 1e6:.2f} M MAC', flush=True)
        with open(out, 'w', newline='') as f:              # rewritten after every variant: safe to interrupt
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            for r in done.values():
                w.writerow(r)
    if out is not None:
        print('wrote', out)


def cmd_report(args):
    _, variants_json, sfx = paths(args.deploy)
    meta = json.loads(variants_json.read_text())
    rows = read_csv(OUT_RESULTS / f'latency_{args.firmware}{sfx}.csv')
    if 'base' not in rows:
        raise SystemExit('no measurement of "base" yet')
    lat0, ar0, mac0 = float(rows['base']['latency_ms']), int(rows['base']['arena_bytes']), meta['base']['macs']
    ref40, ref09 = ('29.34', '13.48') if args.deploy else ('42.79', '23.37')
    print(f'base{sfx}: {lat0:.3f} ms, arena {ar0:,} B, {mac0 / 1e6:.2f} M MAC  (trained model 40{sfx}: {ref40} ms)')
    if 'ref_09' in rows:
        print(f'ref_09{sfx}: {float(rows["ref_09"]["latency_ms"]):.3f} ms  (trained model 09{sfx}: {ref09} ms)')
    print(f'\n{"variant":>12} {"width":>5} {"ms":>8} {"saved ms":>9} {"saved MAC":>10} {"us / kMAC":>10} {"arena":>9}')
    for unit in UNITS:
        for w in WIDTHS[unit]:
            n = f'{unit}_w{w}'
            if n not in rows:
                continue
            lat, ar = float(rows[n]['latency_ms']), int(rows[n]['arena_bytes'])
            dmac = mac0 - meta[n]['macs']
            print(f'{n:>12} {w:>5} {lat:8.3f} {lat0 - lat:9.3f} {dmac:10,} '
                  f'{1000 * (lat0 - lat) / (dmac / 1000) if dmac else 0:10.2f} {ar:9,}')
    for n in ('all_x0.75', 'all_x0.5'):
        if n in rows:
            pred = lat0
            ws = meta[n]['widths']
            for u, unit in enumerate(UNITS):
                k = f'{unit}_w{ws[u]}'
                if ws[u] != widths_of(BASE)[u]:
                    pred -= (lat0 - float(rows[k]['latency_ms'])) if k in rows else float('nan')
            print(f'{n}: measured {float(rows[n]["latency_ms"]):.3f} ms, sum of single-unit savings predicts '
                  f'{pred:.3f} ms, arena {int(rows[n]["arena_bytes"]):,} B')
    extra = [n for n in SECOND_ROUND if n in rows]
    if extra:
        print(f'\n{"variant":>15} {"widths":<36} {"blocks":>6} {"ms":>8} {"vs base":>8} {"M MAC":>6} {"arena":>9}')
        for n in extra:
            lat = float(rows[n]['latency_ms'])
            print(f'{n:>15} {" ".join(map(str, meta[n]["widths"])):<36} {meta[n].get("blocks", 9):>6} {lat:8.3f} '
                  f'{lat - lat0:+8.3f} {meta[n]["macs"] / 1e6:6.2f} {int(rows[n]["arena_bytes"]):9,}')
        for n in ('all_half8', 'late_half8'):
            if n in rows:
                pred = lat0
                for u, unit in enumerate(UNITS):
                    w = meta[n]['widths'][u]
                    if w != widths_of(BASE)[u]:
                        k = f'{unit}_w{w}'
                        pred -= (lat0 - float(rows[k]['latency_ms'])) if k in rows else float('nan')
                print(f'{n}: measured {float(rows[n]["latency_ms"]):.3f} ms, sum of single-unit savings predicts {pred:.3f} ms')


def cmd_profile(args):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    sys.path.insert(0, str(PROJECT))
    from mcu_run import ensure_model, profile, op_layers
    from src import tflite_utils as tu
    _, variants_json, sfx = paths(args.deploy)
    meta = json.loads(variants_json.read_text())
    names = args.only.split(',') if args.only else ['base', 'ref_09', 'base_samepad']
    for name in names:
        path = Path(meta[name]['tflite'])
        board, info = ensure_model(args.port, path)
        variant = 'espnn' if info['esp_nn'] else 'ref'
        ops, summ = profile(board, args.n)
        board.close()
        layers = op_layers(tu.make_interpreter(path, reference_kernels=True))
        for o in ops:
            o['layer'] = layers[o['index']] if o['index'] < len(layers) else '?'
        by_op = {}
        for o in ops:
            by_op[o['op']] = by_op.get(o['op'], 0) + o['us']
        out = OUT_RESULTS / f'profile_{name}{sfx}_{variant}.json'
        out.write_text(json.dumps({'variant': name + sfx, 'firmware': f'{info["firmware"]} {variant}', 'summary': summ,
                                   'per_op_type_us': by_op, 'ops': ops}, indent=1))
        print(f'\n== {name} ({variant}): sum of operators {summ["sum_ops_us"] / 1000:.3f} ms, '
              f'Invoke with profiler {summ["invoke_us"] / 1000:.3f} ms')
        for o in ops:
            print(f'  {o["index"]:>3} {o["op"]:<18} {o["layer"]:<22} {o["us"]:9.1f} us  '
                  f'{100 * o["us"] / summ["sum_ops_us"]:5.1f}%')
        print('  per operator type (ms):', {k: round(v / 1000, 3) for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])})
        print('  wrote', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--only', help='comma-separated variant names')
    b.add_argument('--calib', type=int, default=200, help='calibration images for the INT8 conversion')
    b.add_argument('--rebuild', action='store_true', help='make again the variants that are already built')
    m = sub.add_parser('bench')
    m.add_argument('--only', help='comma-separated variant names')
    m.add_argument('--port', default='COM3')
    m.add_argument('--bench', type=int, default=50, help='timed consecutive Invokes per variant')
    m.add_argument('--redo', action='store_true', help='measure again variants already in the CSV')
    r = sub.add_parser('report')
    r.add_argument('--firmware', default='espnn', choices=['espnn', 'ref'])
    pr = sub.add_parser('profile')
    pr.add_argument('--only', help='comma-separated variant names (default: base, ref_09, base_samepad)')
    pr.add_argument('--port', default='COM3')
    pr.add_argument('--n', type=int, default=20, help='profiled Invokes per variant')
    for sp in (b, m, r, pr):
        sp.add_argument('--deploy', action='store_true',
                        help='deployment form of the variants (Rescaling folded, global pooling as MaxPool2D)')
    args = ap.parse_args()
    {'build': cmd_build, 'bench': cmd_bench, 'report': cmd_report, 'profile': cmd_profile}[args.cmd](args)


if __name__ == '__main__':
    main()
