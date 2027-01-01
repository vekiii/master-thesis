"""Packs the weights of clustered 1x1 convolutions of an INT8 .tflite: a smaller file in flash for the "packed" firmware.

A clustered layer has only a few different weight values, so each weight can be stored as a 1-7 bit index into a small
table (one table per output channel, because the models are quantized per channel; format: firmware/main/packed_weights.h).
The firmware build "packed" expands these weights into the tensor arena at every Invoke and then runs the regular
ESP-NN kernel, so the outputs are those of the unpacked model. Packing is lossless.

  python scripts/pack_weights.py <model.tflite>                 a model that was TRAINED with clustering
      -> <model>_packed.tflite + .json
  python scripts/pack_weights.py <model.tflite> --cluster 16    cost measurement WITHOUT training: first groups the
      -> <model>_cl16.tflite          (ordinary INT8 file)      weights of each layer (k-means, one set of centroids per
         <model>_cl16_packed.tflite + .json                     layer), which damages the accuracy. Flash, latency and
                                                                arena do not depend on the weight values, so these two
                                                                files are only for measuring them.
  --layers N   the last N 1x1 convolutions (default 3: blocks b7-b9 of EdgeDCNet9)

A layer that packing would not make smaller stays as it is. The packed file has no tensor names (scripts/strip_names.py) and runs only on the "packed" firmware:
  python scripts/mcu_run.py --flash-firmware packed
  python scripts/mcu_run.py <model>_cl16_packed.tflite --limit 50        outputs compared with the unpacked file
  python scripts/mcu_run.py <model>_cl16_packed.tflite --bench-only
The Python interpreter cannot read it; PC accuracy comes from the unpacked file (identical outputs).
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import common  # noqa: F401  (environment variables, project path)
from strip_names import differences, pack, unpack

CONV_2D = 3                          # BuiltinOperator
VERSION, METADATA = 1, b'PACKED_WEIGHTS'


def pointwise_layers(model):
    """[(filter tensor index, layer name)] of the 1x1 convolutions, in graph order."""
    graph, out = model.subgraphs[0], []
    for op in graph.operators:
        code = model.operatorCodes[op.opcodeIndex]
        if max(code.builtinCode, code.deprecatedBuiltinCode) != CONV_2D:
            continue
        t = graph.tensors[op.inputs[1]]
        if list(t.shape[1:3]) == [1, 1]:
            name = (graph.tensors[op.outputs[0]].name or b'').decode().split(';')[0].split('/')
            out.append((int(op.inputs[1]), name[1] if len(name) > 1 else name[0]))
    return out


def weights(model, index):
    """int8 weights (channels, weights per channel) of a per-channel quantized filter."""
    t = model.subgraphs[0].tensors[index]
    return np.frombuffer(bytes(model.buffers[t.buffer].data), np.int8).reshape(t.shape[0], -1)


def group(q, scale, k, iterations=50):
    """k-means on the real weights of one layer (centroids start evenly spaced, as in tfmot's linear initialization),
    then back to int8 with the scale of each channel. Returns int8 weights with at most k values per channel."""
    w = q * np.asarray(scale, np.float64)[:, None]
    c = np.linspace(w.min(), w.max(), k)
    for _ in range(iterations):
        a = np.abs(w[..., None] - c).argmin(-1)
        new = np.array([w[a == i].mean() if (a == i).any() else c[i] for i in range(k)])
        if np.allclose(new, c, rtol=0, atol=1e-9):
            break
        c = new
    a = np.abs(w[..., None] - c).argmin(-1)
    return np.clip(np.round(c[a] / np.asarray(scale, np.float64)[:, None]), -127, 127).astype(np.int8)


def encode(q):
    """Packed buffer of int8 weights (channels, n). Returns (bytes, bits, most values in one channel)."""
    values = [np.unique(row) for row in q]
    most = max(len(v) for v in values)
    bits = max(1, int(np.ceil(np.log2(most))))
    if bits > 7:
        raise SystemExit(f'a layer has {most} different weights in one channel: not clustered (see --cluster)')
    tables = np.array([np.pad(v, (0, 2 ** bits - len(v)), mode='edge') for v in values], np.int8)
    idx = np.array([np.searchsorted(v, row) for v, row in zip(values, q)], np.uint8)
    b = ((idx[..., None] >> np.arange(bits)) & 1).reshape(len(q), -1)            # lowest bit first
    rows = np.packbits(b, axis=1, bitorder='little')
    head = bytes([VERSION, bits]) + len(q).to_bytes(2, 'little')
    return head + tables.tobytes() + rows.tobytes(), bits, most


def decode(buf, n):
    """Inverse of encode, written independently of the firmware code (reference for the tests)."""
    bits, channels = buf[1], int.from_bytes(buf[2:4], 'little')
    d = np.frombuffer(buf, np.uint8, offset=4)
    tables = d[:channels << bits].view(np.int8).reshape(channels, -1)
    b = np.unpackbits(d[channels << bits:].reshape(channels, -1), axis=1, bitorder='little')[:, :n * bits]
    idx = (b.reshape(channels, n, bits) << np.arange(bits)).sum(-1)
    return np.take_along_axis(tables, idx, axis=1)


def set_buffer(model, index, data):
    model.buffers[model.subgraphs[0].tensors[index].buffer].data = np.frombuffer(data, np.uint8)


def nameless_size(model):
    m = unpack(pack(model))
    for t in m.subgraphs[0].tensors:
        t.name = None
    return len(pack(m))


def main():
    from tensorflow.lite.python import schema_py_generated as schema
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tflite')
    ap.add_argument('--cluster', type=int, help='group the weights first (untrained, only to measure the cost)')
    ap.add_argument('--layers', type=int, default=3, help='last N 1x1 convolutions (default 3)')
    ap.add_argument('--out-dir', help='write there instead of next to the model')
    args = ap.parse_args()

    src = Path(args.tflite)
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    original = src.read_bytes()
    model = unpack(original)
    layers = pointwise_layers(model)[-args.layers:]
    buffers = [model.subgraphs[0].tensors[i].buffer for i, _ in layers]
    assert len(set(buffers)) == len(layers) and not any(
        t.buffer in buffers and i not in [x for x, _ in layers] for i, t in enumerate(model.subgraphs[0].tensors)), \
        'a weight buffer is shared with another tensor'

    plain = src
    if args.cluster:
        for i, _ in layers:
            set_buffer(model, i, group(weights(model, i), model.subgraphs[0].tensors[i].quantization.scale,
                                       args.cluster).tobytes())
        plain = out_dir / f'{src.stem}_cl{args.cluster}.tflite'
        buf = pack(model)
        bad = [d for d in differences(unpack(original), unpack(buf))
               if d not in [f'model.buffers[{b}].data' for b in buffers]]
        assert not bad, bad[:5]
        plain.write_bytes(buf)

    size_plain = nameless_size(model)
    report = []
    for i, name in layers:
        q = weights(model, i)
        data, bits, most = encode(q)
        assert np.array_equal(decode(data, q.shape[1]), q), name
        use = len(data) < q.size                 # many groups and few weights per channel: the tables cost more
        if use:
            set_buffer(model, i, data)
        report.append({'layer': name, 'tensor': i, 'weights': int(q.size), 'channels': int(q.shape[0]), 'bits': bits,
                       'max_values_per_channel': most, 'bytes_before': int(q.size), 'bytes_packed': len(data),
                       'packed': use})
    done = [r for r in report if r['packed']]
    if not done:
        raise SystemExit('packing would not make any of these layers smaller: nothing to pack (is the model clustered?)')
    meta = schema.MetadataT()
    meta.name, meta.buffer = METADATA, len(model.buffers)
    b = schema.BufferT()
    b.data = np.frombuffer(np.array([r['tensor'] for r in done], '<i4').tobytes(), np.uint8)
    model.buffers.append(b)
    model.metadata = (model.metadata or []) + [meta]
    for t in model.subgraphs[0].tensors:
        t.name = None
    packed = pack(model)
    dst = out_dir / f'{plain.stem}_packed.tflite'
    dst.write_bytes(packed)
    plain_bytes = plain.read_bytes()
    info = {'model': dst.stem, 'source': src.name, 'unpacked_file': plain.name,
            'clustered_without_training': bool(args.cluster), 'groups': args.cluster, 'layers': report,
            'tflite_bytes_source': len(original), 'tflite_bytes_without_names': size_plain, 'tflite_bytes': len(packed),
            'gzip_bytes_source': len(gzip.compress(original, 9, mtime=0)),
            'gzip_bytes_unpacked': len(gzip.compress(plain_bytes, 9, mtime=0)),
            'gzip_bytes': len(gzip.compress(packed, 9, mtime=0)),
            'largest_unpacked_layer_bytes': max(r['bytes_before'] for r in done)}
    dst.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    if args.cluster:
        print(f'{plain.name}: weights grouped WITHOUT training, only for measuring the cost')
    for r in report:
        print(f'  {r["layer"]:<14} {r["weights"]:>6} weights, {r["bits"]} bits: {r["bytes_before"]:>6} B -> '
              f'{r["bytes_packed"]:>6} B' + ('' if r['packed'] else '  (larger: left unpacked)'))
    print(f'{dst.name}\n  {len(original):,} B, without names {size_plain:,} B -> packed {len(packed):,} B '
          f'({100 * (len(packed) / size_plain - 1):+.1f} %)')


if __name__ == '__main__':
    main()
