"""Structured channel pruning of the chain-shaped EdgeDCNet9 models (notebook 55 on).

Pruning unit: an output channel of a block's 1x1 convolution together with everything that exists only because of it:
its BN channel, the matching channel of the next depthwise convolution (+ BN) and the matching input of the next 1x1
convolution (or of the Dense head after the last block).

Importance: first-order Taylor criterion on BatchNorm (Molchanov et al. 2019). For one image the change of the loss
when a channel is removed is estimated by gamma * dL/dgamma + beta * dL/dbeta, which equals the sum over the positions
of a * dL/da (a = BN output), so it is computed per image from the activations. Importance = mean over the images of
the square. It is measured on the BN after which the channel ends (`score_layers`): the next block's dw_bn, for the
last block its own pw_bn.

Choice of the widths: every combination of the measured layer widths (results/latency_sweep, ESP32-S3, deployment
form) is a candidate; the chosen one has the smallest total importance of the removed channels among those whose
predicted latency saving reaches the target. Only measured widths are used, because the saving is not linear in the
number of channels (ESP-NN kernels: multiples of 8 are fast, and halves of 16 matter)."""
import itertools

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras

from . import augment, kd


def check_chain(model):
    layers = model.layers
    for i in range(1, len(layers)):
        if layers[i].input is not layers[i - 1].output:
            raise ValueError(f'needs a chain-shaped model; {layers[i].name} breaks it')


def blocks_of(model):
    """Block numbers present in the model, in order (e.g. 2..9 when b1 was removed)."""
    return [int(l.name[1:-3]) for l in model.layers if l.name.startswith('b') and l.name.endswith('_pw')]


def widths_of(model):
    """{block: output channels}."""
    return {b: int(model.get_layer(f'b{b}_pw').filters) for b in blocks_of(model)}


def score_layers(model):
    """{block: BN layer on which its output channels are scored}."""
    b = blocks_of(model)
    out = {k: f'b{n}_dw_bn' for k, n in zip(b, b[1:])}
    out[b[-1]] = f'b{b[-1]}_pw_bn'
    return out


def channel_scores(model, ds, view_params, view_logits, temperature, alpha, seed):
    """Taylor importance of every output channel of every block.

    ds: batches of (image float32 [0, 255], label, row), e.g. kd.eval_dataset over the train split. Every image is seen
    in one of its stored views (drawn once per row from `seed`, so the result does not depend on the order). Loss =
    the fine-tuning loss alpha * T^2 * KL + (1 - alpha) * CE; the network runs in inference mode (BN statistics fixed,
    no dropout), so the images of a batch do not influence each other.
    Returns ({block: importance (C,)}, {block: (2, C) importance on two disjoint halves of the batches}, images)."""
    names = score_layers(model)
    blocks = list(names)
    multi = keras.Model(model.input, [model.output] + [model.get_layer(names[b]).output for b in blocks])
    vp, vl = tf.constant(view_params, tf.float32), tf.constant(view_logits, tf.float32)
    view_of_row = tf.constant(np.random.default_rng(int(seed)).integers(0, view_params.shape[1], view_params.shape[0]),
                              tf.int32)
    t = float(temperature)

    @tf.function(reduce_retracing=True)
    def step(x, y, rows):
        idx = tf.stack([rows, tf.gather(view_of_row, rows)], axis=1)
        x = augment.VWWAugment.apply(x, augment.params_from_array(tf.gather_nd(vp, idx)))
        teacher = tf.gather_nd(vl, idx)
        with tf.GradientTape() as tape:
            tape.watch(x)
            outs = multi(x, training=False)
            ce, kl = kd.hinton_loss_parts(y, outs[0], teacher, t)
            loss = (alpha * kl + (1.0 - alpha) * ce) * tf.cast(tf.shape(y)[0], tf.float32)      # sum over the images
        grads = tape.gradient(loss, outs[1:])
        return [tf.reduce_sum(tf.square(tf.reduce_sum(a * g, axis=[1, 2])), axis=0) for a, g in zip(outs[1:], grads)]

    total = {b: np.zeros((2, int(o.shape[-1]))) for b, o in zip(blocks, multi.outputs[1:])}
    n = np.zeros(2)
    for i, (x, y, rows) in enumerate(ds):
        res = step(x, y, rows)
        n[i % 2] += int(x.shape[0])
        for b, r in zip(blocks, res):
            total[b][i % 2] += r.numpy()
    halves = {b: v / np.maximum(n, 1)[:, None] for b, v in total.items()}
    return {b: v.sum(0) / n.sum() for b, v in total.items()}, halves, int(n.sum())


def latency_savings(csv_path, full_widths, blocks):
    """{block: {width: saved ms}} from the measured single-layer variants 'b<k>_w<width>' (multiples of 8 only) of the
    deployment latency table; the full width saves 0. Widths that save nothing are left out."""
    t = pd.read_csv(csv_path).set_index('variant')
    base = float(t.latency_ms['base'])
    out = {}
    for b in blocks:
        out[b] = {int(full_widths[b]): 0.0}
        for v in t.index:
            if v.startswith(f'b{b}_w'):
                w = int(v.split('_w')[1])
                saved = base - float(t.latency_ms[v])
                if w % 8 == 0 and saved > 0:
                    out[b][w] = round(saved, 3)
    return out


def select_widths(scores, savings, target_ms):
    """Exact search over all combinations of measured widths: smallest summed importance of the removed channels
    (always the least important ones of a layer) with a predicted saving >= target_ms (ties: larger saving).
    scores belong to the current model, which may already be pruned: only widths up to the current ones are candidates.
    Savings and target_ms always count from the full widths, i.e. the target is cumulative over the pruning rounds.
    Returns {'widths', 'keep' (sorted channel indices), 'saving_ms', 'removed_importance'}."""
    blocks = list(savings)
    order = {b: np.argsort(scores[b], kind='stable') for b in blocks}                   # least important first
    options = []
    for b in blocks:
        c = np.concatenate([[0.0], np.cumsum(np.asarray(scores[b])[order[b]])])
        full = len(scores[b])
        options.append([(w, ms, float(c[full - w])) for w, ms in sorted(savings[b].items(), reverse=True) if w <= full])
    best = None
    for combo in itertools.product(*options):
        ms = sum(o[1] for o in combo)
        if ms + 1e-9 < target_ms:
            continue
        key = (sum(o[2] for o in combo), -ms)
        if best is None or key < best[0]:
            best = (key, combo, ms)
    if best is None:
        raise ValueError(f'no combination of the measured widths saves {target_ms} ms')
    widths = {b: o[0] for b, o in zip(blocks, best[1])}
    keep = {b: np.sort(order[b][len(order[b]) - widths[b]:]) for b in blocks}
    return {'widths': widths, 'keep': keep, 'saving_ms': round(best[2], 3), 'removed_importance': best[0][0]}


def random_keep(full_widths, widths, seed):
    """Random channels, the same number per layer (control for the criterion)."""
    rng = np.random.default_rng(seed)
    return {b: np.sort(rng.choice(full_widths[b], widths[b], replace=False)) for b in widths}


def prune_channels(model, keep, name=None):
    """A copy of the chain-shaped `model` that has only the output channels keep[block] of the listed blocks. All
    remaining weights (and BN statistics) are the trained ones. `model` is not changed."""
    check_chain(model)
    layers = model.layers
    inp = keras.Input(model.input_shape[1:], name=layers[0].name)
    x, weights, cur = inp, {}, None                      # cur: kept channels of the current tensor (None = all)
    for layer in layers[1:]:
        cfg, w = layer.get_config(), layer.get_weights()
        if isinstance(layer, keras.layers.DepthwiseConv2D):
            if cur is not None:
                w = [w[0][:, :, cur, :]] + [v[cur] for v in w[1:]]
        elif isinstance(layer, keras.layers.Conv2D):
            if cur is not None:
                w[0] = w[0][:, :, cur, :]
            cur = None
            block = int(layer.name[1:-3]) if layer.name.startswith('b') and layer.name.endswith('_pw') else None
            if block in keep:
                cur = np.asarray(keep[block], dtype=int)
                w = [w[0][..., cur]] + [v[cur] for v in w[1:]]
                cfg['filters'] = len(cur)
        elif isinstance(layer, keras.layers.BatchNormalization):
            if cur is not None:
                w = [v[cur] for v in w]
        elif isinstance(layer, keras.layers.Dense):
            if cur is not None:
                w[0] = w[0][cur]
            cur = None
        elif isinstance(layer, keras.layers.Flatten):
            if cur is not None and int(np.prod(layer.input_shape[1:-1])) != 1:
                raise ValueError('Flatten over more than one position is not supported')
        elif w:
            raise ValueError(f'layer {layer.name} ({type(layer).__name__}) with weights is not supported')
        new = layer.__class__.from_config(cfg)
        x = new(x)
        weights[new.name] = w
    out = keras.Model(inp, x, name=name or model.name)
    for layer in out.layers:
        if weights.get(layer.name):
            layer.set_weights(weights[layer.name])
    return out


def zero_channels(model, keep):
    """A copy of `model` with the original shapes in which the channels that `keep` removes are switched off (gamma =
    beta = 0 on their scoring BN). It computes exactly the function of prune_channels(model, keep): used as a check."""
    out = prune_channels(model, {})
    names = score_layers(model)
    for b, k in keep.items():
        layer = out.get_layer(names[b])
        w = layer.get_weights()
        off = np.setdiff1d(np.arange(len(w[0])), k)
        w[0][off] = 0.0
        w[1][off] = 0.0
        layer.set_weights(w)
    return out


def reestimate_bn(model, batches):
    """A copy of `model` whose BN moving statistics are the averages over `batches` (float images [0, 255]); weights
    unchanged. Only for checks before fine-tuning (fine-tuning updates the statistics anyway)."""
    out = prune_channels(model, {})
    bns = [l for l in out.layers if isinstance(l, keras.layers.BatchNormalization)]
    momenta = [l.momentum for l in bns]
    for i, x in enumerate(batches):
        for l in bns:
            l.momentum = i / (i + 1.0)                   # cumulative average
        out(x, training=True)
    for l, m in zip(bns, momenta):
        l.momentum = m
    return out
