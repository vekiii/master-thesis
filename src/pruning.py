"""Pruning of the chain-shaped EdgeDCNet9 models: structured channel pruning (notebook 55 on, described here) and
unstructured magnitude pruning (notebooks 63-66, second half of the file).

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


# ---- unstructured magnitude pruning (notebooks 63 and 64) ------------------------------------------------------------

def pointwise_layers(model):
    """Names of the 1x1 convolutions of the blocks: the only layers that are pruned (90 % of the weights)."""
    return [l.name for l in model.layers if l.name.startswith('b') and l.name.endswith('_pw')]


def magnitude_mask(w, sparsity):
    """0/1 mask that removes exactly round(sparsity * size) weights, those with the smallest absolute value."""
    flat = tf.reshape(tf.abs(w), [-1])
    rank = tf.argsort(tf.argsort(flat, stable=True), stable=True)          # 0 = smallest absolute value
    k = tf.cast(tf.round(tf.cast(sparsity, tf.float32) * tf.cast(tf.size(flat), tf.float32)), rank.dtype)
    return tf.reshape(tf.cast(rank >= k, w.dtype), tf.shape(w))


def one_shot(model, layers, sparsity):
    """Zeroes the smallest weights of `layers` at once (in place), without any training."""
    for n in layers:
        k = model.get_layer(n).kernel
        k.assign(k * magnitude_mask(k, sparsity))


def sparsity_report(model, layers):
    """Zero weights per pruned layer, in all pruned layers, and in all weights that a deployed model stores
    (kernels; the biases that come from the folded BatchNorm are not counted)."""
    zeros = {n: float(np.mean(model.get_layer(n).kernel.numpy() == 0)) for n in layers}
    kernels = [v.numpy() for l in model.layers for v in l.weights if 'kernel' in v.name]
    pruned = [model.get_layer(n).kernel.numpy() for n in layers]
    return {'per_layer': {n: round(z, 5) for n, z in zeros.items()},
            'pruned_layers': round(sum(int((w == 0).sum()) for w in pruned) / sum(w.size for w in pruned), 5),
            'all_kernels': round(sum(int((w == 0).sum()) for w in kernels) / sum(w.size for w in kernels), 5),
            'kernel_weights': int(sum(w.size for w in kernels)),
            'nonzero_kernel_weights': int(sum((w != 0).sum() for w in kernels))}


def _sparse_trainer_class():
    class SparseKDTrainer(kd._trainer_class()):
        """kd.KDTrainer whose student is pruned gradually (Zhu & Gupta 2017).

        The sparsity of every layer in `prune_layers` grows as s(t) = target * (1 - (1 - t / ramp_steps)^3); the mask is
        renewed every `every` steps and at t = ramp_steps, then it stays fixed. The student always holds the masked
        weights, so validation, the best weights and the saved model are the pruned network. `removed` keeps the last
        value of each removed weight: when the mask is renewed, a removed weight that is now larger than a remaining one
        returns with that value. Masks, removed values and the step counter are part of the checkpoint."""

        def __init__(self, student, *args, prune_layers, target_sparsity, ramp_steps, every=100, **kwargs):
            super().__init__(student, *args, **kwargs)
            self.kernels = [student.get_layer(n).kernel for n in prune_layers]
            self.target_sparsity, self.ramp_steps, self.every = float(target_sparsity), int(ramp_steps), int(every)
            self.masks = [tf.Variable(tf.ones_like(k), trainable=False, name=f'mask_{n}')
                          for n, k in zip(prune_layers, self.kernels)]
            self.removed = [tf.Variable(tf.zeros_like(k), trainable=False, name=f'removed_{n}')
                            for n, k in zip(prune_layers, self.kernels)]
            self.prune_step = tf.Variable(0, trainable=False, dtype=tf.int64, name='prune_step')

        def sparsity_at(self, step):
            p = tf.minimum(tf.cast(step, tf.float32) / float(self.ramp_steps), 1.0)
            return self.target_sparsity * (1.0 - (1.0 - p) ** 3)

        def _renew_masks(self):
            s = self.sparsity_at(self.prune_step)
            for k, m, r in zip(self.kernels, self.masks, self.removed):
                full = k + r                                   # k is 0 where removed, r is 0 where kept
                m.assign(magnitude_mask(full, s))
                r.assign(full * (1.0 - m))
                k.assign(full * m)
            return tf.constant(True)

        def train_step(self, data):
            logs = super().train_step(data)
            for k, m in zip(self.kernels, self.masks):         # the optimizer step also moved the removed weights
                k.assign(k * m)
            self.prune_step.assign_add(1)
            t = self.prune_step
            due = tf.logical_and(t <= self.ramp_steps,
                                 tf.logical_or(tf.equal(t % self.every, 0), tf.equal(t, self.ramp_steps)))
            tf.cond(due, self._renew_masks, lambda: tf.constant(False))
            n = tf.add_n([tf.reduce_sum(m) for m in self.masks])
            size = float(sum(int(np.prod(m.shape)) for m in self.masks))
            return {**logs, 'sparsity': 1.0 - n / size}

    return SparseKDTrainer


def make_sparse_trainer(student, view_params, view_logits, temperature, alpha, seed, prune_layers, target_sparsity,
                        ramp_steps, every=100, val_logits=None):
    """SparseKDTrainer around `student`; compile it with an optimizer only (as kd.make_trainer)."""
    return _sparse_trainer_class()(student, view_params, view_logits, temperature, alpha, seed, val_logits=val_logits,
                                   prune_layers=prune_layers, target_sparsity=target_sparsity, ramp_steps=ramp_steps,
                                   every=every, name='sparse_kd_trainer')


# ---- QAT that keeps the zeros of a pruned model (notebooks 65 and 66) ------------------------------------------------

def kernel_of(model, name):
    """Kernel variable of layer `name`, also inside the tfmot wrapper of a QAT model ('quant_<name>'). There the
    attribute .kernel of the wrapped layer is the fake-quantized tensor, so the variable is found by its name."""
    if name not in {l.name for l in model.layers}:
        name = 'quant_' + name
    found = [v for v in model.get_layer(name).trainable_weights if v.name.split('/')[-1] == 'kernel:0']
    if len(found) != 1:
        raise ValueError(f'{name}: expected one kernel, found {[v.name for v in found]}')
    return found[0]


def _fixed_mask_trainer_class():
    class FixedMaskKDTrainer(kd._trainer_class()):
        """kd.KDTrainer that keeps the weights that are zero at the start at zero: after every optimizer step the
        kernels of `prune_layers` are multiplied by the mask of their non-zero weights. The int8 weights are symmetric
        (zero point 0), so a zero stays exactly 0 in the fake quantization and in the .tflite file."""

        def __init__(self, student, *args, prune_layers, **kwargs):
            super().__init__(student, *args, **kwargs)
            self.kernels = [kernel_of(student, n) for n in prune_layers]
            self.masks = [tf.Variable(tf.cast(tf.not_equal(k, 0.0), k.dtype), trainable=False, name=f'mask_{n}')
                          for n, k in zip(prune_layers, self.kernels)]

        def train_step(self, data):
            logs = super().train_step(data)
            for k, m in zip(self.kernels, self.masks):
                k.assign(k * m)
            return logs

    return FixedMaskKDTrainer


def make_fixed_mask_trainer(student, view_params, view_logits, temperature, alpha, seed, prune_layers, val_logits=None):
    """FixedMaskKDTrainer around an already pruned `student` (float or QAT)."""
    return _fixed_mask_trainer_class()(student, view_params, view_logits, temperature, alpha, seed, val_logits=val_logits,
                                       prune_layers=prune_layers, name='fixed_mask_kd_trainer')


def tflite_sparsity(tflite_bytes):
    """Zeros in the 1x1 convolution weights of an INT8 .tflite file (one entry per layer, in graph order) and the gzip
    size of the file (level 9). Weights that the quantization itself rounds to 0 are counted too."""
    import gzip
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    zeros = []
    for op in interp._get_ops_details():
        if op['op_name'] == 'CONV_2D':
            w = interp.get_tensor(op['inputs'][1])
            if w.shape[1] == 1 and w.shape[2] == 1:
                zeros.append((int((w == 0).sum()), int(w.size)))
    return {'per_layer': [round(z / n, 5) for z, n in zeros],
            'pruned_layers': round(sum(z for z, _ in zeros) / sum(n for _, n in zeros), 5),
            'weights_1x1': sum(n for _, n in zeros), 'bytes': len(tflite_bytes),
            'gzip_bytes': len(gzip.compress(tflite_bytes, 9, mtime=0))}
