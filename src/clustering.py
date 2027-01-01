"""Weight clustering (weight sharing) of 1x1 convolutions during KD training (notebooks 88 and 89).

A clustered layer uses only `groups` different weight values, so a weight can be stored as a short index into a table
(Han et al. 2016, Deep Compression). The table belongs to one OUTPUT CHANNEL, not to the whole layer: the INT8 models are
quantized per channel, so the packed file needs one table per channel anyway (firmware/main/packed_weights.h), and separate
centroids for every channel cost no extra flash. Folding BatchNorm into the convolution multiplies all weights of a channel
by one number and int8 rounding maps equal values to equal values, so the groups survive the conversion.

Training (straight-through, as tfmot's weight clustering): every clustered kernel has a full-precision copy. The network
always computes with the clustered kernel; the optimizer step found for it is added to the full-precision copy; then every
weight joins its nearest centroid and every centroid becomes the mean of its weights. So weights can change groups.
"""
import numpy as np
import tensorflow as tf

from src import kd


def optimal_centroids(x, groups):
    """Centroids (groups,) of the 1-D values x with the smallest possible squared error (exact k-means by dynamic
    programming, so the start does not depend on an initialization). Fewer distinct values than groups: the last one
    is repeated."""
    x = np.sort(np.asarray(x, np.float64))
    n = len(x)
    if n <= groups:
        return np.concatenate([x, np.full(groups - n, x[-1])])
    s1, s2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])
    i, j = np.arange(n)[:, None], np.arange(1, n + 1)[None, :]           # segment x[i:j]
    with np.errstate(divide='ignore', invalid='ignore'):
        cost = np.where(j > i, s2[j] - s2[i] - (s1[j] - s1[i]) ** 2 / (j - i), np.inf)
    best = cost[0]                                                       # best[j-1]: first j values in one segment
    cut = []
    for _ in range(groups - 1):
        prev = np.concatenate([[np.inf], best[:-1]])                     # prev[i]: first i values in the used segments
        total = prev[:, None] + cost
        cut.append(total.argmin(0))
        best = total.min(0)
    edges = [n]
    for c in reversed(cut):
        edges.append(int(c[edges[-1] - 1]))
    edges = [0] + edges[::-1]
    return np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def _matrix(kernel):
    """Kernel (1, 1, inputs, channels) as (inputs, channels)."""
    return tf.reshape(kernel, (kernel.shape[2], kernel.shape[3]))


def nearest(w, c):
    """Index of the nearest centroid: w (inputs, channels), c (groups, channels) -> (inputs, channels)."""
    return tf.argmin(tf.abs(w[None] - c[:, None]), axis=0, output_type=tf.int32)


def pick(c, a):
    """Centroid value of every weight (inputs, channels)."""
    return tf.transpose(tf.gather(tf.transpose(c), tf.transpose(a), batch_dims=1))


def means(w, a, c):
    """Mean of the weights of every group; an empty group keeps its old centroid."""
    member = tf.one_hot(a, c.shape[0], axis=0, dtype=w.dtype)            # (groups, inputs, channels)
    count = tf.reduce_sum(member, axis=1)
    return tf.where(count > 0, tf.reduce_sum(member * w[None], axis=1) / tf.maximum(count, 1.0), c)


def initial_centroids(model, layers, groups):
    """{layer: (groups, channels) float32} from the current weights."""
    return {n: np.stack([optimal_centroids(col, groups) for col in _matrix(model.get_layer(n).kernel).numpy().T],
                        axis=1).astype(np.float32) for n in layers}


def one_shot(model, centroids):
    """Replaces every weight by its nearest centroid at once (in place), without any training."""
    for n, c in centroids.items():
        k = model.get_layer(n).kernel
        k.assign(tf.reshape(pick(c, nearest(_matrix(k), c)), k.shape))


def cluster_report(model, layers, groups):
    """Groups really used per channel, and the weight bytes before / after packing (scripts/pack_weights.py format)."""
    bits = max(1, int(np.ceil(np.log2(groups))))
    per_layer, dense, packed = {}, 0, 0
    for n in layers:
        w = _matrix(model.get_layer(n).kernel).numpy()
        used = [len(np.unique(col)) for col in w.T]
        size = 4 + w.shape[1] * (2 ** bits + (w.shape[0] * bits + 7) // 8)
        per_layer[n] = {'weights': int(w.size), 'channels': int(w.shape[1]), 'max_values_per_channel': int(max(used)),
                        'mean_values_per_channel': round(float(np.mean(used)), 2), 'bytes_int8': int(w.size),
                        'bytes_packed': size}
        dense, packed = dense + int(w.size), packed + size
    return {'groups': int(groups), 'bits': bits, 'per_layer': per_layer, 'bytes_int8': dense, 'bytes_packed': packed}


def _cluster_trainer_class():
    import tf_keras as keras

    class ClusterKDTrainer(kd._trainer_class()):
        """kd.KDTrainer whose student has clustered kernels in `cluster_layers` (see the module text). The student always
        holds the clustered weights, so validation, the best weights and the saved model are the clustered network.
        The full-precision copies, centroids and group indices are part of the checkpoint. Logged: 'switched', the
        share of the clustered weights that change their group per step."""

        def __init__(self, student, *args, cluster_layers, groups, **kwargs):
            super().__init__(student, *args, **kwargs)
            self.kernels = [student.get_layer(n).kernel for n in cluster_layers]
            start = initial_centroids(student, cluster_layers, groups)
            self.latent = [tf.Variable(_matrix(k), trainable=False, name=f'latent_{n}')
                           for n, k in zip(cluster_layers, self.kernels)]
            self.centroids = [tf.Variable(start[n], trainable=False, name=f'centroids_{n}') for n in cluster_layers]
            self.groups_of = [tf.Variable(nearest(w, c), trainable=False, name=f'groups_{n}')
                              for n, w, c in zip(cluster_layers, self.latent, self.centroids)]
            self.switched = keras.metrics.Mean(name='switched')
            self.n_clustered = float(sum(int(np.prod(w.shape)) for w in self.latent))
            one_shot(student, start)

        @property
        def metrics(self):
            return super().metrics + [self.switched]

        def train_step(self, data):
            before = [tf.identity(k) for k in self.kernels]
            logs = super().train_step(data)                                  # gradient at the clustered weights
            moved = []
            for k, b, w, c, g in zip(self.kernels, before, self.latent, self.centroids, self.groups_of):
                full = w + _matrix(k - b)                                    # the same step for the full copy
                a = nearest(full, c)
                new = means(full, a, c)
                moved.append(tf.reduce_sum(tf.cast(tf.not_equal(a, g), tf.float32)))
                w.assign(full)
                c.assign(new)
                g.assign(a)
                k.assign(tf.reshape(pick(new, a), k.shape))
            self.switched.update_state(tf.add_n(moved) / self.n_clustered)
            return {**logs, 'switched': self.switched.result()}

        def test_step(self, data):
            return {k: v for k, v in super().test_step(data).items() if k != 'switched'}

    return ClusterKDTrainer


def make_cluster_trainer(student, view_params, view_logits, temperature, alpha, seed, cluster_layers, groups,
                         val_logits=None):
    """ClusterKDTrainer around `student` (its kernels are clustered at once); compile it with an optimizer only."""
    return _cluster_trainer_class()(student, view_params, view_logits, temperature, alpha, seed, val_logits=val_logits,
                                    cluster_layers=cluster_layers, groups=groups, name='cluster_kd_trainer')
