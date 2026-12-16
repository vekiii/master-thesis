"""Knowledge distillation with precomputed teacher outputs.

The teacher (MobileNetV2, 160x160) and the student (96x96) must see the same augmented image. Instead of running
the teacher during every training step, K augmentation "views" are drawn once per training image (5 parameters
each, see augment.PARAM_NAMES) and the teacher's logits for every view are computed once (notebook 11). During
distillation each image picks one of its K views per epoch, the stored parameters are applied to the 96x96 image
and the stored teacher logits are the soft targets.

Stored arrays (rows in the order of vww_96 id_train.npy, i.e. sorted by image_id):
  aug_params.npy    (N, K, 5) float32   augmentation parameters of every view
  logits.npy        (N, K, 2) float32   teacher logits of every view
  logits_clean.npy  (N, 2)    float32   teacher logits of the unaugmented image
  image_id.npy      (N,)                image ids (= id_train.npy)
  val_logits_clean.npy (N_val, 2)       teacher logits of the unaugmented val images, rows in id_val.npy order
                                        (computed once by notebook 12b, `split_logits`), for the val KD loss

Teacher assistant (TAKD, notebook 19): the same files for a 96x96 model (`array_targets`), computed for the same view
parameters (aug_params.npy copied from the teacher's folder), so any KD run can use either set of targets.

Attention transfer (AT, Zagoruyko & Komodakis 2017; notebooks 21-22): besides its logits the teacher gives one
attention map per chosen layer (mean over channels of the squared activations), resized to the student's map size
and L2-normalized. The maps of the same 32 views are stored like the logits (`compute_at_targets`):
  at_maps.npy        (N, K, D) float16  concatenated maps of every view (D = sum of size^2 over the layers)
  at_maps_clean.npy  (N, D)    float16  maps of the unaugmented image
  val_at_maps_clean.npy (N_val, D) float16  maps of the clean val images (val loss)
and the distillation trainer adds beta/2 * sum over layers of mean((student map - teacher map)^2) to the KD loss.
"""
import os
import time

import numpy as np
import tensorflow as tf

from . import augment
from .vww_data import TFRECORD_FEATURES, AUTOTUNE


def _parse_with_id(record):
    ex = tf.io.parse_single_example(record, TFRECORD_FEATURES)
    return ex['image'], tf.cast(ex['label'], tf.int32), ex['image_id']


def shard_dataset(path, size=160, batch_size=256):
    """One TFRecord shard -> batches of (image uint8 (B, size, size, 3), label int32, image_id int64), file order."""
    def decode(jpeg, label, image_id):
        img = tf.ensure_shape(tf.io.decode_jpeg(jpeg, channels=3), (size, size, 3))
        return img, label, image_id
    ds = tf.data.TFRecordDataset([path]).map(_parse_with_id, num_parallel_calls=AUTOTUNE)
    return ds.map(decode, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


def teacher_functions(teacher):
    """(clean_fn, view_fn): teacher logits of a uint8 batch, and of the batch augmented with given parameter rows."""
    spec_x = tf.TensorSpec([None, None, None, 3], tf.uint8)

    @tf.function(input_signature=[spec_x])
    def clean_fn(x):
        return teacher(tf.cast(x, tf.float32), training=False)

    @tf.function(input_signature=[spec_x, tf.TensorSpec([None, 5], tf.float32)])
    def view_fn(x, p):
        return teacher(augment.VWWAugment.apply(x, augment.params_from_array(p)), training=False)

    return clean_fn, view_fn


def shard_targets(clean_fn, view_fn, path, id_index, labels_index, params, size=160, batch_size=256):
    """Teacher outputs for every image of one shard.

    id_index: sorted image ids of the train split (row order of the stored arrays); labels_index: their labels;
    params: (N, K, 5) view parameters. Returns (rows (n,), clean logits (n, 2), view logits (n, K, 2))."""
    k = params.shape[1]
    rows_all, clean_all, views_all = [], [], []
    for x, y, ids in shard_dataset(path, size, batch_size):
        ids = ids.numpy()
        rows = np.searchsorted(id_index, ids)
        if np.any(rows >= len(id_index)) or np.any(id_index[np.minimum(rows, len(id_index) - 1)] != ids):
            raise ValueError(f'{os.path.basename(path)}: image ids not in the train split')
        if np.any(labels_index[rows] != y.numpy()):
            raise ValueError(f'{os.path.basename(path)}: labels differ from the 96x96 train split')
        clean = clean_fn(x).numpy()
        views = np.stack([view_fn(x, params[rows, j]).numpy() for j in range(k)], axis=1)
        rows_all.append(rows)
        clean_all.append(clean)
        views_all.append(views)
    return (np.concatenate(rows_all), np.concatenate(clean_all).astype(np.float32),
            np.concatenate(views_all).astype(np.float32))


def compute_targets(teacher, shard_files, id_index, labels_index, params, parts_dir, size=160, batch_size=256):
    """Runs shard_targets for every shard; each finished shard is saved to parts_dir (resumable: finished shards are
    skipped on a rerun). Returns (clean logits (N, 2), view logits (N, K, 2)) in id_index order."""
    os.makedirs(parts_dir, exist_ok=True)
    clean_fn, view_fn = teacher_functions(teacher)
    n, k = params.shape[:2]
    t0, done_now = time.time(), 0
    for i, path in enumerate(shard_files):
        part = os.path.join(parts_dir, os.path.basename(path).replace('.tfrecord', '.npz'))
        if os.path.exists(part):
            continue
        t1 = time.time()
        rows, clean, views = shard_targets(clean_fn, view_fn, path, id_index, labels_index, params, size,
                                           batch_size)
        tmp = part + '.tmp.npz'
        np.savez(tmp, rows=rows, clean=clean, views=views)
        os.replace(tmp, part)
        done_now += 1
        left = sum(not os.path.exists(os.path.join(parts_dir, os.path.basename(f).replace('.tfrecord', '.npz')))
                   for f in shard_files)
        per = (time.time() - t0) / done_now
        print(f'shard {i + 1}/{len(shard_files)}: {len(rows)} images in {time.time() - t1:.0f} s; '
              f'{left} shards left, ETA {left * per / 60:.0f} min', flush=True)

    clean_all = np.full((n, 2), np.nan, np.float32)
    views_all = np.full((n, k, 2), np.nan, np.float32)
    for path in shard_files:
        z = np.load(os.path.join(parts_dir, os.path.basename(path).replace('.tfrecord', '.npz')))
        clean_all[z['rows']] = z['clean']
        views_all[z['rows']] = z['views']
    missing = int(np.isnan(clean_all[:, 0]).sum())
    if missing:
        raise ValueError(f'{missing} train images have no teacher outputs (shards missing?)')
    return clean_all, views_all


def array_targets(model, x, params, parts_dir, chunk=8192, batch_size=512):
    """Logits of a model with the student's input (96x96, e.g. the teacher assistant) for every stored view of every
    image of the in-memory uint8 array x (N, H, W, 3), rows in the order of params (N, K, 5).

    The view parameters are applied to the 96x96 image exactly as in KDTrainer.train_step (float32 pixels ->
    VWWAugment.apply), so the soft target describes the very image the student sees. Chunks of `chunk` images are
    saved to parts_dir and skipped on a rerun (resumable). Returns (clean logits (N, 2), view logits (N, K, 2))."""
    os.makedirs(parts_dir, exist_ok=True)
    spec_x = tf.TensorSpec([None, None, None, 3], tf.uint8)

    @tf.function(input_signature=[spec_x])
    def clean_fn(xb):
        return model(tf.cast(xb, tf.float32), training=False)

    @tf.function(input_signature=[spec_x, tf.TensorSpec([None, 5], tf.float32)])
    def view_fn(xb, p):
        return model(augment.VWWAugment.apply(tf.cast(xb, tf.float32), augment.params_from_array(p)), training=False)

    n, k = params.shape[:2]
    if len(x) != n:
        raise ValueError(f'{len(x)} images but {n} rows of view parameters')
    clean_all = np.full((n, 2), np.nan, np.float32)
    views_all = np.full((n, k, 2), np.nan, np.float32)
    starts = list(range(0, n, chunk))
    t0, done_now = time.time(), 0
    for c, s in enumerate(starts):
        e = min(s + chunk, n)
        part = os.path.join(parts_dir, f'rows_{s:06d}_{e:06d}.npz')
        if not os.path.exists(part):
            t1 = time.time()
            cl, vw = [], []
            for b in range(s, e, batch_size):
                xb = tf.constant(x[b:min(b + batch_size, e)])
                cl.append(clean_fn(xb).numpy())
                vw.append(np.stack([view_fn(xb, params[b:min(b + batch_size, e), j]).numpy() for j in range(k)],
                                   axis=1))
            tmp = part + '.tmp.npz'
            np.savez(tmp, clean=np.concatenate(cl).astype(np.float32), views=np.concatenate(vw).astype(np.float32))
            os.replace(tmp, part)
            done_now += 1
            left = sum(not os.path.exists(os.path.join(parts_dir, f'rows_{a:06d}_{min(a + chunk, n):06d}.npz'))
                       for a in starts)
            per = (time.time() - t0) / done_now
            print(f'chunk {c + 1}/{len(starts)}: rows {s}-{e} in {time.time() - t1:.0f} s; {left} chunks left, '
                  f'ETA {left * per / 60:.1f} min', flush=True)
        z = np.load(part)
        clean_all[s:e] = z['clean']
        views_all[s:e] = z['views']
    missing = int(np.isnan(clean_all[:, 0]).sum() + np.isnan(views_all[..., 0]).any(axis=1).sum())
    if missing:
        raise ValueError(f'{missing} rows have no outputs (parts missing or incomplete?)')
    return clean_all, views_all


def softmax(z, t=1.0):
    z = np.asarray(z, np.float64) / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# ---- Attention transfer (Zagoruyko & Komodakis 2017), notebooks 21-22 ------------------------------------------------

# Layer pairs at the ends of the student's last three resolution stages (09 at 96x96) and the teacher layers at the
# same relative depth / image grid (MobileNetV2 1.0 at 160x160). The teacher map is resized to the student's size.
AT_STUDENT_LAYERS = ('b5_pw_relu6', 'b7_pw_relu6', 'b9_pw_relu6')      # 12x12x32, 6x6x64, 3x3x128
AT_TEACHER_LAYERS = ('block_5_add', 'block_12_add', 'out_relu')        # 20x20x32, 10x10x96, 5x5x1280
AT_SIZES = (12, 6, 3)


def attention_map(f, size=None):
    """AT map of a feature batch (B, H, W, C): mean over channels of the squared activations (p = 2), resized to
    size x size with area interpolation if size is given and differs, flattened and L2-normalized -> (B, size^2)."""
    a = tf.reduce_mean(tf.square(tf.cast(f, tf.float32)), axis=-1, keepdims=True)
    if size is not None and a.shape[1] != size:
        if a.shape[1] % size == 0:      # integer factor (student maps, notebook 33 on): average pooling = area resize,
            k = a.shape[1] // size      # and it has a gradient (ResizeArea has none)
            a = tf.nn.avg_pool2d(a, k, k, 'VALID')
        else:                           # teacher maps (notebook 21), e.g. 20x20 -> 12x12
            a = tf.image.resize(a, (size, size), method='area')
    a = tf.reshape(a, (tf.shape(a)[0], -1))
    return tf.math.l2_normalize(a, axis=1)


def at_loss(student_maps, teacher_maps, sizes):
    """Sum over the layers of mean((student map - teacher map)^2) over the batch and the map positions (the
    reference implementation of Zagoruyko & Komodakis: (at(x) - at(y)).pow(2).mean() per layer). Maps are
    concatenated along axis 1 in the order of `sizes`."""
    total, o = 0.0, 0
    for size in sizes:
        d = size * size
        total += tf.reduce_mean(tf.square(student_maps[:, o:o + d] - teacher_maps[:, o:o + d]))
        o += d
    return total


def teacher_at_functions(teacher, layers=AT_TEACHER_LAYERS, sizes=AT_SIZES):
    """(clean_fn, view_fn) like teacher_functions, but both return (logits (B, 2), maps (B, sum size^2)): one pass
    through the teacher gives its logits and the attention maps of `layers` (inside the nested backbone)."""
    import tf_keras as keras
    backbone = next(l for l in teacher.layers if isinstance(l, keras.Model))
    i = teacher.layers.index(backbone)
    pre, post = teacher.layers[1:i], teacher.layers[i + 1:]
    feat = keras.Model(backbone.input, [backbone.get_layer(n).output for n in layers] + [backbone.output])

    def run(x):
        for layer in pre:
            x = layer(x)
        outs = feat(x, training=False)
        h = outs[-1]
        for layer in post:
            h = layer(h, training=False)
        maps = tf.concat([attention_map(f, s) for f, s in zip(outs[:-1], sizes)], axis=1)
        return h, maps

    spec_x = tf.TensorSpec([None, None, None, 3], tf.uint8)

    @tf.function(input_signature=[spec_x])
    def clean_fn(x):
        return run(tf.cast(x, tf.float32))

    @tf.function(input_signature=[spec_x, tf.TensorSpec([None, 5], tf.float32)])
    def view_fn(x, p):
        return run(augment.VWWAugment.apply(x, augment.params_from_array(p)))

    return clean_fn, view_fn


def compute_at_targets(teacher, shard_files, id_index, labels_index, params, parts_dir, layers=AT_TEACHER_LAYERS,
                       sizes=AT_SIZES, size=160, batch_size=256):
    """Like compute_targets, with the attention maps: for every view of every training image the teacher's logits
    and maps. Finished shards are saved to parts_dir (resumable). Returns (clean logits (N, 2), view logits
    (N, K, 2), clean maps (N, D) float16, view maps (N, K, D) float16) in id_index order."""
    os.makedirs(parts_dir, exist_ok=True)
    clean_fn, view_fn = teacher_at_functions(teacher, layers, sizes)
    n, k = params.shape[:2]
    dim = sum(s * s for s in sizes)
    part_of = lambda path: os.path.join(parts_dir, os.path.basename(path).replace('.tfrecord', '.npz'))
    t0, done_now = time.time(), 0
    for i, path in enumerate(shard_files):
        if os.path.exists(part_of(path)):
            continue
        t1 = time.time()
        rows_all, cl_all, cm_all, vl_all, vm_all = [], [], [], [], []
        for x, y, ids in shard_dataset(path, size, batch_size):
            ids = ids.numpy()
            rows = np.searchsorted(id_index, ids)
            if np.any(rows >= len(id_index)) or np.any(id_index[np.minimum(rows, len(id_index) - 1)] != ids):
                raise ValueError(f'{os.path.basename(path)}: image ids not in the train split')
            if np.any(labels_index[rows] != y.numpy()):
                raise ValueError(f'{os.path.basename(path)}: labels differ from the 96x96 train split')
            cl, cm = clean_fn(x)
            vl, vm = [], []
            for j in range(k):
                a, b = view_fn(x, params[rows, j])
                vl.append(a.numpy())
                vm.append(b.numpy().astype(np.float16))
            rows_all.append(rows)
            cl_all.append(cl.numpy())
            cm_all.append(cm.numpy().astype(np.float16))
            vl_all.append(np.stack(vl, axis=1))
            vm_all.append(np.stack(vm, axis=1))
        tmp = part_of(path) + '.tmp.npz'
        np.savez(tmp, rows=np.concatenate(rows_all), clean=np.concatenate(cl_all).astype(np.float32),
                 clean_maps=np.concatenate(cm_all), views=np.concatenate(vl_all).astype(np.float32),
                 view_maps=np.concatenate(vm_all))
        os.replace(tmp, part_of(path))
        done_now += 1
        left = sum(not os.path.exists(part_of(f)) for f in shard_files)
        per = (time.time() - t0) / done_now
        print(f'shard {i + 1}/{len(shard_files)}: {sum(len(r) for r in rows_all)} images in {time.time() - t1:.0f} s; '
              f'{left} shards left, ETA {left * per / 60:.0f} min', flush=True)

    clean_l = np.full((n, 2), np.nan, np.float32)
    views_l = np.full((n, k, 2), np.nan, np.float32)
    clean_m = np.zeros((n, dim), np.float16)
    views_m = np.zeros((n, k, dim), np.float16)
    for path in shard_files:
        z = np.load(part_of(path))
        clean_l[z['rows']], views_l[z['rows']] = z['clean'], z['views']
        clean_m[z['rows']], views_m[z['rows']] = z['clean_maps'], z['view_maps']
    missing = int(np.isnan(clean_l[:, 0]).sum())
    if missing:
        raise ValueError(f'{missing} train images have no teacher outputs (shards missing?)')
    return clean_l, views_l, clean_m, views_m


def split_at_targets(teacher, split_dir, id_index, labels_index, layers=AT_TEACHER_LAYERS, sizes=AT_SIZES,
                     size=160, batch_size=256):
    """Like split_logits, with the maps: (logits (N, 2), maps (N, D) float16) of the clean images of one split."""
    import glob
    clean_fn, _ = teacher_at_functions(teacher, layers, sizes)
    dim = sum(s * s for s in sizes)
    logits = np.full((len(id_index), 2), np.nan, np.float32)
    maps = np.zeros((len(id_index), dim), np.float16)
    for path in sorted(glob.glob(os.path.join(split_dir, '*.tfrecord'))):
        for x, y, ids in shard_dataset(path, size, batch_size):
            ids = ids.numpy()
            rows = np.searchsorted(id_index, ids)
            if np.any(rows >= len(id_index)) or np.any(id_index[np.minimum(rows, len(id_index) - 1)] != ids):
                raise ValueError(f'{os.path.basename(path)}: image ids not in the split')
            if np.any(labels_index[rows] != y.numpy()):
                raise ValueError(f'{os.path.basename(path)}: labels differ from the 96x96 split')
            a, b = clean_fn(x)
            logits[rows], maps[rows] = a.numpy(), b.numpy().astype(np.float16)
    missing = int(np.isnan(logits[:, 0]).sum())
    if missing:
        raise ValueError(f'{missing} images of the split have no teacher outputs')
    return logits, maps


# ---- Distillation training (notebook 12 and later) ----------------------------------------------------------------

def load_targets(kd_dir, id_train):
    """(view params (N, K, 5), view logits (N, K, 2)) from notebook 11, checked against the 96x96 train ids."""
    ids = np.load(os.path.join(kd_dir, 'image_id.npy'))
    if not np.array_equal(ids, id_train):
        raise ValueError('teacher outputs and the 96x96 train split have different image ids / order')
    params = np.load(os.path.join(kd_dir, 'aug_params.npy'))
    logits = np.load(os.path.join(kd_dir, 'logits.npy'))
    if params.shape[:2] != logits.shape[:2] or params.shape[0] != len(ids):
        raise ValueError(f'shape mismatch: params {params.shape}, logits {logits.shape}, ids {ids.shape}')
    return params, logits


def split_logits(teacher, split_dir, id_index, labels_index, size=160, batch_size=256):
    """Teacher logits of the unaugmented images of one split (all TFRecord shards in split_dir), returned in the row
    order of id_index (sorted image ids of the 96x96 split); labels are checked against labels_index."""
    import glob
    clean_fn, _ = teacher_functions(teacher)
    out = np.full((len(id_index), 2), np.nan, np.float32)
    for path in sorted(glob.glob(os.path.join(split_dir, '*.tfrecord'))):
        for x, y, ids in shard_dataset(path, size, batch_size):
            ids = ids.numpy()
            rows = np.searchsorted(id_index, ids)
            if np.any(rows >= len(id_index)) or np.any(id_index[np.minimum(rows, len(id_index) - 1)] != ids):
                raise ValueError(f'{os.path.basename(path)}: image ids not in the split')
            if np.any(labels_index[rows] != y.numpy()):
                raise ValueError(f'{os.path.basename(path)}: labels differ from the 96x96 split')
            out[rows] = clean_fn(x).numpy()
    missing = int(np.isnan(out[:, 0]).sum())
    if missing:
        raise ValueError(f'{missing} images of the split have no teacher outputs')
    return out


def eval_dataset(x, y, batch_size):
    """Fixed-order, unaugmented batches of (image float32 [0, 255], label int32, row int32) for the val KD loss."""
    with tf.device('/CPU:0'):
        images = tf.constant(x)
        labels = tf.constant(y, dtype=tf.int32)
    n = int(labels.shape[0])
    ds = tf.data.Dataset.range(n).batch(batch_size)
    ds = ds.map(lambda i: (tf.cast(tf.gather(images, i), tf.float32), tf.gather(labels, i), tf.cast(i, tf.int32)),
                num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def train_dataset(x, y, batch_size, seed):
    """Like vww_data.array_dataset(training=True), but also yields the row index of every image (to look up its
    stored views): batches of (image float32 [0, 255], label int32, row int32)."""
    with tf.device('/CPU:0'):
        images = tf.constant(x)
        labels = tf.constant(y, dtype=tf.int32)
    n = int(labels.shape[0])
    idx = tf.data.Dataset.range(n).shuffle(n, seed=seed, reshuffle_each_iteration=True)
    idx = idx.batch(batch_size, drop_remainder=True)
    ds = idx.map(lambda i: (tf.cast(tf.gather(images, i), tf.float32), tf.gather(labels, i), tf.cast(i, tf.int32)),
                 num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def hinton_loss_parts(y, student_logits, teacher_logits, temperature):
    """(CE with the true labels at T = 1, T^2 * KL(teacher_T || student_T)), both batch means (Hinton et al. 2015)."""
    import tf_keras as keras
    ce = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, student_logits, from_logits=True))
    t = tf.cast(temperature, tf.float32)
    log_pt = tf.nn.log_softmax(teacher_logits / t, axis=-1)
    log_ps = tf.nn.log_softmax(student_logits / t, axis=-1)
    kl = tf.reduce_mean(tf.reduce_sum(tf.exp(log_pt) * (log_pt - log_ps), axis=-1))
    return ce, t * t * kl


def _trainer_class():
    import tf_keras as keras

    class KDTrainer(keras.Model):
        """Training wrapper: student + stored teacher views.

        train_step: for every image one of its K views is drawn (seeded generator, part of the checkpoint), the view's
        parameters augment the 96x96 image and the view's teacher logits are the soft target;
        loss = alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE(y, student)  (alpha = weight of the
        distillation term). Logged: loss (total), ce, kd, acc (train, augmented images).
        test_step (validation, unaugmented images):
          val_logits None (notebook 12): loss = CE with the true labels only (val batches: image, label).
          val_logits given (notebook 12b on): loss = the same KD loss as in training, with the teacher's logits of
          the clean val image (val batches: image, label, row, see eval_dataset); ce and kd are logged as well.
        val_loss (= test_step 'loss') drives early stopping and the LR reduction.
        Attention transfer (at_maps given, notebook 22 on): the student's attention maps of at_layers are compared
        with the stored teacher maps of the same view (train) or of the clean val image (val); the loss (train and
        val) gets + at_beta / 2 * at_loss, logged as 'at' (unweighted at_loss). A student map larger than its
        at_sizes entry (an integer multiple, e.g. 24x24 for 12x12 in the stride-1 student of notebook 27/28) is
        area-pooled to that size, the same resize the stored teacher maps got.
        alpha = 0 (notebooks 34, 35, 38): CE with the true labels on the stored views, no teacher logits in the loss.
        """

        def __init__(self, student, view_params, view_logits, temperature, alpha, seed, val_logits=None,
                     at_maps=None, val_at_maps=None, at_layers=AT_STUDENT_LAYERS, at_sizes=AT_SIZES, at_beta=0.0,
                     **kwargs):
            super().__init__(**kwargs)
            self.student = student
            self.view_params = tf.constant(view_params, tf.float32)
            self.view_logits = tf.constant(view_logits, tf.float32)
            self.k = int(view_params.shape[1])
            self.temperature = float(temperature)
            self.alpha = float(alpha)
            self.view_rng = tf.random.Generator.from_seed(int(seed))
            self.val_logits = None if val_logits is None else tf.constant(val_logits, tf.float32)
            self.loss_tracker = keras.metrics.Mean(name='loss')
            self.ce_tracker = keras.metrics.Mean(name='ce')
            self.kd_tracker = keras.metrics.Mean(name='kd')
            self.acc_metric = keras.metrics.SparseCategoricalAccuracy(name='acc')
            # attention transfer (notebook 22 on): stored teacher maps of every view (float16), student layers whose
            # maps are compared, and the weight beta of the term beta/2 * at_loss
            self.use_at = at_maps is not None
            if self.use_at:
                if val_logits is not None and val_at_maps is None:
                    raise ValueError('the val loss needs the teacher maps of the clean val images (val_at_maps)')
                # kept on the GPU (1.25 GB for 103,705 x 32 views): the host copy is only temporary, so host RAM
                # holds the maps once at most (the caller should drop its numpy array afterwards)
                dev = '/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'
                with tf.device(dev):
                    self.at_maps = tf.identity(tf.constant(at_maps, tf.float16))
                self.val_at_maps = None if val_at_maps is None else tf.constant(val_at_maps, tf.float16)
                self.at_sizes = tuple(int(v) for v in at_sizes)
                self.at_beta = float(at_beta)
                self.feat_model = keras.Model(student.inputs,
                                              [student.output] + [student.get_layer(n).output for n in at_layers])
                for n, sz in zip(at_layers, self.at_sizes):
                    h = int(student.get_layer(n).output.shape[1])
                    if h < sz or h % sz:          # a larger student map is area-pooled to sz (notebook 33 on)
                        raise ValueError(f'{n}: map {student.get_layer(n).output.shape}, expected {sz}x{sz} '
                                         f'or an integer multiple')
                if int(at_maps.shape[-1]) != sum(v * v for v in self.at_sizes):
                    raise ValueError(f'teacher maps have {at_maps.shape[-1]} values, sizes {self.at_sizes}')
                self.at_tracker = keras.metrics.Mean(name='at')

        @property
        def metrics(self):
            m = [self.loss_tracker, self.ce_tracker, self.kd_tracker, self.acc_metric]
            return m + [self.at_tracker] if self.use_at else m

        def _forward(self, x, training):
            """(student logits, student attention maps or None)."""
            if not self.use_at:
                return self.student(x, training=training), None
            outs = self.feat_model(x, training=training)
            return outs[0], tf.concat([attention_map(f, sz) for f, sz in zip(outs[1:], self.at_sizes)], axis=1)

        def call(self, x, training=False):
            return self.student(x, training=training)

        def train_step(self, data):
            x, y, rows = data
            k = self.view_rng.uniform(tf.shape(rows), 0, self.k, dtype=tf.int32)
            idx = tf.stack([rows, k], axis=1)
            p = tf.gather_nd(self.view_params, idx)
            teacher_logits = tf.gather_nd(self.view_logits, idx)
            x = augment.VWWAugment.apply(x, augment.params_from_array(p))
            with tf.GradientTape() as tape:
                student_logits, student_maps = self._forward(x, training=True)
                ce, kd = hinton_loss_parts(y, student_logits, teacher_logits, self.temperature)
                loss = self.alpha * kd + (1.0 - self.alpha) * ce
                if self.use_at:
                    at = at_loss(student_maps, tf.cast(tf.gather_nd(self.at_maps, idx), tf.float32), self.at_sizes)
                    loss += 0.5 * self.at_beta * at
                if self.student.losses:
                    loss += tf.add_n(self.student.losses)
            grads = tape.gradient(loss, self.student.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
            w = tf.cast(tf.shape(y)[0], tf.float32)          # batch means weighted by batch size (as Keras does)
            self.loss_tracker.update_state(loss, sample_weight=w)
            self.ce_tracker.update_state(ce, sample_weight=w)
            self.kd_tracker.update_state(kd, sample_weight=w)
            self.acc_metric.update_state(y, student_logits)
            if self.use_at:
                self.at_tracker.update_state(at, sample_weight=w)
            return {m.name: m.result() for m in self.metrics}

        def test_step(self, data):
            import tf_keras as keras
            x, y = data[0], data[1]
            logits, maps = self._forward(x, training=False)
            w = tf.cast(tf.shape(y)[0], tf.float32)          # the last val batch is smaller: weight by batch size
            if self.val_logits is None:
                ce = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True))
                self.loss_tracker.update_state(ce, sample_weight=w)
                self.acc_metric.update_state(y, logits)
                return {'loss': self.loss_tracker.result(), 'acc': self.acc_metric.result()}
            teacher_logits = tf.gather(self.val_logits, data[2])
            ce, kd = hinton_loss_parts(y, logits, teacher_logits, self.temperature)
            loss = self.alpha * kd + (1.0 - self.alpha) * ce
            if self.use_at:
                at = at_loss(maps, tf.cast(tf.gather(self.val_at_maps, data[2]), tf.float32), self.at_sizes)
                loss += 0.5 * self.at_beta * at
                self.at_tracker.update_state(at, sample_weight=w)
            self.loss_tracker.update_state(loss, sample_weight=w)
            self.ce_tracker.update_state(ce, sample_weight=w)
            self.kd_tracker.update_state(kd, sample_weight=w)
            self.acc_metric.update_state(y, logits)
            return {m.name: m.result() for m in self.metrics}

    return KDTrainer


def make_trainer(student, view_params, view_logits, temperature, alpha, seed, val_logits=None, name='kd_trainer',
                 **at_kwargs):
    """KDTrainer (see _trainer_class) around `student`; compile it with an optimizer only.
    at_kwargs (attention transfer, notebook 22 on): at_maps, val_at_maps, at_layers, at_sizes, at_beta; with at_maps
    the loss gets + at_beta / 2 * at_loss(student maps, teacher maps)."""
    return _trainer_class()(student, view_params, view_logits, temperature, alpha, seed, val_logits=val_logits,
                            name=name, **at_kwargs)


# ---- FitNets (Romero et al. 2015), notebooks 36-38 -------------------------------------------------------------------

# Stage 1 (hint training): the student up to its guided layer + a convolutional regressor learn to reproduce the hint
# layer of a teacher that sees the same 96x96 view (MobileNetV2 1.0 at 96x96, notebook 23: same map sizes as the
# student, run in flight). Pair: the ends of the 12x12 stages of both networks.
# Stage 2: the whole student is trained from the stage-1 weights with the usual loss (Hinton KD or CE); the regressor
# is dropped (not part of the deployed model).
HINT_STUDENT_LAYER = 'b7_pw_relu6'      # 12x12x64 in the stride-1 student (notebook 27/28), block 7 of 9
HINT_TEACHER_LAYER = 'block_5_add'      # 12x12x32 in MobileNetV2 1.0 at 96x96, end of its 12x12 stage


def teacher_feature_model(teacher, layer):
    """Frozen keras.Model: raw float32 images [0, 255] -> the output of `layer` inside the teacher's nested backbone
    (the teacher's own preprocessing layers before the backbone are applied)."""
    import tf_keras as keras
    backbone = next(l for l in teacher.layers if isinstance(l, keras.Model))
    i = teacher.layers.index(backbone)
    x = teacher.input
    for l in teacher.layers[1:i]:
        x = l(x)
    feat = keras.Model(backbone.input, backbone.get_layer(layer).output, name='teacher_backbone_to_' + layer)
    model = keras.Model(teacher.input, feat(x), name='teacher_hint')
    model.trainable = False
    return model


def feature_mean_square(feature_model, x, batch_size=256):
    """mean(f^2) of feature_model over the images x (uint8 or float [0, 255]): the scale of the hint loss."""
    total, count = 0.0, 0
    for b in range(0, len(x), batch_size):
        f = tf.cast(feature_model(tf.cast(x[b:b + batch_size], tf.float32), training=False), tf.float32)
        total += float(tf.reduce_sum(tf.square(f)))
        count += int(tf.size(f))
    return total / count


def _hint_trainer_class():
    import tf_keras as keras

    class HintTrainer(keras.Model):
        """FitNets stage 1. For every image one of its K stored views is drawn (seeded generator, in the checkpoint,
        the same views as the KD trainings); the view goes through the student up to student_layer, a 3x3 conv
        regressor (linear, with bias) maps it to the teacher's channels, and
        loss = mean((regressor(student features) - teacher features)^2) / scale
        (scale = mean square of the teacher features on clean val images, so the loss is a relative error and starts
        near 1). Only the guided part of the student and the regressor are trained; the teacher is frozen.
        test_step: the same loss on the clean val images (val batches: image, label, row)."""

        def __init__(self, student, teacher_features, view_params, seed, student_layer=HINT_STUDENT_LAYER,
                     scale=1.0, kernel=3, **kwargs):
            super().__init__(**kwargs)
            self.student = student
            self.guided = keras.Model(student.inputs, student.get_layer(student_layer).output, name='guided')
            self.teacher_features = teacher_features
            s_shape, t_shape = self.guided.output.shape, teacher_features.output.shape
            if tuple(s_shape[1:3]) != tuple(t_shape[1:3]):
                raise ValueError(f'guided layer {s_shape} and hint layer {t_shape} differ in size')
            self.regressor = keras.layers.Conv2D(int(t_shape[-1]), kernel, padding='same', name='hint_regressor')
            self.regressor.build(s_shape)
            self.view_params = tf.constant(view_params, tf.float32)
            self.k = int(view_params.shape[1])
            self.view_rng = tf.random.Generator.from_seed(int(seed))
            self.scale = float(scale)
            self.loss_tracker = keras.metrics.Mean(name='loss')

        @property
        def metrics(self):
            return [self.loss_tracker]

        def call(self, x, training=False):
            return self.regressor(self.guided(x, training=training))

        def _loss(self, x, training):
            t = tf.stop_gradient(tf.cast(self.teacher_features(x, training=False), tf.float32))
            r = self.regressor(self.guided(x, training=training))
            return tf.reduce_mean(tf.square(tf.cast(r, tf.float32) - t)) / self.scale

        def train_step(self, data):
            x, y, rows = data
            k = self.view_rng.uniform(tf.shape(rows), 0, self.k, dtype=tf.int32)
            p = tf.gather_nd(self.view_params, tf.stack([rows, k], axis=1))
            x = augment.VWWAugment.apply(x, augment.params_from_array(p))
            variables = self.guided.trainable_variables + self.regressor.trainable_variables
            with tf.GradientTape() as tape:
                loss = self._loss(x, training=True)
            self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
            self.loss_tracker.update_state(loss, sample_weight=tf.cast(tf.shape(y)[0], tf.float32))
            return {'loss': self.loss_tracker.result()}

        def test_step(self, data):
            x, y = data[0], data[1]
            self.loss_tracker.update_state(self._loss(x, training=False),
                                           sample_weight=tf.cast(tf.shape(y)[0], tf.float32))
            return {'loss': self.loss_tracker.result()}

    return HintTrainer


def make_hint_trainer(student, teacher_features, view_params, seed, student_layer=HINT_STUDENT_LAYER, scale=1.0,
                      kernel=3, name='hint_trainer'):
    """HintTrainer (FitNets stage 1, see _hint_trainer_class) around `student`; compile it with an optimizer only."""
    return _hint_trainer_class()(student, teacher_features, view_params, seed, student_layer=student_layer,
                                 scale=scale, kernel=kernel, name=name)
