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
        """

        def __init__(self, student, view_params, view_logits, temperature, alpha, seed, val_logits=None, **kwargs):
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

        @property
        def metrics(self):
            return [self.loss_tracker, self.ce_tracker, self.kd_tracker, self.acc_metric]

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
                student_logits = self.student(x, training=True)
                ce, kd = hinton_loss_parts(y, student_logits, teacher_logits, self.temperature)
                loss = self.alpha * kd + (1.0 - self.alpha) * ce
                if self.student.losses:
                    loss += tf.add_n(self.student.losses)
            grads = tape.gradient(loss, self.student.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
            w = tf.cast(tf.shape(y)[0], tf.float32)          # batch means weighted by batch size (as Keras does)
            self.loss_tracker.update_state(loss, sample_weight=w)
            self.ce_tracker.update_state(ce, sample_weight=w)
            self.kd_tracker.update_state(kd, sample_weight=w)
            self.acc_metric.update_state(y, student_logits)
            return {m.name: m.result() for m in self.metrics}

        def test_step(self, data):
            import tf_keras as keras
            x, y = data[0], data[1]
            logits = self.student(x, training=False)
            w = tf.cast(tf.shape(y)[0], tf.float32)          # the last val batch is smaller: weight by batch size
            if self.val_logits is None:
                ce = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True))
                self.loss_tracker.update_state(ce, sample_weight=w)
                self.acc_metric.update_state(y, logits)
                return {'loss': self.loss_tracker.result(), 'acc': self.acc_metric.result()}
            teacher_logits = tf.gather(self.val_logits, data[2])
            ce, kd = hinton_loss_parts(y, logits, teacher_logits, self.temperature)
            self.loss_tracker.update_state(self.alpha * kd + (1.0 - self.alpha) * ce, sample_weight=w)
            self.ce_tracker.update_state(ce, sample_weight=w)
            self.kd_tracker.update_state(kd, sample_weight=w)
            self.acc_metric.update_state(y, logits)
            return {m.name: m.result() for m in self.metrics}

    return KDTrainer


def make_trainer(student, view_params, view_logits, temperature, alpha, seed, val_logits=None, name='kd_trainer'):
    """KDTrainer (see _trainer_class) around `student`; compile it with an optimizer only."""
    return _trainer_class()(student, view_params, view_logits, temperature, alpha, seed, val_logits=val_logits,
                            name=name)
