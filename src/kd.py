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


def softmax(z, t=1.0):
    z = np.asarray(z, np.float64) / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)
