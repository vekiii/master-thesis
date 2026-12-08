"""Input pipelines for Visual Wake Words.

vww_160: TFRecord shards with 160x160 JPEG images (notebook 01).
Images leave the pipeline as float32 in [0, 255]; scaling to the model's range happens inside the model.
"""
import os
import shutil

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
SPLITS = ('train', 'val', 'test')

TFRECORD_FEATURES = {
    'image':           tf.io.FixedLenFeature([], tf.string),
    'label':           tf.io.FixedLenFeature([], tf.int64),
    'image_id':        tf.io.FixedLenFeature([], tf.int64),
    'max_person_frac': tf.io.FixedLenFeature([], tf.float32),
}


def copy_tfrecords_local(src_dir, dst_dir, splits=SPLITS):
    """Copies the TFRecord split folders from Drive to the local VM disk (skips splits that are already there)."""
    for split in splits:
        src, dst = os.path.join(src_dir, split), os.path.join(dst_dir, split)
        n_src = len([f for f in os.listdir(src) if f.endswith('.tfrecord')])
        if os.path.isdir(dst) and len([f for f in os.listdir(dst) if f.endswith('.tfrecord')]) == n_src:
            continue
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    return dst_dir


def _parse(record):
    ex = tf.io.parse_single_example(record, TFRECORD_FEATURES)
    return ex['image'], tf.cast(ex['label'], tf.int32)


def _decoder(size):
    def decode(jpeg, label):
        img = tf.io.decode_jpeg(jpeg, channels=3)
        return tf.ensure_shape(img, (size, size, 3)), label
    return decode


def _to_float(x, y):
    return tf.cast(x, tf.float32), y


def load_npy_split(data_dir, split):
    """vww_96: (x uint8 (N, 96, 96, 3), y int32 (N,), image_id (N,)) from x_/y_/id_<split>.npy (notebook 01b)."""
    import numpy as np
    x = np.load(os.path.join(data_dir, f'x_{split}.npy'))
    y = np.load(os.path.join(data_dir, f'y_{split}.npy')).astype(np.int32)
    ids = np.load(os.path.join(data_dir, f'id_{split}.npy'))
    return x, y, ids


def array_dataset(x, y, batch_size, training, seed=None):
    """Batched (image float32 in [0, 255], label) dataset from in-memory arrays (the whole split stays in RAM).

    The images are held once as a CPU tensor; only indices are shuffled (seeded, every epoch) and each batch is
    gathered from the tensor. training=True drops the last partial batch; training=False keeps the fixed order.
    """
    with tf.device('/CPU:0'):
        images = tf.constant(x)
        labels = tf.constant(y, dtype=tf.int32)
    n = int(labels.shape[0])
    idx = tf.data.Dataset.range(n)
    if training:
        idx = idx.shuffle(n, seed=seed, reshuffle_each_iteration=True)
    idx = idx.batch(batch_size, drop_remainder=training)
    ds = idx.map(lambda i: (tf.cast(tf.gather(images, i), tf.float32), tf.gather(labels, i)),
                 num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def tfrecord_dataset(data_dir, split, batch_size, training, size=160, seed=None, shuffle_buffer=20000):
    """Batched (image, label) dataset from the TFRecord shards of one split.

    training=True: JPEG bytes are cached in RAM, shuffled every epoch (seeded), decoded on the fly, last partial
    batch dropped. training=False: decoded images are cached in RAM, fixed order, all images kept.
    """
    files = sorted(tf.io.gfile.glob(os.path.join(data_dir, split, '*.tfrecord')))
    if not files:
        raise FileNotFoundError(f'No TFRecords in {os.path.join(data_dir, split)}')
    ds = tf.data.TFRecordDataset(files, num_parallel_reads=8).map(_parse, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.cache().shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(_decoder(size), num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(_decoder(size), num_parallel_calls=AUTOTUNE).cache()
    ds = ds.batch(batch_size, drop_remainder=training).map(_to_float, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)
