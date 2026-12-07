"""Builds the local evaluation cache (run once per resolution).

160: decodes the test TFRecords from Drive (same JPEG decode as training) -> x/y/id_test.npy sorted by image_id,
     and the calibration set: the first N_CALIB images of train shard 000 (shards are randomly mixed) -> x_calib.npy.
96:  copies x/y/id_test.npy from Drive and takes the calibration images with the same image_ids from x_train.npy.

Usage: python scripts/prepare_eval_data.py 160 [96]
"""
import shutil
import sys

import numpy as np

from common import CACHE, CALIB_SHARD, DRIVE, N_CALIB, data_dir


def read_tfrecords(files, limit=None):
    import tensorflow as tf
    from src.vww_data import TFRECORD_FEATURES
    xs, ys, ids = [], [], []
    for rec in tf.data.TFRecordDataset([str(f) for f in files]):
        ex = tf.io.parse_single_example(rec, TFRECORD_FEATURES)
        xs.append(tf.io.decode_jpeg(ex['image'], channels=3).numpy())
        ys.append(int(ex['label']))
        ids.append(int(ex['image_id']))
        if limit and len(xs) == limit:
            break
    return np.stack(xs), np.array(ys, np.int8), np.array(ids, np.int64)


def prepare_160():
    out = data_dir(160)
    out.mkdir(parents=True, exist_ok=True)
    x, y, ids = read_tfrecords(sorted((DRIVE / 'data/vww_160/test').glob('*.tfrecord')))
    order = np.argsort(ids)
    x, y, ids = x[order], y[order], ids[order]
    np.save(out / 'x_test.npy', x), np.save(out / 'y_test.npy', y), np.save(out / 'id_test.npy', ids)
    print(f'160 test: {x.shape}, person share {y.mean():.4f}')
    xc, _, idc = read_tfrecords([DRIVE / 'data/vww_160' / CALIB_SHARD], limit=N_CALIB)
    np.save(out / 'x_calib.npy', xc), np.save(out / 'id_calib.npy', idc)
    print(f'160 calib: {xc.shape} from {CALIB_SHARD}')


def prepare_96():
    out = data_dir(96)
    out.mkdir(parents=True, exist_ok=True)
    src = DRIVE / 'data/vww_96'
    for name in ('x_test.npy', 'y_test.npy', 'id_test.npy'):
        shutil.copy2(src / name, out / name)
    ids_160 = np.load(data_dir(160) / 'id_calib.npy')          # same calibration images as the 160 set
    id_train = np.load(src / 'id_train.npy')
    rows = np.searchsorted(id_train, ids_160)
    assert np.array_equal(id_train[rows], ids_160), 'calibration ids not found in vww_96 train'
    x_train = np.load(src / 'x_train.npy', mmap_mode='r')
    np.save(out / 'x_calib.npy', np.ascontiguousarray(x_train[np.sort(rows)]))
    np.save(out / 'id_calib.npy', id_train[np.sort(rows)])
    print(f'96 test: {np.load(out / "x_test.npy", mmap_mode="r").shape}; calib: {len(rows)} images')


if __name__ == '__main__':
    for s in sys.argv[1:] or ['160']:
        {'160': prepare_160, '96': prepare_96}[s]()
    print('cache:', CACHE)
