"""Builds the local evaluation cache (run once per resolution): test split + INT8 calibration set.

Test split
  160: decodes the test TFRecords from Drive (same JPEG decode as training) -> x/y/id_test.npy sorted by image_id.
  96:  copies x/y/id_test.npy from Drive (already sorted by image_id).

Calibration set (one fixed set for every model; decided 2026-12-10)
  1500 images of the train split (never val or test), 750 with a person and 750 without, drawn at random from the
  whole split (vww_metadata.csv.gz, seed CALIB_SEED). The chosen image_ids are written once to
  calibration/vww_calib_1500.csv in the repository and reused afterwards, so 96 and 160 (and every later run) get
  exactly the same images.
  160: the images are decoded from the train TFRecords on Drive (all 64 shards are scanned).
  96:  the rows are taken from x_train.npy on Drive (Drive for desktop may download the whole 2.9 GB file first).
  -> x_calib.npy (uint8, rows sorted by image_id), y_calib.npy, id_calib.npy.
  An older calibration set in the cache (the first 500 images of train shard 000, used for the first teacher INT8
  model) is kept, renamed to *_calib_v1_rand500.npy.

Usage: python scripts/prepare_eval_data.py 160 96              (test + calibration)
       python scripts/prepare_eval_data.py 160 96 --calib-only (only the calibration set)
"""
import argparse
import shutil
import time

import numpy as np

from common import CACHE, CALIB_LIST, CALIB_PER_CLASS, CALIB_SEED, DRIVE, METADATA, data_dir


def read_tfrecords(files, keep_ids=None, what=''):
    """Decodes TFRecord shards. keep_ids: decode only these image_ids (the JPEG is decoded only for them).
    Prints one progress line per shard."""
    import tensorflow as tf
    from src.vww_data import TFRECORD_FEATURES
    xs, ys, ids = [], [], []
    t0, seen = time.time(), 0
    for k, f in enumerate(files, 1):
        for rec in tf.data.TFRecordDataset(str(f)):
            seen += 1
            ex = tf.io.parse_single_example(rec, TFRECORD_FEATURES)
            image_id = int(ex['image_id'])
            if keep_ids is not None and image_id not in keep_ids:
                continue
            xs.append(tf.io.decode_jpeg(ex['image'], channels=3).numpy())
            ys.append(int(ex['label']))
            ids.append(image_id)
        el = time.time() - t0
        eta = el / k * (len(files) - k)
        target = f'/{len(keep_ids)}' if keep_ids is not None else ''
        print(f'  {what} shard {k}/{len(files)}: {seen} records read, {len(xs)}{target} kept, '
              f'{el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left', flush=True)
    order = np.argsort(ids)
    return np.stack(xs)[order], np.array(ys, np.int8)[order], np.array(ids, np.int64)[order]


def calib_ids():
    """(image_id, label) of the calibration set, sorted by image_id. Drawn once and stored in CALIB_LIST."""
    import pandas as pd
    if CALIB_LIST.exists():
        df = pd.read_csv(CALIB_LIST)
    else:
        meta = pd.read_csv(METADATA)
        train = meta[meta['split'] == 'train']
        rng = np.random.default_rng(CALIB_SEED)
        parts = [train[train['label'] == k].iloc[np.sort(rng.choice((train['label'] == k).sum(), CALIB_PER_CLASS,
                                                                     replace=False))] for k in (1, 0)]
        df = pd.concat(parts)[['image_id', 'label']].sort_values('image_id').reset_index(drop=True)
        CALIB_LIST.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CALIB_LIST, index=False)
        print(f'drew the calibration set -> {CALIB_LIST}')
    assert len(df) == 2 * CALIB_PER_CLASS and df['label'].sum() == CALIB_PER_CLASS and df['image_id'].is_unique
    return df['image_id'].to_numpy(np.int64), df['label'].to_numpy(np.int8)


def keep_old_calib(out, ids):
    """Renames a different, older calibration set in the cache instead of overwriting it."""
    old = out / 'id_calib.npy'
    if old.exists() and not np.array_equal(np.load(old), ids):
        for name in ('x_calib', 'y_calib', 'id_calib'):
            if (out / f'{name}.npy').exists():
                (out / f'{name}.npy').rename(out / f'{name}_v1_rand500.npy')
        print(f'older calibration set kept as {out}/*_calib_v1_rand500.npy')


def save_calib(out, x, y, ids, ref_ids, ref_labels):
    assert np.array_equal(ids, ref_ids), 'calibration images missing'
    assert np.array_equal(y, ref_labels), 'calibration labels differ from the metadata'
    keep_old_calib(out, ids)
    np.save(out / 'x_calib.npy', x), np.save(out / 'y_calib.npy', y), np.save(out / 'id_calib.npy', ids)
    print(f'{out.name} calib: {x.shape}, person share {y.mean():.3f}')


def prepare(size, calib_only=False):
    out = data_dir(size)
    out.mkdir(parents=True, exist_ok=True)
    ids, labels = calib_ids()
    if size == 160:
        src = DRIVE / 'data/vww_160'
        if not calib_only:
            x, y, idt = read_tfrecords(sorted((src / 'test').glob('*.tfrecord')), what='160 test')
            np.save(out / 'x_test.npy', x), np.save(out / 'y_test.npy', y), np.save(out / 'id_test.npy', idt)
            print(f'160 test: {x.shape}, person share {y.mean():.4f}')
        x, y, idc = read_tfrecords(sorted((src / 'train').glob('*.tfrecord')), keep_ids=set(ids.tolist()),
                                    what='160 calib (train shards)')
        save_calib(out, x, y, idc, ids, labels)
    elif size == 96:
        src = DRIVE / 'data/vww_96'
        if not calib_only:
            for name in ('x_test.npy', 'y_test.npy', 'id_test.npy'):
                shutil.copy2(src / name, out / name)
            print(f'96 test: {np.load(out / "x_test.npy", mmap_mode="r").shape}')
        id_train = np.load(src / 'id_train.npy')
        rows = np.searchsorted(id_train, ids)
        assert np.all(rows < len(id_train)) and np.array_equal(id_train[rows], ids), 'calibration ids not in vww_96 train'
        x_train = np.load(src / 'x_train.npy', mmap_mode='r')
        y_train = np.load(src / 'y_train.npy')
        xc = np.empty((len(rows),) + x_train.shape[1:], np.uint8)
        t0 = time.time()
        for a in range(0, len(rows), 100):                 # read in chunks to report progress
            xc[a:a + 100] = x_train[rows[a:a + 100]]
            print(f'  96 calib: {min(a + 100, len(rows))}/{len(rows)} images read from x_train.npy, '
                  f'{(time.time() - t0) / 60:.1f} min elapsed', flush=True)
        save_calib(out, xc, y_train[rows].astype(np.int8), id_train[rows], ids, labels)
    else:
        raise ValueError(size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sizes', nargs='*', type=int, default=[160, 96])
    ap.add_argument('--calib-only', action='store_true', help='only (re)build the calibration set')
    args = ap.parse_args()
    for s in args.sizes:
        prepare(s, args.calib_only)
    print('cache:', CACHE)


if __name__ == '__main__':
    main()
