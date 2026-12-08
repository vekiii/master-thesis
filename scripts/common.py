"""Shared paths and setup for the laptop-side scripts (Windows, project venv)."""
import os
import sys
from pathlib import Path

os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

DRIVE = Path(os.environ.get('MASTER_RAD_DRIVE', r'G:\My Drive\master_rad'))      # Google Drive for desktop
CACHE = Path(os.environ.get('MASTER_RAD_CACHE', PROJECT.parent / 'cache'))       # local, outside the repo
RESULTS = PROJECT / 'results'

N_CALIB = 500                 # representative images for INT8 calibration (first 500 of train shard 000 = random)
CALIB_SHARD = 'train/train-000-of-064.tfrecord'


def run_and_artifact(stem):
    """'teacher_mobilenetv2_160_seed25_int8' -> ('teacher_mobilenetv2_160_seed25', 'int8').

    Results of one trained model live in results/<run>/ (training.json, training_history.csv, training_curves.png,
    <artifact>_pc.json, <artifact>_mcu_<variant>.json, ...); <artifact> names the deployed file (int8, later e.g.
    int8_pruned50) and is everything from '_int8' on."""
    i = stem.find('_int8')
    return (stem[:i], stem[i + 1:]) if i > 0 else (stem, 'model')


def results_dir(stem):
    run, artifact = run_and_artifact(stem)
    d = RESULTS / run
    d.mkdir(parents=True, exist_ok=True)
    return d, artifact


def data_dir(size):
    return CACHE / f'vww_{size}'


def load_split(size, split='test'):
    """(x uint8 (N, H, W, 3), y int (N,), image_id (N,)) from the local cache, rows sorted by image_id.
    x is memory-mapped: each image is read from disk when it is used (timed as the 'load' stage)."""
    import numpy as np
    d = data_dir(size)
    return (np.load(d / f'x_{split}.npy', mmap_mode='r'), np.load(d / f'y_{split}.npy'),
            np.load(d / f'id_{split}.npy'))


def load_calib(size):
    import numpy as np
    return np.load(data_dir(size) / 'x_calib.npy')
