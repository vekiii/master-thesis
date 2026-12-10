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

# INT8 calibration set (decided 2026-12-10): one fixed set for every model, 1500 training images drawn at random from
# the whole train split (not val/test), 750 with a person and 750 without; the same image_ids for 96 and 160.
# The list is kept in the repository (CALIB_LIST) so the set can be rebuilt exactly.
CALIB_PER_CLASS = 750
CALIB_SEED = 42
CALIB_LIST = PROJECT / 'calibration' / 'vww_calib_1500.csv'
METADATA = DRIVE / 'data' / 'vww_96' / 'vww_metadata.csv.gz'


def run_and_artifact(stem):
    """'teacher_mobilenetv2_160_seed25_int8' -> ('teacher_mobilenetv2_160_seed25', 'int8').

    Results of one trained model live in results/<run>/ (training.json, training_history.csv, training_curves.png,
    <artifact>_pc.json, <artifact>_mcu_<variant>.json, ...); <artifact> names the deployed file (int8 or fp32, later
    e.g. int8_pruned50) and is everything from '_int8' / '_fp32' on."""
    hits = [i for i in (stem.find('_int8'), stem.find('_fp32')) if i > 0]
    i = min(hits) if hits else -1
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
