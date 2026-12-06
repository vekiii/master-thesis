# Knowledge distillation and compression of a tiny CNN for ESP32-S3

Practical part of a master thesis (Faculty of Electronic Engineering, University of Niš):
*Application of Knowledge Distillation and Deep Model Compression Techniques for Visual
Classification on Embedded Edge Systems.*

A lightweight CNN (EdgeDCNet9) is trained on Visual Wake Words (person / no person), improved,
distilled from a MobileNetV2 teacher, compressed (pruning, weight clustering, PTQ/QAT INT8) and
deployed on an ESP32-S3 (N16R8) with TensorFlow Lite Micro + ESP-NN.

## Repository layout

```
project/
├── notebooks/   Google Colab notebooks, numbered in the order they are run
├── src/         (planned) shared Python code: input pipeline, models, KD, compression
├── scripts/     (planned) laptop-side scripts: TFLite evaluation, export for the MCU, serial runner
├── firmware/    (planned) ESP-IDF project for ESP32-S3 (TFLM + ESP-NN)
├── results/     (planned) machine-readable results, one JSON/CSV per experiment
└── results.md   human-readable results log (full test-set runs only)
```

Data and trained models live on Google Drive, not in the repository:

```
MyDrive/master_rad/
├── data/vww_160/   train/ val/ test/ TFRecord shards, vww_metadata.csv.gz, dataset_summary.json
├── models/         (later) Keras models and .tflite files
└── results/        (later) per-experiment JSON written by the notebooks
```

## Workflow

1. Training, distillation and compression run in Colab notebooks (free T4 GPU, Drive mounted).
2. Every model version is evaluated first on the laptop (INT8 `.tflite` in the Python TFLite
   interpreter, test split), then the same file runs on the ESP32-S3.
3. Each evaluation starts with a 50-image smoke test (not recorded), then the full test split.
   Full runs are logged in [results.md](results.md).

## Notebooks

| # | Notebook | Runtime | Purpose |
|---|----------|---------|---------|
| 01 | [01_prepare_vww.ipynb](notebooks/01_prepare_vww.ipynb) | CPU | Build VWW from COCO 2014 → TFRecords on Drive |

To run a notebook: in Colab, *File → Upload notebook* (or open it from Drive), then *Runtime → Run all*.

## Dataset

Visual Wake Words [Chowdhery et al., 2019, arXiv:1906.05721], built from COCO 2014 with the standard
split used by the paper and the `pyvww` reference scripts (github.com/Mxbonn/visualwakewords):

* label `person` if any `person` annotation has COCO `area` > 0.5 % of the image area;
* test = COCO *minival* (8,059 image IDs, TF Object Detection list), train = remaining ~115k
  (*maxitrain*); 10 % of train (stratified, seed 42) is held out as validation.

The MLPerf Tiny preprocessed set (`vw_coco2014_96`) is not used because its 1000-image test set is
part of its training data (mlcommons/tiny issue #135).

## Credits

* EdgeDCNet models: M. Grujev, https://github.com/milangrujev-ivi/EdgeDCNetModels
* COCO: Lin et al., 2014. Visual Wake Words: Chowdhery et al., 2019.
