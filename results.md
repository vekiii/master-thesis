# Results

Full test-set runs only; 50-image smoke tests are not recorded.
PC = INT8/float `.tflite` in the Python TFLite interpreter on the laptop; MCU = ESP32-S3 N16R8.
The table columns are fixed at the first test.

## Datasets

### VWW (built by notebook 01, 2026-12-06)

COCO 2014, label `person` if any person box has area > 0.5 % of the image; test = COCO minival;
val = 10 % of maxitrain (stratified, seed 42). Stored as 160×160 JPEG q95 TFRecords
(`MyDrive/master_rad/data/vww_160`).

| Split | Images | person | no_person | person share | TFRecord size |
|-------|-------:|-------:|----------:|-------------:|--------------:|
| train | 103,705 | 49,710 | 53,995 | 47.9 % | 1467.5 MB |
| val   | 11,523 | 5,523 | 6,000 | 47.9 % | 163.9 MB |
| test  | 8,059 | 3,800 | 4,259 | 47.2 % | 114.5 MB |
| total | 123,287 | 59,033 | 64,254 | 47.9 % | 1745.9 MB |

Largest person box as a share of image area, person images only (quantiles 10/25/50/75/90 %):
1.4 / 3.5 / 8.8 / 18.4 / 31.7 %. So 10 % of person images show a person covering ≤ 1.4 % of the frame.

Build environment: Colab CPU, Python 3.13.18, TF 2.21.0, Pillow 11.3.0; 0 decode errors; ~45 min total.

### VWW 96×96 for the student (notebook 01b, 2026-12-06)

Same images, labels and splits as above, resized once from the COCO originals (full decode, Lanczos, whole
image squashed) and stored as raw uint8 `.npy` (`MyDrive/master_rad/data/vww_96`).

| Split | x array size | Mean pixel (R, G, B) |
|-------|-------------:|---------------------:|
| train | 2867.2 MB | 119.88, 113.93, 103.91 |
| val   | 318.6 MB | 119.85, 114.06, 103.98 |
| test  | 222.8 MB | 119.57, 113.86, 104.21 |

Consistency check against the 160×160 set (500 test images, 160→96 vs original→96): mean absolute
difference 2.32 grey levels (max 4.94 per image), so images and IDs match. 0 decode errors; ~28 min total.

Training environment (probe, notebook 01): TF 2.21.0, Keras 3.13.2, tf_keras 2.21.0,
tensorflow-model-optimization 0.8.1, ai-edge-litert 2.4.1. PTQ INT8, pruning, clustering, QAT and
MobileNetV2 (ImageNet, 160) all work with `TF_USE_LEGACY_KERAS=1`. Pruning re-checked on the laptop with the
same versions: 50 % target gives 50 % zeros in Conv2D and Dense kernels (DepthwiseConv2D is not pruned by
tfmot); the 0 % in the first probe came from the default mask-update frequency (100 steps) being longer than
the 4-step test run.

## VWW – test split (COCO minival, 8,059 images)

_No results yet._
