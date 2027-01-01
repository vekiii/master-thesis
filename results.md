# Results

Full test-set runs only; 50-image smoke tests are not recorded. Every trained model has a short **Analysis** of
its results (the same analysis as given in the conversation when the run was reviewed).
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

## Training runs

### Teacher: MobileNetV2 α=1.0, 160×160 (notebook 02, 2026-12-07)

ImageNet weights; head GAP → Dropout(0.2) → Dense(2) logits; 2,260,546 parameters. Seed 25, batch 128, Adam,
softmax CE, no class weights, fixed augmentation, mixed precision, deterministic ops (BatchNorm switched to the
non-fused kernel for phase 2). Early stopping on val loss, patience 5, min_delta 1e-3.
Colab T4, TF 2.21.0, tf_keras 2.21.0, Python 3.13.16; git `2406567`. Session 62 min (phase 1 loaded from checkpoint).

| Phase | LR | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch |
|-------|---:|-----------:|-----------:|--------------:|---------------:|----------:|
| 1 – frozen backbone | 1e-3 | 9 | 4 | 0.2777 | 0.8905 | 69 |
| 2 – full fine-tuning | 1e-5 | 16 | 11 | 0.1789 | 0.9320 | 209 |

**Analysis.** Phase 1 (frozen ImageNet backbone, only the new head trained) reaches 89.1 % val accuracy within 4
epochs; fine-tuning the whole network at a 100× lower LR adds 4.2 pp (93.2 %). After phase 2 epoch 11 the training
loss keeps falling while the val loss stays flat (onset of overfitting), so early stopping ends the run in time.
With 93.4 % on the test split the teacher is ~17 pp above the original student, which leaves room for distillation.

Files: `results/teacher_mobilenetv2_160_seed25/training{.json,_history.csv,_curves.png}`; model on Drive in
`models/teacher/`.

### Teacher outputs for distillation, K = 32 views per training image (notebook 11, 2026-12-11)

Nothing trained: the float32 teacher computes its logits for 32 augmentation views of every training image (one view =
one draw of the 5 fixed augmentations, flip / rotation ±10° / brightness ±15 % / contrast and saturation ×0.8–1.2,
always from the original image; parameter seed 25) and for the unaugmented image. Stored in
`data/kd/teacher_mobilenetv2_160_seed25_k32_seed25/` (parameters (103,705, 32, 5), logits (103,705, 32, 2), ~95 MB),
rows in the order of the 96×96 train arrays. Colab T4, float32, 40.7 min for 33 passes over the train split. git `e95b87a`.

Check: on the clean test split the teacher reproduces notebook 02 exactly (accuracy 0.93386, TP/FP/TN/FN
3430/163/4096/370). Same parameters applied at 160 and 96: after downscaling 160 → 96 the views differ by 2.9–3.0 grey
levels on average, less than the unaugmented images (3.6), so both resolutions get the same augmentation.

| Training images | n | Teacher error, clean | Teacher accuracy over the views | Decision changes between views | Mean P(true class), T = 1 | T = 4 |
|---|---:|---:|---:|---:|---:|---:|
| no person, no person annotation | 47,466 | 1.6 % | 0.975 | 10.5 % | 0.931 | 0.720 |
| no person, tiny person (< 0.5 %) | 6,529 | 9.0 % | 0.890 | 28.9 % | 0.806 | 0.624 |
| person, largest < 2 % of the image | 7,505 | 28.7 % | 0.739 | 39.4 % | 0.715 | 0.617 |
| person, 2–10 % | 19,633 | 6.7 % | 0.939 | 14.3 % | 0.921 | 0.797 |
| person, > 10 % | 22,572 | 1.7 % | 0.985 | 4.9 % | 0.979 | 0.896 |
| all | 103,705 | 5.0 % | 0.948 | 13.3 % | 0.916 | 0.759 |

**Analysis.**

* The teacher fits the training set only slightly better than the test set (95.0 % vs 93.4 %), so its soft labels
  are not just copies of the hard labels: 5 % of the training images get a confident "wrong" (or at least different)
  teacher answer, and 4.3 % are wrong in most of their views.
* The views matter: for 13.3 % of the images the teacher's decision changes between views, and the mean change of the
  logit gap between a view and the clean image is 1.06. Using the clean-image logits for augmented student inputs
  would have given mismatched targets for these images.
* The uncertainty sits where expected: persons covering < 2 % of the image (teacher error 28.7 %, decision changes in
  39 % of the images) and "no person" images that contain a person below the 0.5 % label threshold (9 % error, 29 %
  changes). These are exactly the cases where the soft labels carry information the hard labels do not.
* The teacher is asymmetric: very confident on persons (logit gap up to +14), less on "no person" (median gap of the
  no-person images about −4). At T = 4 the soft target for a typical no-person image is ≈ 0.72, for a large person
  ≈ 0.90, so distillation will push the student's no-person outputs toward lower confidence than the hard labels do.

Files: `results/teacher_mobilenetv2_160_seed25/kd_targets_k32{.json,_preview.png}`; arrays on Drive (above).

### Student: EdgeDCNet9 original, 96×96 (notebook 03, 2026-12-08)

Architecture as in the original repository, 11,366 parameters; head MaxPool2D(3×3) → Dropout(0.1) → Flatten →
Dense(2, sigmoid), binary CE on one-hot labels; input Rescaling(1/255) inside the model. From scratch (Keras default
initializers), seed 25, batch 128, Adam LR 1e-3 constant, no class weights, the same fixed augmentation as the
teacher, float32 (no mixed precision), deterministic ops. Early stopping on val loss, patience 20, min_delta 1e-3.
Colab T4, TF 2.21.0, tf_keras 2.21.0, Python 3.13.16; git `ce9ef03`. Session 45 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_original_96_seed25` | 153 | 133 | 0.4863 | 0.7637 | 15.5 | 39.5 min |

**Analysis.**

* Start-up plateau: epochs 1–7 stay at loss 0.6923 (= entropy of the 52/48 class split) and predict "no person"
  for every image; learning starts in epoch 8. This is the vanishing signal at initialization (no BatchNorm).
* No overfitting: the train accuracy (with augmentation and dropout) stays at the val accuracy (0.765 vs 0.764 at the
  best epoch); the train loss is still falling slowly when training stops. The model is limited by its capacity and
  optimization, not by over-fitting. The val curve is noisy (±1 pp from epoch to epoch) at the constant LR.

Files: `results/edgedcnet9_original_96_seed25/training{.json,_history.csv,_curves.png}`; model on Drive in
`models/student/`.

### Student: EdgeDCNet9 with logits output, 96×96 (notebook 04, 2026-12-08)

One change against notebook 03: Dense(2) without activation (logits) and softmax CE on the integer labels, instead of
Dense(2, sigmoid) + binary CE on one-hot labels. Everything else identical (seed, data, augmentation, optimizer,
early stopping). git `3c82e9c`. Session 42 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_original_96_seed25` | 153 | 133 | 0.4863 | 0.7637 | 15.5 | 39.5 min |
| `edgedcnet9_logits_96_seed25` | 140 | 120 | 0.4823 | 0.7699 | 16.0 | 37.3 min |

**Analysis.**

* Start-up plateau shorter: epochs 1–4 (original: 1–7), then the same shape of curves; again no overfitting
  (train acc 0.767 vs val 0.766 at the best epoch) and a noisy val curve.
* Test accuracy is the same as the original (0.7592 vs 0.7593, one image apart) and so is the ROC AUC
  (0.838 vs 0.837): the ranking quality did not change. The operating point moved: the logits model is more
  conservative (recall 0.695 vs 0.718, specificity 0.816 vs 0.796). The +0.6 pp on val is not confirmed on test
  (val is also the early-stopping set). With one seed, a difference this small is within run-to-run noise.
* Expected from theory: a 2-way softmax is a sigmoid of the logit difference, so both heads describe the same
  family of decision functions; only the loss and its gradients differ. The logits head is kept as the base for the
  next steps because KD needs logits (temperature) and it extends to multi-class data (MedMNIST).

Files: `results/edgedcnet9_logits_96_seed25/training{.json,_history.csv,_curves.png}`; model on Drive in
`models/student/`.

### Student: EdgeDCNet9 logits + BatchNorm, 96×96 (notebook 05, 2026-12-08)

One change against notebook 04: BatchNormalization (Keras defaults, momentum 0.99) after every convolution (stem,
depthwise, pointwise), before the ReLU6; convolutions still without bias. 13,358 parameters in Keras, 11,864 after
folding BN into the convolutions (11,366 + 498 biases). BN uses the non-fused kernel (determinism). git `d7808a8`.
Session 60 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_original_96_seed25` | 153 | 133 | 0.4863 | 0.7637 | 15.5 | 39.5 min |
| `edgedcnet9_logits_96_seed25` | 140 | 120 | 0.4823 | 0.7699 | 16.0 | 37.3 min |
| `edgedcnet9_bn_96_seed25` | 125 | 105 | 0.4227 | 0.7990 | 22.0 | 45.9 min |

Convergence and stability (val accuracy, from `training_history.csv`):

| Run | First epoch val acc ≥ 0.70 | ≥ 0.75 | ≥ 0.765 | Mean epoch-to-epoch change, last 50 epochs | Min, last 50 epochs |
|-----|---:|---:|---:|---:|---:|
| original | 16 | 80 | 127 | 0.32 pp | 0.749 |
| logits | 13 | 56 | 115 | 0.59 pp | 0.744 |
| BatchNorm | 10 | 21 | 30 | 1.24 pp | 0.728 |

**Analysis.**

* Test accuracy +2.96 pp over the logits model (0.7592 → 0.7888) and ROC AUC +3.5 pp (0.838 → 0.873); precision and
  recall both rise, so this is a better model, not a shifted threshold. Larger than run-to-run noise is likely to be.
* No start-up plateau: learning begins in epoch 1. The final level of the logits model (val 0.765) is reached in
  epoch 30 instead of 115 (~4× fewer epochs). Training still stops after a similar number of epochs, because the model
  keeps improving up to epoch 105.
* Still no overfitting (train acc 0.801 vs val 0.799 at the best epoch); the train loss keeps falling slowly.
* The val curve is about twice as noisy as without BN (single epochs drop to 0.728–0.76) while the train curve is
  smooth: at the constant LR 1e-3 the weights and the BN moving statistics keep moving. The best epoch is partly
  picked from this noise.
* 22 s per epoch instead of 16 (+38 %, BN layers in the non-fused kernel); no cost on the MCU (BN is folded).

Files: `results/edgedcnet9_bn_96_seed25/training{.json,_history.csv,_curves.png}`; model on Drive in
`models/student/`.

### Student: EdgeDCNet9 logits + BN + LR reduction on plateau, 96×96 (notebook 06, 2026-12-09)

One change against notebook 05: the LR (start 1e-3) is halved when the val loss has not improved by more than
min_delta 1e-3 for 8 epochs, min 1e-5 (ReduceLROnPlateau rule, cooldown 0, state kept in the checkpoint); the
early-stopping counter is not reset by a reduction. Same model (11,864 deployed parameters). git `9176997`.
Session 47 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_96_seed25` | 125 | 105 | 0.4227 | 0.7990 | 22.0 | 45.9 min |
| `edgedcnet9_bn_rlr_96_seed25` | 98 | 78 | 0.4304 | 0.7985 | 24.2 | 39.5 min |

LR reductions after epochs 49, 58, 67, 76, 86, 94 (1e-3 → 1.56e-5); the best epoch was at LR 6.25e-5.

| LR | Epochs | Mean val acc | Mean epoch-to-epoch change of val acc |
|---:|---:|---:|---:|
| 1e-3 | 1–49 | 0.734 | 1.28 pp |
| 5e-4 | 50–58 | 0.786 | 0.34 pp |
| 2.5e-4 | 59–67 | 0.793 | 0.15 pp |
| 1.25e-4 | 68–76 | 0.795 | 0.13 pp |
| 6.25e-5 | 77–86 | 0.797 | 0.11 pp |
| ≤ 3.1e-5 | 87–98 | 0.797 | 0.10 pp |

**Analysis.**

* Epochs 1–49 are identical to notebook 05 (same seed, deterministic ops), so the two runs differ only from the
  first LR reduction on; the first reduction fell exactly where the replay of the rule over the 05 history predicted.
* Val noise over the last 50 epochs: 0.21 pp per epoch instead of 1.24 pp (6× lower); lowest val acc 0.777 instead
  of 0.728. Training is 27 epochs shorter (98 vs 125).
* Accuracy is the same: test 0.7903 vs 0.7888 (+0.15 pp, 12 images), ROC AUC 0.868 vs 0.873. The lower best val
  loss of 05 (0.4227 vs 0.4304) was a single favourable epoch of a noisy curve; 06 settles at a stable value.
* The model converges to val ≈ 0.797–0.798 with train acc at the same level (0.799): no overfitting, so ≈ 80 % is
  what this exact architecture reaches by better optimization alone. Further gains have to come from architecture
  changes (head, width) or from distillation, not from the training schedule.
* Kept as part of the protocol for all following models (stable best epoch, reproducible comparisons, shorter runs).

Files: `results/edgedcnet9_bn_rlr_96_seed25/training{.json,_history.csv,_curves.png}`; model on Drive in
`models/student/`.

### Student: EdgeDCNet9 logits + BN + LR plateau + GAP head, 96×96 (notebook 07, 2026-12-09)

One change against notebook 06: the head MaxPool2D(3×3) → Dropout → Flatten → Dense(2) is replaced by
GlobalAveragePooling2D → Dropout(0.1) → Dense(2). The last feature map is 3×3×48 at 96×96 input, so the original
head is exactly global max pooling and this run compares global max vs global average over the same 9 positions;
both give a 48-dim vector to the same Dense(2) (98 parameters). Same model otherwise (11,864 deployed parameters).
git `96768c9`. Session 44 min. From this run on, per-image test outputs are saved (`test_outputs_float32.csv`).

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_rlr_96_seed25` (max) | 98 | 78 | 0.4304 | 0.7985 | 24.2 | 39.5 min |
| `edgedcnet9_bn_rlr_gap_96_seed25` (GAP) | 90 | 70 | 0.4419 | 0.7924 | 26.0 | 39.0 min |

LR reductions after epochs 33, 58, 68, 78, 86 (1e-3 → 3.1e-5); the best epoch was at LR 1.25e-4.

| LR | Epochs 06 (max) | Mean val acc 06 | Epochs 07 (GAP) | Mean val acc 07 | Mean change 07 |
|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–49 | 0.734 | 1–33 | 0.726 | 1.47 pp |
| 5e-4 | 50–58 | 0.786 | 34–58 | 0.778 | 1.08 pp |
| 2.5e-4 | 59–67 | 0.793 | 59–68 | 0.788 | 0.41 pp |
| 1.25e-4 | 68–76 | 0.795 | 69–78 | 0.792 | 0.11 pp |
| 6.25e-5 | 77–86 | 0.797 | 79–86 | 0.792 | 0.13 pp |
| 3.1e-5 | 87–94 | 0.797 | 87–90 | 0.792 | 0.09 pp |

**Analysis.**

* GAP is worse than global max: test 0.7766 vs 0.7903 (−1.36 pp, 110 images), ROC AUC 0.861 vs 0.868, F1 0.752 vs
  0.767; val 0.7924 vs 0.7985 (−0.6 pp), best val loss 0.4419 vs 0.4304. The test difference is ≈ 2 standard errors
  of an unpaired difference (≈ 0.65 pp); a paired McNemar test needs per-image outputs of 06 (not yet generated).
  Recall and specificity drop by the same amount (0.719 vs 0.733 and 0.828 vs 0.842, both −1.4 pp): the operating
  point did not move, the classes are separated worse overall (lower AUC).
* It is not overfitting: train acc at the best epoch is also lower (0.795 vs 0.800), and at every LR level the GAP
  model sits 0.3–0.8 pp below the max model on val. The GAP head fits the data worse, not generalizes worse.
* GAP starts faster (val ≥ 0.70 at epoch 8 vs 10, ≥ 0.75 at 17 vs 21: the gradient reaches all 9 positions instead of
  one), but reaches its plateau earlier (first LR cut after epoch 33 vs 49) and lower.
* Likely reason: VWW asks whether a person is present anywhere, an OR over positions, which max pooling
  implements directly. Averaging dilutes a person that activates only one or two of the 9 cells; in 58 % of the
  test person images the largest person covers less than 1/9 of the image (15 % less than 2 %). The receptive
  fields of the last cells are much larger than one cell, and specificity fell as much as recall, so this is a
  hypothesis, not a proven cause; the planned per-person-size analysis can test it (recall of 06 vs 07 by
  `max_person_frac`, and false positives on "no person" images with a tiny person).
* The val→test drop is larger for GAP (1.6 pp vs 0.8 pp); with one seed this may be chance.
* Conclusion: the max (= global max at 96×96) head stays in the baseline; 06 remains the base for the next changes.

Files: `results/edgedcnet9_bn_rlr_gap_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 logits + BN + LR plateau + stem 8 with zero padding, 96×96 (notebook 08, 2026-12-09)

Change against notebook 06 (the base; max-pool head): the stem has 8 filters instead of 3 and a ZeroPadding2D(1)
before it (valid conv, as in the blocks). Stem output 48×48×8 instead of 47×47×3; block 1's depthwise conv works on
8 channels and its 1×1 conv maps 8 → 6; from block 2 on everything is unchanged. 12,084 deployed parameters (+220,
+1.9 %), ~1.36 M MACs instead of 0.86 M (estimate). The padding is bundled with the stem change (expected effect
negligible). git `5845cfb`. Session 62 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_rlr_96_seed25` (stem 3) | 98 | 78 | 0.4304 | 0.7985 | 24.2 | 39.5 min |
| `edgedcnet9_bn_rlr_stem8pad_96_seed25` (stem 8) | 119 | 99 | 0.4029 | 0.8136 | 27.8 | 55.1 min |

LR reductions after epochs 77, 88, 107, 115 (1e-3 → 6.25e-5); the best epoch was at LR 2.5e-4.

| LR | Epochs | Mean val acc | Mean train acc | Mean epoch-to-epoch change of val acc |
|---:|---:|---:|---:|---:|
| 1e-3 | 1–77 | 0.768 | 0.771 | 0.98 pp |
| 5e-4 | 78–88 | 0.809 | 0.812 | 0.52 pp |
| 2.5e-4 | 89–107 | 0.812 | 0.816 | 0.23 pp |
| 1.25e-4 | 108–115 | 0.814 | 0.818 | 0.09 pp |
| 6.25e-5 | 116–119 | 0.813 | 0.818 | 0.11 pp |

**Analysis.**

* Clear gain from 220 parameters: test 0.8054 vs 0.7903 (+1.51 pp, 122 images; ≈ 2.4 standard errors of an
  unpaired difference), ROC AUC 0.886 vs 0.868 (+1.8 pp), F1 0.788 vs 0.767; val 0.8136 vs 0.7985 (+1.5 pp), best
  val loss 0.4029 vs 0.4304. Val and test agree on the size of the gain. First student above 80 % on test.
* The gain is mostly recall: 0.768 vs 0.733 (+3.5 pp, 134 fewer missed persons) at almost the same specificity
  (0.839 vs 0.842). The model finds more persons, as expected if the 3-channel stem was discarding information
  needed to see them.
* The stem was a real bottleneck: train acc rises with val (0.816 vs 0.796 at the best epoch), still with no
  overfitting (train − val ≈ 0.3 pp). The model is still capacity-limited, so wider later layers (planned 09) are
  the logical next step.
* Learning is faster and lasts longer: val ≥ 0.75 at epoch 19 (06: 21), ≥ 0.78 at 29 (06: 34), ≥ 0.80 at 53 (06:
  never). The first LR cut came only after epoch 77 (06: 49), i.e. the model kept improving at LR 1e-3 for longer.
  The run is longer (119 epochs, 55 min) and an epoch is 15 % slower (27.8 vs 24.2 s; more computation at 48×48).
* Effect of the zero padding alone is not separated; it adds one pixel row/column of input coverage and ~2 % MACs,
  so the gain is attributed to the 8 stem filters.
* 08 becomes the new base.

Files: `results/edgedcnet9_bn_rlr_stem8pad_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128, 96×96 (notebook 09, 2026-12-10)

One change against notebook 08 (the base): the block channels double at every stride-2 block and stay in the
stride-1 blocks, starting from the 8 stem channels: 8, 16, 16, 32, 32, 64, 64, 128, 128 (08: 6, 12, 12, 24, 24, 48,
48, 48, 48). The head gets a 128-dim vector. 37,354 deployed parameters (08: 12,084; mostly the 1×1 convs of blocks 8
and 9), ~1.93 M MACs (08: 1.36 M, estimate), largest activation unchanged (48×48 stage). git `a557e5e`. Session
52 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_rlr_stem8pad_96_seed25` (6…48) | 119 | 99 | 0.4029 | 0.8136 | 27.8 | 55.1 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25` (8…128) | 101 | 81 | 0.3928 | 0.8206 | 26.7 | 44.9 min |

LR reductions after epochs 41, 65, 75, 89, 97 (1e-3 → 3.1e-5); the best epoch was at LR 1.25e-4.

| LR | Epochs | Mean val acc | Mean train acc | Train − val | Mean change of val acc |
|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–41 | 0.749 | 0.757 | 0.8 pp | 1.71 pp |
| 5e-4 | 42–65 | 0.812 | 0.820 | 0.8 pp | 0.36 pp |
| 2.5e-4 | 66–75 | 0.817 | 0.828 | 1.2 pp | 0.42 pp |
| 1.25e-4 | 76–89 | 0.819 | 0.832 | 1.4 pp | 0.12 pp |
| 6.25e-5 | 90–97 | 0.819 | 0.835 | 1.5 pp | 0.10 pp |
| 3.1e-5 | 98–101 | 0.819 | 0.835 | 1.6 pp | 0.13 pp |

**Analysis.**

* Gain again, smaller than from the stem: test 0.8170 vs 0.8054 (+1.15 pp, 93 images; ≈ 1.8 standard errors of an
  unpaired difference), balanced accuracy 0.814 vs 0.803, ROC AUC 0.893 vs 0.886, F1 0.797 vs 0.788; val 0.8206 vs
  0.8136 (+0.7 pp), best val loss 0.3928 vs 0.4029. Val and test agree in direction.
* This time the gain is in specificity: 0.865 vs 0.839 (+2.6 pp, 112 fewer false alarms), precision 0.835 vs 0.810,
  while recall stays (0.763 vs 0.768, 19 more missed persons). The wider late layers (6×6 and 3×3 maps) separate
  person-like clutter from persons better, but do not find more persons; the misses (≈ 24 % of persons) are
  probably the small ones that the late low-resolution layers cannot recover.
* First sign of a generalization gap: train − val at the best epoch 1.1 pp (08: 0.3 pp), train − val loss 0.023
  (08: 0.004), growing to 1.6 pp at the lowest LR. Not harmful yet (val still improves), but the model is no longer
  purely capacity-limited; regularization (dropout, which is 0.1 on a 128-dim vector) may start to matter.
* Diminishing returns per parameter: +220 parameters (stem) gave +1.5 pp, +25 k parameters (late channels) +1.15 pp.
  On the MCU the cost is mostly Flash (≈ 37 KB of INT8 weights instead of ≈ 12 KB) and ~40 % more MACs; the arena
  does not change.
* Faster learning (val ≥ 0.80 at epoch 30, 08: 53) and a shorter run (101 epochs). Epoch time is not higher (26.7 s):
  the GPU time is dominated by the early high-resolution layers, which did not change.
* 09 becomes the new base.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 … + channels 8…128 + internal resolution 6×6, 96×96 (notebook 10, 2026-12-11)

One change against notebook 09 (the base): block 8 has stride 1 instead of 2, so blocks 8 and 9 work on a 6×6 map
instead of 3×3 (strides 1, 2, 1, 2, 1, 2, 1, 1, 1). The head is GlobalMaxPooling2D (MaxPool2D(3×3) on a 6×6 map would
give 2×2; on a 3×3 map GMP is identical to the old head, verified), so it still takes the maximum over all positions,
now 36 instead of 9. Same channels and parameters (37,354 deployed); ~2.64 M MACs instead of ~1.93 M (+37 %, estimate);
largest activation unchanged (48×48 stage). Dropout stays 0.1. git `24e260a`. Session 55 min.

| Run | Epochs run | Best epoch | Best val loss | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25` (3×3) | 101 | 81 | 0.3928 | 0.8206 | 26.7 | 44.9 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_res6_96_seed25` (6×6) | 99 | 79 | 0.3844 | 0.8263 | 29.9 | 49.3 min |

LR reductions after epochs 58, 71, 87, 95 (1e-3 → 6.25e-5); the best epoch was at LR 2.5e-4.

| LR | Epochs 09 | Val acc 09 | Train − val 09 | Epochs 10 | Val acc 10 | Train − val 10 |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–41 | 0.749 | 0.8 pp | 1–58 | 0.766 | 0.4 pp |
| 5e-4 | 42–65 | 0.812 | 0.8 pp | 59–71 | 0.819 | 0.8 pp |
| 2.5e-4 | 66–75 | 0.817 | 1.2 pp | 72–87 | 0.823 | 1.0 pp |
| 1.25e-4 | 76–89 | 0.819 | 1.4 pp | 88–95 | 0.825 | 1.1 pp |
| 6.25e-5 | 90–97 | 0.819 | 1.5 pp | 96–99 | 0.825 | 1.3 pp |

**Analysis.**

* Accuracy on test is practically unchanged: 0.8185 vs 0.8170 (+0.15 pp, 12 images, well within one standard error of
  ≈ 0.43 pp). Val is +0.57 pp (0.8263 vs 0.8206) and the best val loss is lower (0.3844 vs 0.3928); the threshold-free
  ROC AUC rises on both splits (test 0.8975 vs 0.8934, val 0.9052 vs 0.9011). Direction consistent, size small.
* The operating point moved toward persons, which was the target: recall 0.778 vs 0.763 (+1.45 pp, 55 fewer missed
  persons), but specificity 0.855 vs 0.865 (−1.0 pp, 43 more false alarms), so accuracy is a wash. The finer final map
  helps to find persons the 3×3 map missed; whether these are the small ones needs the per-person-size analysis.
* No more overfitting than 09, rather less: train − val at the best epoch 0.73 pp (09: 1.12 pp), and lower at every
  LR level. Taking the maximum over 36 instead of 9 positions does not make the model fit the training set more
  closely; the dropout question from 09 is therefore not more urgent.
* Learning: the model stays longer at LR 1e-3 (first cut after epoch 58 vs 41) with higher val accuracy there
  (0.766 vs 0.749); val ≥ 0.82 at epoch 62 (09: 66).
* Cost: +37 % MACs (≈ 2.64 M vs 1.93 M) for the same parameters and arena; on the GPU +12 % time per epoch. On the
  MCU the latency of blocks 8–9 grows ~4×, the total by roughly a quarter to a third (to be measured).
* Verdict: a small, consistent gain in val loss, AUC and recall, but no significant accuracy gain on test for ~37 %
  more computation.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_res6_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 (09) + Hinton knowledge distillation, T = 4, α = 0.9, 96×96 (notebook 12, 2026-12-11)

One change against notebook 09 (the base): the loss. L = α · T² · KL(teacher_T ‖ student_T) + (1 − α) · CE(y,
student) with T = 4 and α = 0.9 (α = weight of the distillation term). Teacher: float32 MobileNetV2 @160; its logits
come from notebook 11 (each image draws one of its 32 stored views per step; the view's parameters augment the 96×96
image). Same student, seed, optimizer, batch, LR plateau and early stopping as 09; validation / early stopping on the
CE with the true labels only (unaugmented val images, no teacher). git `48bde40`. Session 37 min (second Google
account, same Drive).

| Run | Epochs run | Best epoch | Best val loss (CE) | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|----------:|-----------:|
| `edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25` (09, CE) | 101 | 81 | 0.3928 | 0.8206 | 26.7 | 44.9 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_96_seed25` (KD) | 75 | 55 | 0.4339 | 0.8262 | 26.4 | 33.0 min |

LR reductions after epochs 44, 53, 63, 71 (1e-3 → 6.25e-5); the best epoch was at LR 2.5e-4.

| LR | Epochs 09 | Val acc 09 | Train − val 09 | Epochs KD | Val acc KD | Train − val KD | Val CE KD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–41 | 0.749 | 0.8 pp | 1–44 | 0.771 | 0.3 pp | 0.583 |
| 5e-4 | 42–65 | 0.812 | 0.8 pp | 45–53 | 0.822 | −0.2 pp | 0.456 |
| 2.5e-4 | 66–75 | 0.817 | 1.2 pp | 54–63 | 0.826 | 0.0 pp | 0.447 |
| 1.25e-4 | 76–89 | 0.819 | 1.4 pp | 64–71 | 0.828 | 0.0 pp | 0.441 |
| 6.25e-5 | 90–97 | 0.819 | 1.5 pp | 72–75 | 0.828 | 0.1 pp | 0.445 |

Test outputs, calibration (10 confidence bins): 09 mean confidence 0.828 at accuracy 0.817, ECE 0.016, NLL 0.404;
KD mean confidence 0.894 at accuracy 0.817, ECE 0.078, NLL 0.459, median |logit gap| 3.14 (09: 1.87). With one
temperature fitted on the test outputs (diagnostic only) the NLL becomes 0.400 at T = 1.85 for KD vs 0.402 at T = 1.12
for 09. Agreement with the teacher on test: 83.9 % (student right / teacher wrong 179, student wrong / teacher right
1,119); decision agreement 09 vs KD 86.2 %.

**Analysis.**

* Test accuracy is unchanged: 0.8172 vs 0.8170 (+2 images); ROC AUC 0.8956 vs 0.8934 (+0.2 pp), recall 0.764 vs
  0.763, specificity 0.864 vs 0.865. On val the KD student is better at every LR level (+0.9 pp at 1.25e-4: 0.828 vs
  0.819) and its best val accuracy is 0.8262 vs 0.8206, but this does not carry over to the selected test model.
* KD removes the generalization gap: train (augmented) and val accuracy are equal at every LR level (09: up to
  1.5 pp apart). The soft targets act as a regularizer, as expected.
* Faster: val ≥ 0.80 at epoch 24 (09: 30), ≥ 0.82 at 38 (09: 66); 75 epochs instead of 101.
* **The KD student is over-confident, and this distorts the selection criterion.** It copies the teacher's logit
  scale (median |logit gap| 3.1 vs 1.9), but the teacher's confidence reflects 93 % accuracy and the student's 82 %:
  mean confidence 0.894 at 0.817 accuracy (ECE 0.078 vs 0.016). The val CE with the true labels therefore stays
  higher (0.434 vs 0.393) and noisier, although the val accuracy is higher. After a temperature correction the
  likelihood is the same as 09's (0.400 vs 0.402), so the ranking quality is not worse, only the scale.
* Consequence for early stopping and the LR plateau: both watch this inflated, noisy val CE. The best-CE epoch was 55
  (val acc 0.826), while the val accuracy kept rising to 0.831 at epoch 67, and the run stopped at 75. The CE picks
  epochs by confidence, not by accuracy, so the KD model may have been selected (and its LR reduced) too early.
  With the current criterion the result of this run is "KD = 09 on test"; whether KD helps cannot be decided until
  the selection criterion fits distillation.
* Decision flips: 09 and KD disagree on 13.8 % of the test images (1,113), so they are different models with the same
  accuracy; the planned per-person-size analysis will show where each one wins.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 (09) + Hinton KD, T = 4, α = 0.9, selection by the val KD loss, 96×96 (notebook 12b, 2026-12-11)

Same as notebook 12 except the selection criterion: early stopping and the LR plateau watch the **val KD loss**
(α · T² · KL + (1 − α) · CE on the clean val images, with the teacher's logits of the clean val images,
`val_logits_clean.npy`, computed once in the notebook; teacher val accuracy reproduced, 0.93179). Val CE and val
accuracy are logged as `val_ce` / `val_acc`. git `525cc22`. Session 76 min (second Google account, same Drive).

| Run | Epochs run | Best epoch | Best val loss | Val CE (best) | Val acc (best) | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|--------------:|---------------:|----------:|-----------:|
| 09 (CE) | 101 | 81 | 0.3928 (CE) | 0.3928 | 0.8206 | 26.7 | 44.9 min |
| 12 (KD, selected by val CE) | 75 | 55 | 0.4339 (CE) | 0.4339 | 0.8262 | 26.4 | 33.0 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_vkd_96_seed25` (12b, KD, selected by val KD loss) | 148 | 128 | 0.9934 (KD) | 0.4275 | 0.8311 | 26.0 | 64.2 min |

LR reductions after epochs 70, 91, 108, 118, 126, 136, 144 (1e-3 → 1e-5); the best epoch was at LR 3.125e-5.
The first reduction came at epoch 70 (12: 44). Val accuracy ≥ 0.80 at epoch 25, ≥ 0.82 at 43, ≥ 0.83 at 76
(09: 30 / 66 / never). Maximum val accuracy 0.8337 (epoch 96).

| LR | Epochs | Val acc | Train − val | Val CE |
|---:|---:|---:|---:|---:|
| 1e-3 | 1–70 | 0.784 | 0.7 pp | 0.556 |
| 5e-4 | 71–91 | 0.826 | 0.9 pp | 0.444 |
| 2.5e-4 | 92–108 | 0.830 | 1.1 pp | 0.435 |
| 1.25e-4 | 109–118 | 0.831 | 1.3 pp | 0.428 |
| 6.25e-5 … 1e-5 | 119–148 | 0.830 | 1.3–1.6 pp | 0.427 |

Calibration (test): mean confidence 0.900 at accuracy 0.830, ECE 0.071, NLL 0.446 (09: 0.828 / 0.817, ECE 0.016,
NLL 0.404; 12: ECE 0.078, NLL 0.459). Agreement with the teacher on test: 85.3 % (12: 83.9 %; student right /
teacher wrong 170, student wrong / teacher right 1,011).

Paired comparison on test (McNemar, exact binomial on the discordant images):

| Pair | First right, second wrong | First wrong, second right | Δ accuracy | p |
|---|---:|---:|---:|---:|
| 09 vs 12b | 507 | 608 | +1.25 pp | 0.0027 |
| 12 vs 12b | 449 | 548 | +1.23 pp | 0.0019 |
| 09 vs 12 | 555 | 557 | +0.02 pp | 0.98 |

Test accuracy by group (`max_person_frac` from `vww_metadata.csv.gz`; "no person, tiny person" = labelled no person
but containing a person below the 0.5 % threshold):

| Group | n | 09 | 12 | 12b |
|---|---:|---:|---:|---:|
| person, largest < 2 % of the image | 584 | 0.536 | 0.515 | 0.565 |
| person, 2–10 % | 1,465 | 0.782 | 0.767 | 0.818 |
| person, > 10 % | 1,751 | 0.824 | 0.845 | 0.882 |
| no person, tiny person | 501 | 0.776 | 0.731 | 0.761 |
| no person, clean | 3,758 | 0.877 | 0.882 | 0.860 |

**Analysis.**

* **KD helps once the selection criterion fits it.** Test accuracy 0.8295 vs 0.8170 for 09 (+1.25 pp, 101 more
  correct images), ROC AUC 0.906 vs 0.893, F1 0.817 vs 0.797. The difference is significant in the paired test
  (McNemar p = 0.003; 12 vs 12b p = 0.002), unlike 12 vs 09 (p = 0.98). Val agrees: 0.8311 vs 0.8206.
* The only change from 12 is the criterion. With the val KD loss the run trains twice as long at the first LR levels
  (first reduction after epoch 70 instead of 44) and stops at 148 instead of 75. The val KD loss falls smoothly where
  the val CE was noisy, so it does not stop or cut the LR early. This confirms the diagnosis from notebook 12.
* **The gain is in recall:** 0.809 vs 0.763 (+4.6 pp, 173 more persons found), specificity 0.848 vs 0.865 (−1.7 pp,
  72 more false alarms). Persons are found better in every size group, most for medium and large persons (+3.6 pp
  at 2–10 %, +5.9 pp above 10 %), +2.9 pp for the smallest (< 2 %). The loss is on clean no-person images (−1.7 pp);
  on no-person images with a tiny person it stays close to 09 (−1.6 pp). The teacher's knowledge about what a person
  looks like transfers; its sensitivity to tiny persons that the 96×96 input can no longer resolve does not.
* **Still over-confident:** ECE 0.071, mean confidence 0.900 at 0.830 accuracy (09: 0.016). The KD student keeps the
  teacher's logit scale. This does not hurt the accuracy, but matters for any later use of the probabilities
  (threshold choice) and for the INT8 output range; a temperature or lower T could fix it.
* The regularizing effect seen in 12 is smaller here: the train − val gap grows to 1.3 pp at the low LR levels,
  close to 09 (1.4–1.5 pp), because the run trains much longer at small LRs.
* Cost: the same model as 09 (37,354 parameters, same MACs and arena); only training changes (+43 % train time,
  plus the one-time teacher targets of notebook 11).

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_vkd_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 (09) + Hinton KD, T = 2, α = 0.9, selected by the val KD loss, 96×96 (notebook 13, 2026-12-11)

One change against notebook 12b (the KD base): the temperature, T = 4 → T = 2. α = 0.9 (weight of the distillation
term), selection on the val KD loss (whose values are not comparable across temperatures), everything else as 12b.
The trainer is compiled with `weighted_metrics=[]` (silences the harmless Keras `sample_weight` warning; no effect on
the computation). git `0c664ba`. Session 75 min.

| Run | Epochs run | Best epoch | Val CE (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|------------:|----------:|-----------:|
| 09 (CE) | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 26.7 | 44.9 min |
| 12b (KD T = 4) | 148 | 128 | 0.4275 | 0.8311 | 0.8337 | 26.0 | 64.2 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T2_a09_vkd_96_seed25` (13, KD T = 2) | 148 | 128 | 0.4015 | 0.8314 | 0.8335 | 26.8 | 66.0 min |

LR reductions after epochs 35, 89, 104, 119, 127, 136, 144 (1e-3 → 1e-5); best epoch at LR 3.125e-5 (best val KD
loss 0.5709). Val accuracy ≥ 0.80 at epoch 23, ≥ 0.82 at 42, ≥ 0.83 at 96 (12b: 25 / 43 / 76).

| LR | Epochs | Val acc | Train − val | Val CE |
|---:|---:|---:|---:|---:|
| 1e-3 | 1–35 | 0.758 | 0.4 pp | 0.529 |
| 5e-4 | 36–89 | 0.820 | 0.7 pp | 0.423 |
| 2.5e-4 | 90–104 | 0.828 | 1.0 pp | 0.407 |
| 1.25e-4 | 105–119 | 0.830 | 1.1 pp | 0.405 |
| 6.25e-5 … 1e-5 | 120–148 | 0.831–0.832 | 1.2–1.4 pp | 0.402 |

Calibration (test): mean confidence 0.879 at accuracy 0.824, ECE 0.054, NLL 0.419 (12b: 0.900 / 0.830, ECE 0.071,
NLL 0.446; 09: ECE 0.016, NLL 0.404); median |logit gap| 2.77 (12b 3.33, 09 1.87). Agreement with the teacher on
test: 84.3 % (12b: 85.3 %).

Paired comparison on test (McNemar, exact):

| Pair | First right, second wrong | First wrong, second right | Δ accuracy | p |
|---|---:|---:|---:|---:|
| 09 vs 13 | 532 | 590 | +0.72 pp | 0.089 |
| 12b vs 13 | 545 | 502 | −0.53 pp | 0.19 |

Decision agreement 12b vs 13: 87.0 %.

Test accuracy by group (as in 12b):

| Group | n | 09 | 12b (T 4) | 13 (T 2) |
|---|---:|---:|---:|---:|
| person, largest < 2 % of the image | 584 | 0.536 | 0.565 | 0.553 |
| person, 2–10 % | 1,465 | 0.782 | 0.818 | 0.799 |
| person, > 10 % | 1,751 | 0.824 | 0.882 | 0.861 |
| no person, tiny person | 501 | 0.776 | 0.761 | 0.731 |
| no person, clean | 3,758 | 0.877 | 0.860 | 0.871 |

**Analysis.**

* **T = 2 does not improve the accuracy over T = 4.** On val the two runs are equal (0.8314 vs 0.8311 at the best
  epoch, maximum 0.8335 vs 0.8337), on test 13 is 0.53 pp lower (0.8242 vs 0.8295), but the paired test does not
  separate them (p = 0.19). Against 09 the gain shrinks to +0.72 pp and is no longer significant (p = 0.089).
  Within one seed, T = 2 and T = 4 are equivalent in accuracy; T = 4 remains the best KD result on test.
* **The calibration improves, as expected.** A lower T makes the loss saturate on easy images, so the student
  copies less of the teacher's logit scale: median |logit gap| 2.77 instead of 3.33, ECE 0.054 instead of 0.071, val
  CE 0.4015 instead of 0.4275 (09: 0.3928). The over-confidence is reduced, not removed.
* **The operating point moves back toward 09:** recall 0.790 (12b 0.809, 09 0.763), specificity 0.855 (12b 0.848,
  09 0.865). Person groups lose 1–2 pp against 12b but stay above 09; the clean no-person images recover (0.871 vs
  0.860). The weakest group is "no person, tiny person" (0.731, −4.6 pp vs 09): the sharper targets carry more of the
  teacher's "person" votes for tiny persons below the 0.5 % threshold.
* Training dynamics: the first LR reduction came early (after epoch 35, 12b: 70), from a plateau of the val KD loss
  at the first LR level; the run still reached the same val accuracy and length (148 epochs, best 128).
* For the accuracy goal the temperature is not the lever: T = 4 → 2 changes the confidence, not the decisions.
  The next KD runs should vary α (weight of the true labels) or move to the planned longer training and other KD
  types.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_kd_T2_a09_vkd_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 (09) + Hinton KD, T = 4, α = 0.5, selected by the val KD loss, 96×96 (notebook 14, 2026-12-12)

One change against notebook 12b (the KD base): α = 0.9 → 0.5 (α = weight of the distillation term; with the T² factor
the KD term still carries ~70 % of the loss at α = 0.5, ~96 % at α = 0.9). T = 4, selection on the val KD loss
(α·T²·KL + (1 − α)·CE on the clean val images, values not comparable across α), everything else as 12b. Session 70 min.

| Run | Epochs run | Best epoch | Val CE (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|------------:|----------:|-----------:|
| 09 (CE) | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 26.7 | 44.9 min |
| 12b (KD T 4, α 0.9) | 148 | 128 | 0.4275 | 0.8311 | 0.8337 | 26.0 | 64.2 min |
| 13 (KD T 2, α 0.9) | 148 | 128 | 0.4015 | 0.8314 | 0.8335 | 26.8 | 66.0 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a05_vkd_96_seed25` (14, KD T 4, α 0.5) | 133 | 113 | 0.4153 | 0.8295 | 0.8322 | 27.8 | 61.6 min |

LR reductions after epochs 54, 94, 109, 121, 129; best epoch at LR 1.25e-4 (best val KD loss 0.7613). Val accuracy
≥ 0.80 at epoch 27, ≥ 0.82 at 55, ≥ 0.83 at 106 (12b: 25 / 43 / 76).

| LR | Epochs | Val acc | Train − val | Val CE |
|---:|---:|---:|---:|---:|
| 1e-3 | 1–54 | 0.777 | 0.4 pp | 0.532 |
| 5e-4 | 55–94 | 0.822 | 1.1 pp | 0.434 |
| 2.5e-4 | 95–109 | 0.828 | 1.4 pp | 0.422 |
| 1.25e-4 | 110–121 | 0.829 | 1.5 pp | 0.419 |
| 6.25e-5 … 3.1e-5 | 122–133 | 0.830 | 1.6 pp | 0.415 |

Train accuracy at the best epoch 0.843 (on the augmented views), val 0.8295: gap 1.4 pp (12b 1.25 pp, 13 1.3 pp,
09 1.1 pp).

Calibration (test): mean confidence 0.885 at accuracy 0.826, ECE 0.060, NLL 0.430 (12b: ECE 0.071, NLL 0.446; 13:
0.054 / 0.419; 09: 0.016 / 0.404); median |logit gap| 2.97 (12b 3.33, 09 1.87). Agreement with the teacher on test:
85.0 % (12b 85.4 %).

Paired comparison on test (McNemar, exact):

| Pair | First right, second wrong | First wrong, second right | Δ accuracy | p |
|---|---:|---:|---:|---:|
| 09 vs 14 | 544 | 616 | +0.89 pp | 0.037 |
| 12b vs 14 | 530 | 501 | −0.36 pp | 0.38 |
| 13 vs 14 | 509 | 523 | +0.17 pp | 0.69 |

Decision agreement 12b vs 14: 87.2 %.

Test accuracy by group:

| Group | n | 09 | 12b (T 4, α 0.9) | 13 (T 2, α 0.9) | 14 (T 4, α 0.5) |
|---|---:|---:|---:|---:|---:|
| person, largest < 2 % of the image | 584 | 0.536 | 0.565 | 0.553 | 0.555 |
| person, 2–10 % | 1,465 | 0.782 | 0.818 | 0.799 | 0.795 |
| person, > 10 % | 1,751 | 0.824 | 0.882 | 0.861 | 0.880 |
| no person, tiny person | 501 | 0.776 | 0.761 | 0.731 | 0.755 |
| no person, clean | 3,758 | 0.877 | 0.860 | 0.871 | 0.864 |

**Analysis.**

* **α = 0.5 does not improve the accuracy over α = 0.9.** Test 0.8259 vs 0.8295 (−0.36 pp, p = 0.38), val 0.8295 vs
  0.8311 at the best epoch (maximum 0.8322 vs 0.8337). Against 09 the gain is +0.89 pp and still significant
  (p = 0.037), between 13 (+0.72 pp) and 12b (+1.25 pp). Within one seed the three KD runs (T 4 / T 2, α 0.9 / 0.5)
  are statistically indistinguishable from each other (pairwise p 0.19–0.69); all three beat 09 by ~0.7–1.3 pp.
* **More weight on the true labels did not stop the transfer of the teacher's errors.** On images the teacher gets
  wrong, 09 → 14 fixes 52 and adds 67 (net +15; 12b: +16); on images the teacher gets right 564 fixed, 477 new (net
  −87; 12b: −117). Lowering α removes part of the useful transfer, not the harmful one: with the T² factor the
  teacher's term still dominates the gradient, and on the ~5 % of training images where the teacher is wrong the CE
  term is too weak to overrule it.
* Calibration and operating point lie between 12b and 13 (ECE 0.060, median |logit gap| 2.97; recall 0.797,
  specificity 0.851): α acts on the logit scale like T, not on the decisions.
* **The student is capacity-limited, also under KD.** In all KD runs the train accuracy on the augmented views stops
  at ~0.84 (teacher: 95 % on the clean training images) with a train − val gap of only 1.2–1.6 pp: the network cannot fit even
  the training set well, so a better target signal (T, α) has little to act on. This closes the Hinton
  hyperparameter group: T ∈ {2, 4} and α ∈ {0.5, 0.9} all give the same accuracy within the noise of one seed; 12b
  stays the best KD result.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a05_vkd_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Student: EdgeDCNet9 (09) + He initialization, 96×96 (notebook 15, 2026-12-12)

One change against notebook 09 (the student base, plain CE, no distillation): the weight initialization,
`build_edgedcnet9(init='he')`. Stem, 1×1 convs and Dense: He truncated normal, Var = 2 / fan_in (keras
`he_normal`); depthwise 3×3: Var = 2 / 9 with the true fan_in 9 (`VarianceScaling(2, mode='fan_out')`, because Keras
counts fan_in = 9·C for a (3, 3, C, 1) kernel). BN layers default. 09 used the Keras default GlorotUniform, which
with ReLU6 gives 2–3× too small variance in the 1×1 convs and (C+1)× too small in the depthwise convs (up to 129× in
block 9). Checked before the run: var·fan_in ≈ 2 in every layer; without BN the signal after block 9 is ~0.1 with He
versus ~10⁻¹⁰ with Glorot. git `a1748ef`. Session 51 min.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|----------------:|---------------:|------------:|----------:|-----------:|
| 09 (Glorot) | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 26.7 | 44.9 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_he_96_seed25` (15, He) | 100 | 80 | 0.4034 | 0.8135 | 0.8136 | 26.2 | 43.7 min |

LR reductions after epochs 61, 79, 88, 96 (09: 41, 65, 75, 89, 97). Val accuracy ≥ 0.75 / 0.78 / 0.80 / 0.81 at
epochs 21 / 28 / 50 / 66 (09: 13 / 21 / 30 / 42).

| LR | 09: epochs | 09: val acc | 09: train − val | 15: epochs | 15: val acc | 15: train − val |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–41 | 0.749 | 0.8 pp | 1–61 | 0.752 | 0.3 pp |
| 5e-4 | 42–65 | 0.812 | 0.8 pp | 62–79 | 0.807 | 1.2 pp |
| 2.5e-4 | 66–75 | 0.817 | 1.2 pp | 80–88 | 0.812 | 1.4 pp |
| 1.25e-4 | 76–89 | 0.819 | 1.4 pp | 89–96 | 0.812 | 1.6 pp |
| ≤ 6.25e-5 | 90–101 | 0.819 | 1.5 pp | 97–100 | 0.812 | 1.7 pp |

Test: accuracy 0.8098 (09: 0.8170, −0.72 pp), ROC AUC 0.891 (0.893), recall 0.765 (0.763), specificity 0.850
(0.865). McNemar 09 vs 15: 618 images right only for 09, 560 only for 15, p = 0.097; decision agreement 85.4 %.

| Group | n | 09 | 15 |
|---|---:|---:|---:|
| person, < 2 % of the image | 584 | 0.536 | 0.536 |
| person, 2–10 % | 1,465 | 0.782 | 0.781 |
| person, > 10 % | 1,751 | 0.824 | 0.829 |
| no person, tiny person | 501 | 0.776 | 0.752 |
| no person, clean | 3,758 | 0.877 | 0.862 |

**Analysis.**

* **He initialization does not help the BN student; if anything it is slightly worse** (test −0.72 pp, not
  significant: p = 0.097; val −0.71 pp). The loss is entirely in specificity (−1.5 pp on clean no-person images,
  −2.4 pp on no-person images with a tiny person); the person groups are unchanged.
* **The expected benefit does not exist with BN.** He fixes the forward signal at initialization, but BN after every
  convolution already renormalizes each layer, so the network computes the same function for any scale of the
  weights. This confirms that the initial plateau of 03/04 was solved by BN (05), not by an initializer.
* **Learning is slower.** 15 needs 50 epochs to reach val 0.80 (09: 30) and stays 61 epochs at LR 1e-3 (09: 41).
  A plausible explanation (not separately tested): with BN the output is invariant to the weight scale, the gradient
  scales with 1 / ‖w‖, and Adam's steps have a fixed size, so the *relative* update – the effective learning rate –
  scales with 1 / ‖w‖ (van Laarhoven 2017; Hoffer et al. 2018). He makes the depthwise kernels √(C+1) = 3–11× larger
  than Glorot (the 1×1 convs ~1.4–1.7×), i.e. the depthwise layers learn up to ~11× more slowly at the same LR. The
  LR schedule then ends the run at a worse point.
* Train accuracy at the best epoch stays at ~0.82–0.83 for both: the limit is the capacity, not the initialization.
  Decision: 09 (Glorot) stays the student base; the He option stays in `build_edgedcnet9` (`init='he'`) for the
  no-BN control (original + He) if needed for the thesis text.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_he_96_seed25/{training.json,training_history.csv,training_curves.png,test_outputs_float32.csv}`;
model on Drive in `models/student/`.

### Assistant: "asistent cnn", pre-activation residual CNN with standard 3×3 convolutions, 96×96 (notebook 16, 2026-12-12)

First of the two teacher-assistant candidates (TAKD, Mirzadeh et al. 2020), trained from scratch with plain CE, same
protocol as 09 (Adam 1e-3, batch 128, LR plateau, early stopping on val loss with patience 20, same augmentations,
seed 25). `build_asistent('cnn')`: Rescaling → stem Conv 3×3 stride 2 (padded, 12 filters) → 48×48 → four stages of
pre-activation blocks (BN → ReLU6 → Conv 3×3 → BN → ReLU6 → Conv 3×3): 48×48×12 ×2, 24×24×24 ×2, 12×12×48 ×2,
6×6×80 ×2; residual addition only where the shape is unchanged (5 additions, no 1×1 shortcut convolutions) → BN →
ReLU6 → GAP → Dropout 0.2 → Dense(2) logits. 306,422 Keras parameters, **304,594 deployed** (8.2× 09), ~41 M MACs
(21× 09). git `c617f0d`. Session 59 min.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|----------------:|---------------:|------------:|----------:|-----------:|
| 09 (student base) | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 26.7 | 44.9 min |
| `asistent_cnn_96_seed25` (16) | 57 | 37 | 0.3220 | 0.8602 | 0.8664 (epoch 55) | 56.2 | 53.4 min |

LR reductions after epochs 33, 45, 53. Train / val accuracy: epoch 10 0.817 / 0.817, epoch 25 0.860 / 0.856, best
epoch 37 0.881 / 0.860, last epoch 57 0.906 / 0.863.

Test (8,059 images), Keras float32: **accuracy 0.8564**, precision 0.8575, recall 0.8342, F1 0.8457, specificity
0.8763, ROC AUC 0.9293; confusion TP/FP/TN/FN 3170 / 527 / 3732 / 630. Calibration: mean confidence 0.872, ECE 0.018,
NLL 0.335.

McNemar (exact, test): against 09 the assistant alone is right on 764 images, 09 alone on 446 (+3.94 pp, p = 5·10⁻²⁰);
against 12b 674 / 457 (+2.69 pp, p = 1·10⁻¹⁰); against the teacher (float, 160×160) the teacher alone is right on 809,
the assistant alone on 185 (−7.75 pp).

| Test accuracy by group | 09 | 12b | **asistent cnn** | Teacher |
|---|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | **0.887** | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | **0.798** | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | **0.610** | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | **0.837** | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | **0.907** | 0.978 |

**Analysis.**

* **The assistant does what it was built for: it sits between the student and the teacher.** 85.64 % on the test
  split, +3.94 pp over 09 and +2.69 pp over the best distilled student 12b (both highly significant), −7.75 pp to the
  teacher. On the 09 → teacher scale it covers 34 % of the gap ((85.64 − 81.70) / (93.39 − 81.70)), with the same
  96×96 input as the student, no pretraining and no distillation. It is at the level of the MLPerf Tiny reference
  MobileNetV1 0.25 (~85–86 %) and above the 85 % target set for EdgeDCNet – but with 8× the student's parameters and
  21× its MACs, so it is a reference point and a teacher, not the answer to the target.
* **It is better in every group**, most in the groups where capacity was suspected: large persons +8.3 pp over 09
  (0.907) and persons < 2 % +7.4 pp (0.610, already close to the teacher's 0.656 at 160×160). On clean no-person
  images the gain is only +1.0 pp (0.887 against the teacher's 0.974): false alarms on animals and person-like scenes
  remain the largest single block of errors (426 of 1,157). Recognizing "what is not a person" seems to need more
  than 300 K parameters trained from scratch on ~100 K images – the teacher has ImageNet pretraining.
* **First model with clear overfitting.** Train and val accuracy are equal up to epoch ~25; at the best epoch the gap
  is 2.1 pp and at the end 4.3 pp (0.906 / 0.863). The val loss reaches its minimum at epoch 37 and then rises,
  while val accuracy keeps creeping up to 0.866 at epoch 55, so early stopping on val loss ends training after 57
  epochs (09: 101). Regularization (dropout, weight decay, stronger augmentation) would probably add a little here;
  distillation itself is a regularizer, so the assistant is a better candidate to gain from KD than the student,
  which is exactly question (a) of the TAKD plan.
* **Well calibrated** (ECE 0.018, like 09), so its soft labels for the student will not carry the over-confidence
  seen in the distilled students.
* Errors split (★ table): 1,157 errors, 348 shared with the teacher, 809 (69.9 %) on images the teacher gets right;
  agreement with the teacher 87.7 % (09: 83.7 %, 12b: 85.4 %).
* Not measured on the ESP32-S3 yet; with ~41 M MACs it would be roughly an order of magnitude slower than 09.

### Assistant: "asistent ds", pre-activation residual network with depthwise separable blocks (EdgeDCNet style), 96×96 (notebook 17, 2026-12-12)

Second teacher-assistant candidate, identical to notebook 16 in everything except the convolution type: each block is
BN → ReLU6 → DepthwiseConv 3×3 → BN → ReLU6 → Conv 1×1 (the EdgeDCNet block in pre-activation order). Stem Conv 3×3
stride 2 (16 filters) → stages 48×48×32 ×1, 24×24×64 ×2, 12×12×128 ×3, 6×6×256 ×4; residual addition only where the
shape is unchanged (6 additions) → BN → ReLU6 → GAP → Dropout 0.2 → Dense(2). 301,538 Keras parameters, **293,890
deployed**, ~21 M MACs (half of the CNN assistant). Same protocol and seed as 09 / 16. git `c617f0d`. Session 73 min.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|----------------:|---------------:|------------:|----------:|-----------:|
| `asistent_cnn_96_seed25` (16) | 57 | 37 | 0.3220 | 0.8602 | 0.8664 | 56.2 | 53.4 min |
| `asistent_ds_96_seed25` (17) | 60 | 40 | 0.3463 | 0.8508 | 0.8508 | 68.6 | 68.6 min |

LR reductions only after epochs 48 and 56: the best epoch is still at LR 1e-3. Train / val accuracy: epoch 11
0.825 / 0.821, epoch 26 0.866 / 0.849, best epoch 40 0.889 / 0.851, last epoch 60 0.935 / 0.848.

Test (8,059 images), Keras float32: **accuracy 0.8470**, precision 0.8464, recall 0.8253, F1 0.8357, specificity
0.8664, ROC AUC 0.9233; confusion TP/FP/TN/FN 3136 / 569 / 3690 / 664. Calibration: mean confidence 0.883, ECE 0.037,
NLL 0.364.

McNemar (exact, test): against 09 725 / 483 images (+3.00 pp, p = 4·10⁻¹²); against 12b 630 / 489 (+1.75 pp,
p = 3·10⁻⁵); **against the CNN assistant 503 / 579 (−0.94 pp, p = 0.023)**; against the teacher 195 / 895.

| Test accuracy by group | 09 | 12b | asistent cnn | **asistent ds** | Teacher |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.887 | **0.881** | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.798 | **0.758** | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | 0.610 | **0.623** | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | 0.837 | **0.823** | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | 0.907 | **0.894** | 0.978 |

**Analysis.**

* **Depthwise separable is slightly worse than standard convolutions at the same parameter budget**: 84.70 % against
  85.64 % (−0.94 pp, p = 0.023), worse in every group except the smallest persons (0.623 against 0.610), with half the
  MACs. Both assistants are far above the student (+3.0 pp over 09, +1.75 pp over 12b) and cover 26 % (DS) and 34 %
  (CNN) of the 09 → teacher gap.
* **The DS assistant overfits much more.** The train–val gap is 3.9 pp at the best epoch and 8.7 pp at the end
  (0.935 / 0.848), against 2.1 / 4.3 pp for the CNN. The val loss stops improving at epoch 40, while the LR is still
  1e-3, so the LR plateau rule never got to act before the best epoch. The parameters of the DS network sit almost
  entirely in the wide 1×1 convolutions of the last stages (6×6×256), which fit the training set easily but add little
  spatial reasoning.
* **The two assistants disagree on 13.4 % of the test images** (CNN right / DS wrong 579, the reverse 503): they
  learned partly different things, so an ensemble or both as teachers would be possible later.
* Calibration is still reasonable (ECE 0.037; CNN 0.018).
* Errors split (★ table): 1,233 errors, 338 shared with the teacher, 895 (72.6 %) on images the teacher gets right;
  agreement with the teacher 86.5 %.
* **For the TAKD plan the CNN assistant is the stronger candidate** (more accurate, better calibrated, less
  overfitting). The DS assistant has the argument of being architecturally closer to EdgeDCNet (same block type), which
  Mirzadeh et al. consider helpful for the teacher–student match.

### Assistant: "asistent cnn" + Hinton KD from the teacher, T = 4, α = 0.9, selected by the val KD loss, 96×96 (notebook 18, 2026-12-13)

TAKD step 1: the CNN assistant of notebook 16 trained again from scratch, now distilled from the float32 MobileNetV2
teacher with the 12b recipe (L = α·T²·KL(teacher_T ‖ assistant_T) + (1 − α)·CE, T = 4, α = 0.9; the same 32 stored
views per training image from notebook 11; early stopping and LR plateau on the val KD loss). Architecture, dropout
0.2, seed 25, Adam 1e-3, batch 128 and augmentations as in 16; 304,594 deployed parameters. Run
`asistent_cnn_kd_T4_a09_vkd_96_seed25`, model in `models/asistent/`. git `5aa485a`. Session 110 min.

| Run | Epochs run | Best epoch | Val KD loss (best) | Val CE (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|-------------------:|--------------:|---------------:|------------:|----------:|-----------:|
| `asistent_cnn_96_seed25` (16, CE) | 57 | 37 | – | 0.3220 | 0.8602 | 0.8664 (epoch 55) | 56.2 | 53.4 min |
| `asistent_cnn_kd_T4_a09_vkd_96_seed25` (18) | 107 | 87 | 0.5931 | 0.3129 | **0.8838** | 0.8856 (epoch 98) | 57.2 | 102.0 min |

LR reductions after epochs 50, 67, 82, 95, 103 (LR at the best epoch 1.25e-4). Train / val accuracy at the best
epoch 0.912 / 0.884 (gap 2.8 pp), at the end 0.914 / 0.885 (2.9 pp). Mean train − val gap per LR level, 16 → 18:
1e-3 1.90 → 1.84 pp, 5e-4 2.73 → 2.36, 2.5e-4 3.59 → 2.63, 1.25e-4 3.96 → 2.90. Val CE: minimum 0.3085 at epoch 62,
0.3156 at the end (16: minimum 0.3220 at epoch 37, 0.3421 at the end).

Test (8,059 images), Keras float32: **accuracy 0.8791**, precision 0.8929, recall 0.8450, F1 0.8683, specificity
0.9096, ROC AUC 0.9437; confusion TP/FP/TN/FN 3211 / 385 / 3874 / 589. Calibration: mean confidence 0.928, ECE 0.049,
NLL 0.331 (16: 0.872, 0.018, 0.335). Decision agreement with the teacher 90.3 % (16: 87.7 %).

McNemar (exact, test): against 16 the distilled assistant alone is right on 512 images, 16 alone on 329 (**+2.27 pp,
p = 3·10⁻¹⁰**); against 09 855 / 354 (+6.22 pp, p = 3·10⁻⁴⁸); against 12b 731 / 331 (+4.96 pp, p = 3·10⁻³⁵);
against the DS assistant (17) 629 / 370 (+3.21 pp, p = 2·10⁻¹⁶); against the teacher 170 / 611 (−5.47 pp).

| Test accuracy by group | 09 | 12b | asistent cnn (16) | **asistent cnn + KD (18)** | Teacher |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.887 | **0.920** | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.798 | **0.828** | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | 0.610 | 0.598 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | 0.837 | **0.851** | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | 0.907 | **0.922** | 0.978 |

**Analysis.**

* **The same KD recipe gives the larger network almost twice the gain.** 87.91 % on test, +2.27 pp over the same
  assistant trained with CE (16), highly significant (p = 3·10⁻¹⁰); EdgeDCNet9 gained +1.25 pp (09 → 12b, p = 0.003).
  Relative to the room the teacher leaves, KD closes 29 % of the assistant's gap ((87.91 − 85.64) / (93.39 − 85.64))
  against 11 % for EdgeDCNet9. This answers question (a) of the TAKD plan for one seed: a student with more capacity
  absorbs clearly more of the teacher's knowledge, which supports the reading that the small KD gain of EdgeDCNet9 is
  a capacity limit, not a limit of the recipe. Caveat: 16 was stopped early by its rising val CE (57 epochs), so part
  of the gain may be regularization and longer training rather than "knowledge"; but even 16's best val accuracy at
  any epoch (0.8664) is 1.9 pp below 18 (0.8856).
* **The gain is where the teacher's ImageNet knowledge was expected to help.** Clean no-person images +3.3 pp
  (errors 426 → 299, the largest single change) and no-person images with a tiny person +3.0 pp: fewer false alarms
  on animals and person-like scenes; specificity 0.876 → 0.910. Persons 2–10 % and > 10 % +1.4–1.5 pp. Only tiny
  persons (< 2 %) do not improve (0.610 → 0.598, 7 images, within noise): they are mostly the teacher's own errors.
* **KD reduced the overfitting, it did not add to it.** The train − val gap at the best epoch (2.8 pp) is larger than
  16's (2.1 pp) only because 18's best epoch lies at a 4× lower LR; at every LR level the gap is smaller with KD
  (e.g. 2.5e-4: 2.6 vs 3.6 pp), the val CE does not run away (0.309–0.316 over the last 45 epochs, 16: 0.322 → 0.342)
  and val accuracy keeps rising until epoch ~98, so training ran 107 epochs instead of 57. The remaining ~3 pp gap is
  a mild overfit that additional regularization could still reduce.
* **KD transfers knowledge and some errors, as for the student.** On images the teacher gets right KD fixes 455
  errors of 16 and introduces 257 (net −198); on images the teacher gets wrong 57 / 72 (net +15, 12b: +16). Of 974
  remaining errors 363 are shared with the teacher and 611 (62.7 %) are on images the teacher gets right (★ table).
* **Over-confident like the distilled students, but less so.** Mean confidence 0.928 at accuracy 0.879 (ECE 0.049;
  16: 0.018; 12b: 0.071); NLL is still slightly better than 16 (0.331 vs 0.335). The mean logit margin grows from
  3.97 (16) to 5.07 (teacher: 5.84, 12b: 4.28). As a teacher for TAKD its soft labels at T = 4 are therefore
  somewhat softer than the MobileNetV2's (mean P(true class) on test 0.715 vs 0.756).
* **As a teacher assistant it sits almost exactly in the middle.** 81.70 % (09) → 87.91 % (assistant) → 93.39 %
  (teacher): 6.2 pp below and 5.5 pp above, i.e. 53 % of the way from the student to the teacher, with 8× the
  student's parameters (the teacher has ~59×). This is the setting in which Mirzadeh et al. (2020) report the TAKD
  gain. Next step (plan): its logits for the same 32 views (notebook 19), then TAKD assistant → 09 (notebook 20),
  compared with 12b.
* Not measured on the ESP32-S3 (it is a teacher, not a deployment candidate).

### Assistant outputs for distillation, the same K = 32 views (notebook 19, 2026-12-13)

TAKD step 2, nothing trained: the distilled CNN assistant of notebook 18 computes its logits for the same 32
augmentation views of every training image as the teacher in notebook 11 (the same `aug_params.npy`; the parameters
are applied to the 96×96 image exactly as in the distillation trainer), for the unaugmented training images and for
the clean val images (for the val KD loss of notebook 20). Stored in
`data/kd/asistent_cnn_kd_T4_a09_vkd_96_seed25_k32_seed25/` (same layout as the teacher's folder). Colab T4, float32,
5.4 min for 33 passes over the train split (teacher: 40.7 min). git `4727055`.

Check: the saved assistant reproduces notebook 18 exactly (val accuracy 0.8838, test accuracy 0.87914, identical
confusion matrices; test logits within 4·10⁻⁵ of `test_outputs_float32.csv`); stored logits equal a direct
recomputation (3·10⁻⁶).

| Training images | n | Error, clean (assistant / teacher) | Accuracy over the views (assistant / teacher) | Decision changes between views (assistant / teacher) | Majority of views wrong (assistant) | Mean P(true class), T = 4 (assistant / teacher) |
|---|---:|---:|---:|---:|---:|---:|
| no person, no person annotation | 47,466 | 3.8 % / 1.6 % | 0.960 / 0.975 | 19.6 % / 10.5 % | 2.2 % | 0.698 / 0.720 |
| no person, tiny person (< 0.5 %) | 6,529 | 12.2 % / 9.0 % | 0.889 / 0.890 | 35.3 % / 28.9 % | 8.2 % | 0.622 / 0.624 |
| person, largest < 2 % of the image | 7,505 | 37.9 % / 28.7 % | **0.584 / 0.739** | 49.2 % / 39.4 % | **40.9 %** | 0.565 / 0.617 |
| person, 2–10 % | 19,633 | 10.8 % / 6.7 % | 0.883 / 0.939 | 23.9 % / 14.3 % | 10.4 % | 0.768 / 0.797 |
| person, > 10 % | 22,572 | 3.8 % / 1.7 % | 0.961 / 0.985 | 11.2 % / 4.9 % | 3.1 % | 0.878 / 0.896 |
| all | 103,705 | 8.1 % / 5.0 % | 0.914 / 0.948 | 21.7 % / 13.3 % | 7.1 % | 0.736 / 0.759 |

Assistant vs teacher on the same views: decision agreement 93.3 %, correlation of the logit gaps (person − no person)
0.948; on the 6.7 % of views where they disagree the teacher is right in 75.5 %. Mean |logit gap| 5.32 vs 5.81;
median gap of clean no-person images −3.65 vs −3.95, of persons > 10 % +10.35 vs +10.86. Clean val images: decision
agreement 90.0 %.

**Analysis.**

* **The assistant's soft labels are a slightly weaker, slightly softer copy of the teacher's.** 93 % of the view
  decisions agree and the logit gaps correlate at 0.95; the assistant has even inherited the teacher's asymmetry
  (no-person images at a median gap of about −3.7, persons at about +10), i.e. it passes on the same "less confident
  on no person" signal. Its soft labels are a little softer overall (P(true) at T = 4 0.736 vs 0.759).
* **It is weaker and less stable on every group of training images**: 8.1 % clean error against the teacher's 5.0 %,
  and its decision changes between the views of an image twice as often (21.7 % vs 13.3 %), so the targets the
  student sees for one image vary more from epoch to epoch.
* **The big difference is tiny persons.** On persons < 2 % of the image the assistant is right on only 58 % of the
  views (teacher 74 %) and wrong in the majority of views for 41 % of these images: for most tiny persons it teaches
  "no person". A student distilled from it should therefore lose some of the tiny-person recall that 12b gained from
  the teacher. On the groups where the student's teacher-right errors lie (clean no-person images: 481 of 12b's 1,011;
  large persons: 179) the assistant is still right on 96 % of the views.
* **This is the TAKD trade-off in numbers:** where the two disagree, the teacher is right three times out of four,
  so the assistant knows less; in exchange its function is computed from the same 96×96 input by a network only 8×
  larger than the student, which is the "closer, easier to imitate" argument of Mirzadeh et al. (2020). Notebook 20
  measures which side weighs more.
* Both teachers fit the training images better than unseen ones (assistant 91.4 % over the views vs 88.4 % val;
  teacher 94.8 % vs 93.2 %), the assistant by more: part of its soft labels on the training images is memorization.

Files: `results/asistent_cnn_kd_T4_a09_vkd_96_seed25/kd_targets_k32{.json,.png}`; arrays on Drive (above).

### Student: EdgeDCNet9 (09) + TAKD from the distilled CNN assistant, T = 4, α = 0.9, selected by the val KD loss, 96×96 (notebook 20, 2026-12-13)

TAKD step 3: the 12b recipe with one change, the source of the soft labels. The student (09 architecture, from
scratch, seed 25, Adam 1e-3, batch 128, LR plateau, ES patience 20 on the val KD loss) learns from the distilled CNN
assistant of notebook 18 (87.91 % test, 304 K parameters, 96×96 input) instead of the MobileNetV2 teacher: its logits
for the same 32 stored views per training image and for the clean val images (notebook 19). T = 4, α = 0.9. Chain:
MobileNetV2 @160 → asistent cnn @96 → EdgeDCNet9 @96. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_takd_cnn_T4_a09_vkd_96_seed25`. git `c3ac249`. Session 64 min.

| Run | Epochs run | Best epoch | Val KD loss (best) | Val CE (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|-------------------:|--------------:|---------------:|------------:|----------:|-----------:|
| 09 (CE) | 101 | 81 | – | 0.3928 | 0.8206 | 0.8211 | 26.7 | 44.9 min |
| 12b (KD from the teacher) | 148 | 128 | 0.9934 | 0.4275 | 0.8311 | 0.8337 | 26.0 | 64.2 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_takd_cnn_T4_a09_vkd_96_seed25` (20, KD from the assistant) | 124 | 104 | 0.5991 | 0.4115 | **0.8411** | 0.8418 (epoch 93) | 26.4 | 54.5 min |

The val KD losses are not comparable (different soft labels). LR reductions after epochs 54, 65, 82, 98, 112, 120;
best epoch at LR 6.25e-5. Val accuracy ≥ 0.80 at epoch 23, ≥ 0.82 at 34, ≥ 0.83 at 48 (12b: 25 / 43 / 76).

| LR | Epochs (20) | Val acc 20 / 12b | Train − val 20 / 12b | Val CE 20 / 12b | Train KD term 20 / 12b |
|---:|---:|---:|---:|---:|---:|
| 1e-3 | 1–54 | 0.787 / 0.784 | 0.0 / 0.7 pp | 0.539 / 0.556 | 1.13 / 1.42 |
| 5e-4 | 55–65 | 0.834 / 0.826 | −0.2 / 0.9 pp | 0.427 / 0.444 | 0.73 / 1.01 |
| 2.5e-4 | 66–82 | 0.837 / 0.830 | 0.0 / 1.1 pp | 0.418 / 0.435 | 0.69 / 0.96 |
| 1.25e-4 | 83–98 | 0.840 / 0.831 | 0.0 / 1.2 pp | 0.409 / 0.428 | 0.66 / 0.94 |
| 6.25e-5 … 1.6e-5 | 99–124 | 0.840 / 0.831 | 0.1 / 1.3–1.5 pp | 0.408 / 0.428 | 0.65 / 0.92 |

Train accuracy (true labels, augmented views) at the best epoch 0.8405, val 0.8411 (12b: 0.8436 / 0.8311).

Test (8,059 images), Keras float32: **accuracy 0.8278**, precision 0.8293, recall 0.7992, F1 0.8140, specificity
0.8533, ROC AUC 0.9051; confusion TP/FP/TN/FN 3037 / 625 / 3634 / 763. Val: accuracy 0.8411, F1 0.8311, ROC AUC
0.9176. Calibration (test): mean confidence 0.899, ECE 0.071, NLL 0.446 (12b: 0.900 / 0.071 / 0.446); median |logit
gap| 3.26 (12b 3.33). Decision agreement on test with the assistant 86.9 % (12b 86.8 %, 09 85.0 %), with the teacher
85.1 % (12b 85.4 %).

McNemar (exact, test): against 12b, 20 alone is right on 491 images, 12b alone on 505 (**−0.17 pp, p = 0.68**);
against 09 598 / 511 (+1.08 pp, p = 0.010); against 13 521 / 492 (+0.36 pp, p = 0.38); against 14 494 / 479
(+0.19 pp, p = 0.65); against the assistant 321 / 735 (−5.14 pp).

| Test accuracy by group | 09 | 12b (KD from teacher) | **20 (KD from assistant)** | Assistant (18) | Teacher |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.866 | 0.920 | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.760 | 0.828 | 0.868 |
| Person < 2 % (584) | 0.536 | **0.565** | 0.534 | 0.598 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | **0.818** | 0.797 | 0.851 | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | **0.889** | 0.922 | 0.978 |

**Analysis.**

* **TAKD does not beat direct KD on the test split.** 82.78 % against 82.95 % for 12b (−0.17 pp, p = 0.68; the two
  disagree on 12.4 % of the images); +1.08 pp over 09 (p = 0.010) against 12b's +1.25 pp. For one seed the answer to
  question (b) of the TAKD plan is no: a teacher assistant halfway between the student and the teacher does not help
  EdgeDCNet9 more than the teacher itself.
* **The validation split says the opposite, so the comparison is not settled.** Val accuracy is 0.8411 against 0.8311
  (+1.0 pp), and the difference holds at every LR level (+0.7–0.9 pp), not only at the selected epoch. The val − test
  difference of 20 (1.33 pp) is the largest of all runs (12b 0.16 pp, 09 0.36, 13 0.72, 14 0.36, assistant 0.47), and
  20 is the first model whose val accuracy equals its training accuracy. Both splits are held out (val is only used
  for selection), so one of the two results is a fluctuation of a single run; only repeated seeds (or a third held-out
  set such as the Wake Vision test split) can decide. Test stays the criterion of the thesis.
* **The student imitates the assistant much more easily – and still ends at the same ceiling.** The KD term (the
  distance to the soft labels) is about 30 % lower than with the teacher at every LR level (0.65 vs 0.92 at the end),
  val accuracy rises faster (≥ 0.83 at epoch 48 vs 76) and the train − val gap disappears (0.0 vs 1.2 pp). This is
  the "smaller gap, easier to imitate" effect TAKD relies on. But the training accuracy against the true labels stops
  at 0.84 with either teacher (0.8405 vs 0.8436): whichever soft labels it gets, the 37 K-parameter student reaches
  the same fit. Together with question (a) (the 304 K assistant gains twice as much from the same KD) this points to
  the student's capacity, not the teacher–student gap, as the limit.
* **It inherits the assistant's weakness on tiny persons, as notebook 19 predicted.** Persons < 2 % 0.534 (12b 0.565,
  back to 09's level) and 2–10 % 0.797 (12b 0.818); recall 0.799 vs 0.809. In exchange slightly more clean no-person
  images (0.866 vs 0.860) and large persons (0.889 vs 0.882) are right; specificity 0.853 vs 0.848. The net is zero.
* **What it transfers.** Against 09, on images the teacher gets right 539 errors fixed and 439 new (net −100; 12b:
  −117); on images the teacher gets wrong +13 (12b +16). Split by the assistant instead: on images the assistant gets
  right 20 gains net −120 errors, 12b −124 (direct KD from the teacher fixes these as well); on images the assistant
  gets wrong 20 adds +33, 12b +23 – the assistant's own errors are passed on. On test 20 agrees with the assistant no
  more than 12b does (86.9 % vs 86.8 %).
* **Calibration and deployment unchanged.** Over-confident exactly like 12b (ECE 0.071, NLL 0.446); same graph as
  09/12b, so the same latency and arena on the ESP32-S3 (not converted yet).

### Teacher attention maps for attention transfer, the same K = 32 views (notebook 21, 2026-12-13)

Nothing trained: the float32 MobileNetV2 teacher computes, for the same 32 views of every training image as in
notebook 11 (same `aug_params.npy`) and for the clean val images, its attention maps (Zagoruyko & Komodakis 2017: mean
over the channels of the squared activations, area-resized to the student's map size, flattened, L2-normalized) of
three layers, paired with the ends of the student's last three resolution stages:

| Pair | Student layer (09, 96×96) | Teacher layer (160×160) | Stored map |
|---|---|---|---|
| 1 | `b5_pw_relu6`, 12×12×32 | `block_5_add`, 20×20×32 | 12×12 |
| 2 | `b7_pw_relu6`, 6×6×64 | `block_12_add`, 10×10×96 | 6×6 |
| 3 | `b9_pw_relu6`, 3×3×128 | `out_relu`, 5×5×1280 | 3×3 |

Stored next to the notebook 11 files (`at_maps.npy` (103,705, 32, 189) float16, 1.25 GB; `at_maps_clean.npy`;
`val_at_maps_clean.npy`; `at_meta.json`). Colab T4, 36.4 min (session 40 min). git `cb9191d`.

Checks: the teacher reproduces its test result (0.9339, identical confusion matrix); the logits computed in the same
pass are **identical** to the stored logits of notebook 11 for all 32 views (max difference 0.0, decision agreement
100 %) and to the val logits of 12b (val accuracy 0.93179), so the maps belong to exactly the views the KD runs use.
All maps are unit vectors per layer (norms 0.9996–1.0004 after float16 storage).

| Layer (map) | Cosine, view vs clean image (same image) | Cosine, two random images | Mean largest share of one position |
|---|---:|---:|---:|
| 12×12 | 0.940 | 0.873 | 0.036 (uniform: 0.007) |
| 6×6 | 0.965 | 0.920 | 0.086 (uniform: 0.028) |
| 3×3 | 0.941 | 0.870 | 0.341 (uniform: 0.111) |

**Analysis.**

* **The maps point at the right things.** In the preview (`kd_at_maps_k32_preview.png`) the 6×6 and 3×3 maps of a
  person image concentrate on the person, in a street scene on the small persons next to the bus, while no-person
  images spread the attention over the horizon or the vehicle. This is the "where to look" signal attention transfer
  passes to the student.
* **A large common component.** Maps of two random images have a cosine similarity of 0.87–0.92 (L2-normalized maps
  of non-negative values are never orthogonal, and every map has activation everywhere); the image-specific part is
  the smaller deviation from this common shape. Augmentation changes the maps less than a change of image does
  (0.94–0.97), so the stored maps follow the content of each view. With the measurement before notebook 22 (12b's own
  maps already reach a cosine of 0.73–0.90 with the teacher's on 256 calibration images), this suggests the useful
  AT signal is modest; notebook 22 reports the val cosine of both students.
* **The 3×3 layer is the most selective** (on average one of 9 positions holds 34 % of the map, 3× uniform) and,
  with the per-position mean of the reference loss, carries most of the AT loss.

Files: `results/teacher_mobilenetv2_160_seed25/kd_at_maps_k32{.json,_preview.png}`; arrays on Drive (above).

### Student: EdgeDCNet9 (09) + Hinton KD + attention transfer from the teacher, T = 4, α = 0.9, β = 50, 96×96 (notebook 22, 2026-12-13)

One change against 12b: one more loss term, attention transfer (Zagoruyko & Komodakis 2017) with the teacher maps
of notebook 21: L = α·T²·KL + (1 − α)·CE + β/2 · Σ_layers mean((A_student − A_teacher)²), β = 50, three layer pairs
(student 12×12 / 6×6 / 3×3 at the ends of blocks 5, 7, 9). Student 09 from scratch, everything else as 12b; early
stopping and LR plateau on the total val loss (KD + AT on the clean val images). Run
`edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_at50_vkd_96_seed25`. git `cb9191d`. Session 70 min.

| Run | Epochs run | Best epoch | Val CE (best) | Val acc (best) | Max val acc | s / epoch | Train time |
|-----|-----------:|-----------:|--------------:|---------------:|------------:|----------:|-----------:|
| 12b (KD) | 148 | 128 | 0.4275 | 0.8311 | 0.8337 | 26.0 | 64.2 min |
| 20 (KD from the assistant) | 124 | 104 | 0.4115 | 0.8411 | 0.8418 | 26.4 | 54.5 min |
| `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_at50_vkd_96_seed25` (22, KD + AT) | 134 | 114 | 0.4326 | 0.8307 | 0.8319 (epoch 98) | 27.4 | 61.1 min |

LR reductions after epochs 59, 71, 89, 99, 108, 122, 130 (LR at the best epoch 3.1e-5). Val accuracy ≥ 0.83 first at
epoch 91 (12b: 76). AT loss (unweighted): 0.025 in epoch 1, 0.0124 on average at LR 1e-3, 0.0108 from LR 5e-4 on
(train = val = 0.0108 at the best epoch); at the best epoch the AT term is 23 % of the total loss. Train accuracy at
the best epoch 0.8387 (12b 0.8436).

Test (8,059 images), Keras float32: **accuracy 0.8285**, precision 0.8293, recall 0.8013, F1 0.8150, specificity
0.8528, ROC AUC 0.9058; confusion TP/FP/TN/FN 3045 / 627 / 3632 / 755. Val: accuracy 0.8307, F1 0.8204, ROC AUC
0.9097. Calibration (test): mean confidence 0.898, ECE 0.069, NLL 0.441 (12b 0.071 / 0.446). Decision agreement
with the teacher on test 84.7 % (12b 85.4 %).

| Cosine similarity with the teacher's attention maps, clean val images | 12×12 | 6×6 | 3×3 |
|---|---:|---:|---:|
| 12b (KD without AT) | 0.858 | 0.903 | 0.725 |
| **22 (KD + AT)** | **0.957** | **0.975** | **0.960** |
| teacher: two random images (notebook 21) | 0.873 | 0.920 | 0.870 |

McNemar (exact, test): against 12b, 22 alone is right on 497 images, 12b alone on 505 (**−0.10 pp, p = 0.83**);
against 09 619 / 526 (+1.15 pp, p = 0.007); against 20 503 / 497 (+0.07 pp, p = 0.87).

| Test accuracy by group | 09 | 12b | 20 (TAKD) | **22 (KD + AT)** | Teacher |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.866 | 0.865 | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.760 | 0.764 | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | 0.534 | 0.555 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | 0.797 | 0.808 | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | 0.889 | 0.878 | 0.978 |

**Analysis.**

* **Attention transfer did what it is meant to do, and accuracy did not move.** The student's attention maps became
  much closer to the teacher's (cosine on val 0.86 / 0.90 / 0.72 → 0.96 / 0.98 / 0.96; the 3×3 map, the most
  selective one, changed most), i.e. the student now looks at the same places as the teacher. Test accuracy is
  82.85 % against 82.95 % for 12b (−0.10 pp, p = 0.83), val 0.8307 against 0.8311; no group of images changes by
  more than ~1 pp, the clean no-person images stay at 0.865 (12b 0.860, teacher 0.974).
* **The AT term is learned early and then stays flat.** It halves in the first epochs (0.025 → 0.012) and is
  constant at 0.0108 from the first LR reduction on, equal on train and val: matching the maps is easy for the
  student and does not compete with the KD term (train KD term at the best epoch 0.98, 12b 0.93).
* **Consequence for the thesis.** Knowing *where* the teacher looks is not what the student lacks: with the teacher's
  attention reproduced almost exactly it still reaches the same ~84 % training and ~83 % test accuracy. Its errors
  are in *what* it computes at those places (the error analysis above: animals and person-like scenes called
  persons, partial persons missed). This is a fourth observation for the capacity finding (★ below). Plain FitNets,
  which match the full feature maps through a regressor rather than only their spatial energy, is the next feature
  method of the plan; with this result its expected gain for the 37 K student is small as well.
* One seed, β = 50 only (chosen to make the AT term the same order as the KD term); calibration and deployment as 12b.

### Teacher at the student's resolution: MobileNetV2 α = 1.0, 96×96 (notebook 23, 2026-12-14)

The notebook 02 recipe with one change, the input 160×160 → 96×96 (the student's `vww_96` arrays, made directly from
the COCO originals): ImageNet weights, head GAP → Dropout 0.2 → Dense(2) logits, phase 1 frozen backbone (Adam 1e-3),
phase 2 whole network (Adam 1e-5), early stopping on val loss with patience 5 in each phase, mixed precision, seed
25. 2,260,546 parameters (as at 160). Run `teacher_mobilenetv2_96_seed25`, model in `models/teacher/`. git `ec27ae8`.
Session 26 min.

| Run | Phase 1 epochs (best) | Phase 1 val acc | Phase 2 epochs (best) | Val acc (best) | s / epoch (phase 2) |
|---|---:|---:|---:|---:|---:|
| `teacher_mobilenetv2_160_seed25` (02) | 9 (4) | 0.8905 | 16 (11) | 0.9320 | 209 |
| `teacher_mobilenetv2_96_seed25` (23) | 10 (5) | 0.8669 | 13 (8) | 0.9090 | 88 |

Test (8,059 images), Keras float32: **accuracy 0.9045**, precision 0.9270, recall 0.8655, F1 0.8952, specificity
0.9392, ROC AUC 0.9650; confusion TP/FP/TN/FN 3289 / 259 / 4000 / 511. Val: accuracy 0.9088, F1 0.9022, ROC AUC
0.9667. Calibration (test): mean confidence 0.922, ECE 0.018, NLL 0.233. Train accuracy at the end of phase 2: 0.932.

Against the teacher at 160×160 (McNemar, exact): 160 alone right on 374 images, 96 alone on 137 (−2.94 pp,
p = 2·10⁻²⁶); decision agreement 93.7 %. Against the distilled CNN assistant (18): 490 / 286 (+2.53 pp, p = 2·10⁻¹³).

| Test accuracy by group | 09 | 12b | Assistant + KD (18) | **MobileNetV2 @96 (23)** | MobileNetV2 @160 |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.920 | **0.953** | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.828 | 0.836 | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | 0.598 | 0.584 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | 0.851 | 0.866 | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | 0.922 | **0.959** | 0.978 |

**Analysis.**

* **The same network loses 2.9 pp when it sees 96×96 instead of 160×160** (90.45 % vs 93.39 %, p = 2·10⁻²⁶). Of
  the 11.7 pp between the 160×160 teacher and the student 09 (or 10.4 pp to 12b), about a quarter is the input
  resolution and three quarters is the network (capacity and ImageNet pre-training): 93.4 → 90.4 (resolution)
  → 82.9 / 81.7 (12b / 09). This quantifies the capacity finding from the other side.
* **Resolution matters most for small persons**, as expected: persons < 2 % lose 7.2 pp (0.656 → 0.584), 2–10 %
  4.5 pp, the no-person images with a tiny person 3.2 pp; large persons (−1.9 pp) and clean no-person images
  (−2.1 pp) much less. At 96×96 the tiny persons are at the level of the 37 K student (12b 0.565): for them the
  input resolution, not the network, is the limit.
* **The student's main weakness is not resolution.** On clean no-person images (the largest error group of every
  EdgeDCNet model) MobileNetV2 at 96×96 is right on 95.3 % (12b 86.0 %), and on large persons on 95.9 % (12b 88.2 %):
  the same input carries the information, a larger pre-trained network uses it. 887 of 12b's 1,374 test errors
  (65 %) are images this 96×96 teacher classifies correctly (160×160 teacher: 1,011, 74 %).
* **It passes the ~90 % threshold of the plan** and is better calibrated than every distilled model (ECE 0.018).
  As a teacher it is 2.5 pp better than the distilled CNN assistant (also 96×96) and 2.9 pp weaker than the 160×160
  teacher, with the same input, the same views and the same feature-map sizes as the student (48, 24, 12, 6, 3),
  so next step of the plan: Hinton KD from it (12b recipe), then FitNets.
* Training was fast: 23 epochs, 26 min in total (the 160×160 teacher: 25 epochs, 66 min).

### Compression step 1: quantization-aware training (QAT, INT8) of 12b with the KD loss (notebook 24, 2026-12-14)

The trained 12b float model fine-tuned with simulated INT8 quantization (tensorflow-model-optimization 0.8.1, default
8-bit scheme: per-channel int8 weights, int8 activations with moving-average ranges, BN folded; the input
`Rescaling(1/255)` gets an output-only quantize config, `src/quant.py`) and the 12b loss (Hinton KD, T = 4,
α = 0.9, the same 32 teacher views, early stopping and LR plateau on the val KD loss). Adam 1e-4, LR halved after 4
epochs without improvement, patience 10, batch 128, seed 25. Op determinism off (no deterministic GPU kernel for the
fake-quantization gradient). The INT8 `.tflite` is converted in the notebook from the learned ranges (no
calibration set). Run `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_vkd_qat_96_seed25`. git `8db68df`. Session 17 min.

| Run | Epochs run | Best epoch | Val KD loss (best) | Val CE (best) | Val acc (best) | s / epoch | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12b (float, from scratch) | 148 | 128 | 0.9934 | 0.4275 | 0.8311 | 26.0 | 64.2 min |
| QAT of 12b (24) | 16 | 6 | 1.0037 | 0.4270 | 0.8316 | 43.9 | 11.7 min |

The val KD loss is 1.007 after the first QAT epoch (12b float: 0.993) and stays at 1.003–1.021 for 16 epochs; val
accuracy 0.829–0.832 throughout. LR reductions after epochs 5, 10, 14.

QAT Keras model (fake quantization computed in float32), test: accuracy 0.8280, precision 0.8224, recall 0.8103,
F1 0.8163, specificity 0.8439, ROC AUC 0.9058 (TP/FP/TN/FN 3079 / 665 / 3594 / 721); val 0.8311. Against the 12b
float model: 80 / 92 images (−0.15 pp, p = 0.40), decision agreement 97.9 %; against the 12b PTQ INT8 model
158 / 146 (+0.15 pp, p = 0.53). ECE 0.070.

INT8 `.tflite`: 86,208 B (PTQ 82,120 B), int8 input (scale 1, zero point −128) and output (scale 0.066), no float
tensor, ops `CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MUL, PAD, RESHAPE`; QAT Keras vs INT8 on the
1,500 calibration images: 99.6 % equal decisions.

| Test (8,059 images) | Accuracy | Recall | Specificity | ROC AUC | Flips vs 12b float | Logit gap vs 12b float: corr. / mean abs. diff. | Ties (q0 = q1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12b float (Keras) | 0.8295 | 0.8095 | 0.8483 | 0.9058 | – | – | – |
| 12b PTQ INT8 (PC) | 0.8265 | 0.8102 | 0.8415 | 0.9044 | 240 | 0.995 / 0.40 | 42 |
| 12b QAT, Keras (fake quantization) | 0.8280 | 0.8103 | 0.8439 | 0.9058 | 171 | – | – |
| **12b QAT INT8 (PC)** | **0.8252** | 0.8082 | 0.8403 | 0.9056 | 181 | 0.997 / 0.31 | 44 |

QAT INT8, TP/FP/TN/FN 3071 / 680 / 3579 / 729, precision 0.8187, F1 0.8134; with ties counted as "no person"
0.8272 (PTQ 0.8290). McNemar (exact): against 12b float 73 / 108 (−0.43 pp, p = 0.011); against 12b PTQ INT8
154 / 165 (−0.14 pp, p = 0.58); against its own QAT Keras model 20 / 43 (−0.29 pp, p = 0.005). PC interpreter
(reference kernels): 2.18 ms per invoke (PTQ: 2.18 ms).

**Analysis.**

* **QAT does not improve on PTQ for this model.** The INT8 model after QAT is at 82.52 %, PTQ at 82.65 %
  (−0.14 pp, p = 0.58): equal within noise, both below the float model (QAT −0.43 pp, p = 0.011; PTQ −0.30 pp).
  There was little to recover: PTQ already keeps the decisions on 97 % of the images, so the room for QAT was at
  most 0.05–0.3 pp, of the same size as the tie-rule effect.
* **The QAT model is numerically closer to the float model, but that does not turn into accuracy.** Its INT8 logit
  gap correlates at 0.997 with the float one (PTQ 0.995), mean deviation 0.31 vs 0.40, and it changes 181 decisions
  instead of 240 – but in both directions, with the same net loss.
* **The Keras simulation and the real INT8 model differ a little.** The QAT Keras model (fake quantization in
  float32) is 0.29 pp better than its own INT8 file (43 / 20 changed decisions, p = 0.005); the conversion
  (folding, real integer rounding of the requantization, the int8 output step) is not bit-exact to the simulation.
  The deployed INT8 number is the one that counts.
* **Conclusion for the thesis.** For a small ReLU6 + BatchNorm CNN with per-channel int8 weights, PTQ with a
  balanced 1,500-image calibration set is already essentially lossless, and QAT (17 min of fine-tuning with the KD
  loss) brings nothing measurable. QAT remains the tool for the combined compression steps (pruning + QAT,
  clustering + QAT), where the quantization error adds to the compression error.
* ESP32-S3: same graph as PTQ plus one RESHAPE, so the same latency and arena are expected; can be measured with
  the other compressed models.

### Student: EdgeDCNet9 (09) with block 2 at stride 1 – higher resolution in the early layers, CE, 96×96 (notebook 27, 2026-12-14)

The user's idea (2026-12-12): do not downsample so early. One change against 09: block 2 has stride 1 instead of 2,
so blocks 1–3 work on 48×48 and every later stage on twice the resolution of 09 (maps 48, 48, 48, 24, 24, 12, 12, 6,
6); the last map is 6×6, so the head is GlobalMaxPooling2D (the same global max as 09's MaxPool2D(3×3) on 3×3, as in
notebook 10). Channels and parameters unchanged (**37,354 deployed**), ~5.28 M MACs (09: 1.93 M, 2.7×), largest
activation 50×50×16 (arena estimate ~145 KB, internal SRAM). CE from scratch, everything else as 09. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_96_seed25`; interrupted after epoch 92 (Colab credits) and resumed from the
checkpoint on a second account. git `00020b0`.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | Train acc (best epoch) | s / epoch | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 09 | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 0.8319 | 26.7 | 44.9 min |
| 10 (block 8 stride 1) | 99 | 79 | 0.3844 | 0.8263 | – | – | 29.9 | – |
| `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_96_seed25` (27) | 114 | 94 | **0.3511** | **0.8404** | 0.8407 | **0.8582** | 52.8 | 100.3 min |

LR reductions after epochs 32, 52, 62, 74, 83, 91, 102 (best epoch at LR 1.56e-5). Val accuracy ≥ 0.82 at epoch 33.
Train − val gap 1.0 pp at LR 1e-3 and 5e-4, 1.5–1.85 pp afterwards (09: 1.1 pp at its best epoch).

Test (8,059 images), Keras float32: **accuracy 0.8378**, precision 0.8597, recall 0.7840, F1 0.8201, specificity
**0.8859**, ROC AUC 0.9169; confusion TP/FP/TN/FN 2979 / 486 / 3773 / 821. Val: accuracy 0.8404, F1 0.8273, ROC AUC
0.9215. Calibration (test): mean confidence 0.856, ECE 0.019, NLL 0.358 (09: 0.016 / 0.404). Decision agreement with
the teacher 86.0 %.

McNemar (exact, test): against 09, 27 alone is right on 630 images, 09 alone on 462 (**+2.08 pp, p = 4·10⁻⁷**);
against 10 644 / 488 (+1.94 pp, p = 4·10⁻⁶); against 12b (09 + KD) 584 / 517 (**+0.83 pp, p = 0.047**); against the
CNN assistant (16, 304 K parameters) 430 / 580 (−1.86 pp).

| Test accuracy by group | 09 | 10 | 12b (KD) | **27** | Assistant (16) | Teacher |
|---|---:|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.869 | 0.860 | **0.899** | 0.887 | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.747 | 0.760 | 0.786 | 0.798 | 0.868 |
| Person < 2 % (584) | 0.536 | 0.563 | 0.565 | 0.524 | 0.610 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.787 | 0.818 | 0.790 | 0.837 | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.841 | 0.882 | 0.865 | 0.907 | 0.978 |

**Analysis.**

* **The largest single gain of any EdgeDCNet change: +2.08 pp over 09 (83.78 %), without a single extra
  parameter**, and +0.83 pp over the distilled 12b (p = 0.047) without distillation. It is the first student whose
  training accuracy passes the ~84 % ceiling (0.858 at the best epoch; 09 0.832, every KD run 0.84): the network
  fits the data better with the same weights because it computes them over 4× more positions in blocks 3–9.
* **It reduces exactly the errors the user targeted, and not the ones I expected.** Clean no-person images:
  0.899 (09 0.877, 12b 0.860; false alarms 486 vs 571 for 09) – the first EdgeDCNet above the CNN assistant on this
  group; specificity 0.886. Large persons +4.2 pp. Tiny persons (< 2 %) do not improve (0.524). My prediction (based
  on MobileNetV2 at 96×96 having the same stride-2 first layer) was that early resolution would help small persons
  and not the false alarms; the data show the opposite. Notebook 10 (higher resolution only in the last two blocks)
  gave nothing, so what matters is the resolution of the middle blocks (24×24 / 12×12 instead of 12×12 / 6×6), where
  the student forms the part / object features; more positions there give the 1×1 convolutions more evidence per
  feature, which seems to help most to reject person-like scenes.
* **Cost: computation, not memory for the weights.** 2.7× MACs (5.28 M), so on the ESP32-S3 roughly 50–65 ms instead
  of 23 ms (estimate, to be measured); arena estimate ~145 KB, still internal SRAM; the same 37,354 parameters.
  Training took 53 s per epoch (2×).
* **Calibrated** (ECE 0.019), mild overfit (train − val 1.8 pp). Next natural steps: KD on this architecture (12b
  recipe), and its combination with the extra depth of notebook 25.

### Student: notebook 27 architecture (block 2 at stride 1) + Hinton KD, T = 4, α = 0.9, val KD loss, 96×96 (notebook 28, 2026-12-14)

The 12b recipe on the student of notebook 27: EdgeDCNet9 09 with block 2 at stride 1 (maps 48, 48, 48, 24, 24, 12,
12, 6, 6; GlobalMaxPooling2D head; 37,354 deployed parameters; 5.28 M MACs), from scratch, Hinton KD from the float32
MobileNetV2 teacher at 160×160 (T = 4, α = 0.9, the same 32 views of notebook 11, early stopping and LR plateau on
the val KD loss). Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed25`. git `dfc3e4f`. Session 141 min.

| Run | Epochs run | Best epoch | Val CE (best) | Val acc (best) | Max val acc | Train acc (best epoch) | s / epoch | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12b (09 + KD) | 148 | 128 | 0.4275 | 0.8311 | 0.8337 | 0.8436 | 26.0 | 64.2 min |
| 27 (CE) | 114 | 94 | 0.3511 | 0.8404 | 0.8407 | 0.8582 | 52.8 | 100.3 min |
| `..._b2s1_kd_T4_a09_vkd_96_seed25` (28) | 148 | 128 | 0.3385 | **0.8630** | 0.8644 (epoch 147) | 0.8722 | 51.6 | 127.2 min |

The LR stayed at 1e-3 until epoch 106 (first reduction), the best epoch is at LR 2.5e-4, and early stopping ended
the run at epoch 148 (LR 6.25e-5) while the val accuracy was still at its maximum (0.8644 at epoch 147). Val
accuracy ≥ 0.84 at epoch 45. Train − val gap at the best epoch 0.9 pp; maximum train accuracy 0.875.

Test (8,059 images), Keras float32: **accuracy 0.8563**, precision 0.8536, recall 0.8392, F1 0.8463, specificity
0.8716, ROC AUC 0.9316; confusion TP/FP/TN/FN 3189 / 547 / 3712 / 611. Val: accuracy 0.8630, F1 0.8547, ROC AUC
0.9379. Calibration (test): mean confidence 0.909, ECE 0.053, NLL 0.359 (over-confident like every KD student; 27:
ECE 0.019). Decision agreement with the teacher 88.0 % (12b 85.4 %).

McNemar (exact, test): against 27 (same architecture, CE) 570 / 421 (**+1.85 pp, p = 2·10⁻⁶**); against 12b (09 +
the same KD) 643 / 427 (**+2.68 pp, p = 4·10⁻¹¹**); against 09 738 / 421 (+3.93 pp, p = 1·10⁻²⁰); against the CNN
assistant trained with CE (16, 304 K parameters, ~41 M MACs) 481 / 482 (**±0.00 pp, p = 1**); against the distilled
assistant (18) 328 / 512 (−2.28 pp).

| Test accuracy by group | 09 | 12b | 27 | **28** | Assistant (16) | Teacher |
|---|---:|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.860 | 0.899 | 0.889 | 0.887 | 0.974 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.760 | 0.786 | 0.743 | 0.798 | 0.868 |
| Person < 2 % (584) | 0.536 | 0.565 | 0.524 | **0.596** | 0.610 | 0.656 |
| Person 2–10 % (1,465) | 0.782 | 0.818 | 0.790 | **0.848** | 0.837 | 0.911 |
| Person > 10 % (1,751) | 0.824 | 0.882 | 0.865 | **0.913** | 0.907 | 0.978 |

What KD changed (27 → 28): on images the teacher gets right 512 errors fixed, 357 new (net −155; 09 → 12b: −117);
on images the teacher gets wrong 58 / 64 (net +6; 09 → 12b: +16).

**Analysis.**

* **The goal of 85 % is reached: 85.63 % with 37,354 parameters.** The best EdgeDCNet so far by a wide margin
  (+2.68 pp over 12b, +3.93 pp over 09), and exactly as accurate as the CNN assistant trained with CE, which has 8×
  the parameters and ~8× the MACs (481 / 482 differing images). Above the published MobileNetV1 α 0.25 reference
  for VWW at 96×96 (~84–86 %) with ~6× fewer parameters.
* **The stronger student gains more from the same distillation, as the capacity finding predicted.** KD adds
  +1.85 pp to the 27 architecture against +1.25 pp to 09, i.e. it closes 19 % of the gap to the teacher instead of
  11 %; the net transfer on images the teacher gets right grows from −117 to −155 errors while the transfer of the
  teacher's errors shrinks (+6 instead of +16). This is the fifth observation of the capacity finding, now from the
  positive side: raise the student's capacity (here: computation at a higher internal resolution) and KD works
  better.
* **The two improvements are complementary.** The architecture (27) mainly removed false alarms on clean no-person
  images; KD on top mainly finds more persons of every size (< 2 % +7.2 pp, 2–10 % +5.7 pp, > 10 % +4.8 pp over
  27; recall 0.784 → 0.839), at a small cost on no-person images (clean −1.0 pp, with a tiny person below the label
  threshold −4.4 pp: the teacher's "person" votes for persons under 0.5 % of the image, as in 12b). Clean no-person
  images stay at 0.889, above 12b (0.860) and 09 (0.877).
* **Possibly not converged.** The LR was reduced for the first time only after epoch 106 and the run stopped while
  val accuracy was at its maximum; a longer schedule (step 3 of the earlier KD plan) could still add a little. *Checked in
  notebook 29 (patience 40, 48 more epochs): no change (test 0.8559, p = 0.89) – 28 had converged.*
* Cost on the device as 27 (5.28 M MACs, estimated ~145 KB arena, latency to be measured); one seed.

### Student: notebook 28 trained longer – early-stopping patience 40 instead of 20 (notebook 29, 2026-12-15)

The only change against 28: early-stopping patience 20 → 40. Because the patience only decides when to stop, a
deterministic run from scratch with patience 40 is identical to 28 up to epoch 148, so the notebook continued the final
checkpoint of 28 (end of epoch 148, LR 6.25e-5, early-stopping counter 20) from epoch 149, with the shuffle order of the
training images replayed (`training.run_phase(..., replay_data_order=True)`); only the dropout masks after the resume are
different draws. Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_es40_96_seed25`. git `36adec6`. Session 46 min
(48 extra epochs).

| Run | Epochs run | Best epoch | Val KD loss (best) | Val acc (best) | Val CE (best) | Train acc (best epoch) | LR at best |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28 | 148 | 128 | 0.7219 | 0.8630 | 0.3385 | 0.8722 | 2.5e-4 |
| `..._b2s1_kd_T4_a09_vkd_es40_96_seed25` (29) | 196 | 156 | 0.7190 | 0.8633 | 0.3441 | 0.8755 | 3.1e-5 |

Three more LR halvings (after epochs 152, 164, 172; floor 1e-5 reached). From epoch 149 on the curves are flat: val
accuracy 0.862–0.864, val KD loss 0.719–0.729, train accuracy 0.874–0.877.

Test (8,059 images), Keras float32: **accuracy 0.8559**, precision 0.8544, recall 0.8371, F1 0.8457, specificity
0.8727, ROC AUC 0.9321; confusion TP/FP/TN/FN 3181 / 542 / 3717 / 619. Val: accuracy 0.8633, F1 0.8550, ROC AUC 0.9376.
ECE 0.057 (28: 0.053). McNemar (exact, test): against 28 106 / 103 (−0.04 pp, p = 0.89; same decision on 97.4 % of the
images); against 27 +1.81 pp (p = 4·10⁻⁶); against 09 +3.90 pp.

| Test accuracy by group | 27 | 28 | **29** |
|---|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.889 | 0.890 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.743 | 0.741 |
| Person < 2 % (584) | 0.524 | 0.596 | 0.582 |
| Person 2–10 % (1,465) | 0.790 | 0.848 | 0.848 |
| Person > 10 % (1,751) | 0.865 | 0.913 | 0.913 |

**Analysis.**

* **Notebook 28 had already converged; the longer training adds nothing.** 48 more epochs and three more LR halvings move
  the best val KD loss by 0.003 and the val accuracy by 0.03 pp; on the test the two models differ on 209 images, almost
  exactly balanced (106 / 103, −0.04 pp, p = 0.89). No group changes by more than 1.4 pp (tiny persons, ~8 images).
* **What stopped 28 was the end of learning, not an impatient criterion.** The val accuracy of 0.8644 at epoch 147 was a
  peak of the noise around 0.863, not a rising trend; the "possibly not converged" caveat on 28 is withdrawn.
* **Consequence.** 28 stays the reference model (it is the one already quantized and measured on the ESP32-S3). Longer
  plain training at this recipe is exhausted; further gains would need more diverse soft labels (more views per image,
  Beyer et al. 2022), another seed or a different change, not more epochs.

### Student: notebook 28 with a second training seed – seed 26 instead of 25 (notebook 30, 2026-12-15)

The only change against 28: `SEED = 26` (initial weights, shuffle order, the view chosen per image and step, dropout
masks). The soft labels and the 32 views per image stay those of notebook 11 (seed 25, shared by all KD runs). Purpose:
the 28 – 30 difference is the seed-to-seed spread of one recipe, the yardstick for every single-seed comparison so far.
Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed26`. git `949ae45`. 123 epochs, 52 s/epoch, 107 min.

| Run | Epochs run | Best epoch | Val KD loss (best) | Val acc (best) | Val CE (best) | Train acc (best epoch) | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 (seed 25) | 148 | 128 | 0.7219 | 0.8630 | 0.3385 | 0.8722 | 2.5e-4 | after 106 |
| `..._b2s1_kd_T4_a09_vkd_96_seed26` (30) | 123 | 103 | 0.7864 | 0.8551 | 0.3614 | 0.8645 | 1.25e-4 | after 61 |

Test (8,059 images), Keras float32: **accuracy 0.8513**, precision 0.8449, recall 0.8387, F1 0.8418, specificity
0.8626, ROC AUC 0.9274; confusion TP/FP/TN/FN 3187 / 585 / 3674 / 613. Val: accuracy 0.8551, F1 0.8474, ROC AUC 0.9324.
ECE 0.057 (28: 0.053). McNemar (exact, test): against 28 421 / 461 (−0.50 pp, p = 0.19; same decision on only 89.1 %
of the images, 882 differ); against 27 +1.35 pp (p = 6·10⁻⁴); against 12b +2.18 pp (p = 4·10⁻⁸); against 09 +3.44 pp;
against the CNN assistant 16 −0.51 pp (p = 0.20). Agreement with the teacher 0.871.

**Two seeds of the recipe (28, 30): test 0.8538 ± 0.0035, val 0.8590 ± 0.0056** (mean ± sample standard deviation of the 2 runs, s = |a − b| / √2; with n = 2 this is only a rough guide – a 95 % t-interval for the mean would be ±3.1 pp).

| Test accuracy by group | 27 | 28 (seed 25) | **30 (seed 26)** |
|---|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.889 | 0.876 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.743 | 0.764 |
| Person < 2 % (584) | 0.524 | 0.596 | 0.575 |
| Person 2–10 % (1,465) | 0.790 | 0.848 | 0.845 |
| Person > 10 % (1,751) | 0.865 | 0.913 | 0.921 |

**Analysis.**

* **The second seed lands 0.5 pp lower, inside the noise, and still above 85 %.** 0.8513 against 0.8563 (p = 0.19); the
  val accuracy is also lower (−0.8 pp). The recipe's result is therefore **85.4 % ± 0.35 pp** on the test rather than a
  single 85.6 %; the ≥ 85 % goal holds for both seeds.
* **The yardstick: one seed moves the test accuracy by about 0.5 pp.** Differences of that size or smaller between
  single-seed runs are not evidence: the T/α group (13, 14), TAKD (20), attention transfer (22), QAT (24), the 6×6
  head (10), the 1×1 head (26) and the extra depth (25) all fall there. The main findings are well outside it: block 2 at
  stride 1 (27 vs 09, +2.08 pp), KD on top of it (28 / 30 vs 27, +1.85 / +1.35 pp) and the architecture under KD (28 / 30
  vs 12b, +2.68 / +2.18 pp). The KD gain on 09 (12b vs 09, +1.25 pp) is above it but closer. Two runs are the smallest
  possible estimate of the spread, so this is a guide, not a confidence interval.
* **Individual decisions are much less stable than the accuracy.** The two seeds disagree on 882 images (10.9 %), four
  times more than 28 vs 29 (209, same weights trained longer), and the errors are almost balanced (421 / 461). Two equally
  good models make different mistakes – a sign that averaging them (an ensemble, or a second seed as an extra teacher)
  would gain, but that doubles the cost on the device and is not pursued.
* **Part of the spread comes from the LR-plateau schedule.** Seed 26 met the first plateau after epoch 61 (28 after 106),
  spent 45 fewer epochs at LR 1e-3 and stopped at a lower val KD loss (0.786 vs 0.722); the schedule reacts to noise in the
  val loss, so the training length itself depends on the seed.
* **Groups:** the same picture as 28 (persons of all sizes well above 27), but the clean no-person images are lower
  again (0.876; 28 0.889, 27 0.899) – the tendency of KD to add false alarms, seen in 12b, shows up in both seeds.

### Student: notebook 28 with a third training seed – seed 27 instead of 25 (notebook 31, 2026-12-16)

The only change against 28: `SEED = 27`; soft labels and views as in 28 and 30 (notebook 11). Purpose: a third run of
the reference recipe, so that its mean ± spread no longer rests on two points. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed27`. git `fc00084`. 123 epochs, 52.7 s/epoch, 108 min.

| Run | Epochs run | Best epoch | Val KD loss (best) | Val acc (best) | Val CE (best) | Train acc (best epoch) | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 (seed 25) | 148 | 128 | 0.7219 | 0.8630 | 0.3385 | 0.8722 | 2.5e-4 | after 106 |
| 30 (seed 26) | 123 | 103 | 0.7864 | 0.8551 | 0.3614 | 0.8645 | 1.25e-4 | after 61 |
| `..._b2s1_kd_T4_a09_vkd_96_seed27` (31) | 123 | 103 | 0.7553 | 0.8593 | 0.3493 | 0.8637 | 1.25e-4 | after 64 |

Test (8,059 images), Keras float32: **accuracy 0.8527**, precision 0.8538, recall 0.8297, F1 0.8416, specificity
0.8732, ROC AUC 0.9282; confusion TP/FP/TN/FN 3153 / 540 / 3719 / 647. Val: accuracy 0.8593, F1 0.8512, ROC AUC 0.9358.
ECE 0.056. McNemar (exact, test): against 28 430 / 459 (−0.36 pp, p = 0.35); against 30 465 / 454 (+0.14 pp, p = 0.74);
against 27 +1.49 pp (p = 1·10⁻⁴); against 12b +2.32 pp (p = 1·10⁻⁸); against 09 +3.57 pp; against the CNN assistant 16
−0.37 pp (p = 0.36). Agreement with the teacher 0.874.

**Three seeds of the recipe (28, 30, 31): test 0.8535 ± 0.0026 (range 0.8513–0.8563), val 0.8591 ± 0.0040** (mean ±
sample standard deviation, n = 3; a 95 % t-interval for the mean is ±0.64 pp).

| Test accuracy by group | 27 | 28 (seed 25) | 30 (seed 26) | **31 (seed 27)** |
|---|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.889 | 0.876 | 0.887 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.743 | 0.764 | 0.770 |
| Person < 2 % (584) | 0.524 | 0.596 | 0.575 | 0.568 |
| Person 2–10 % (1,465) | 0.790 | 0.848 | 0.845 | 0.837 |
| Person > 10 % (1,751) | 0.865 | 0.913 | 0.921 | 0.911 |

**Analysis.**

* **The third seed lands between the first two:** 0.8527, against 0.8563 (28) and 0.8513 (30), none of the differences
  significant. All three runs are above 85 %. The recipe's result is **85.3 % ± 0.26 pp** (three seeds); 28, the run that
  was quantized and measured on the device, is the best of the three (+0.28 pp over the mean), so the mean, not 85.6 %,
  is the number to quote for the recipe.
* **The spread estimate holds.** With three runs the sample standard deviation is 0.26 pp (two runs: 0.35 pp) and the
  largest pairwise difference 0.50 pp. The main findings stay far outside it: KD on top of the stride-1 architecture is
  +1.57 pp on average (three KD seeds against the single CE run 27, each pair p ≤ 6·10⁻⁴), the architecture under KD
  +2.40 pp over 12b.
* **The individual decisions are again unstable:** each pair of seeds disagrees on 880–920 images (~11 %). A majority
  vote of the three models would reach 0.8665 (+1.3 pp over their mean) – an ensemble gain that costs 3× latency on the
  device and is noted, not pursued.
* **The schedule again sets the training length:** first LR halving after 64 (28: 106, 30: 61), best epoch at LR
  1.25e-4 as in 30; the seed with the latest first plateau (28) also has the best val KD loss and test accuracy.
* **Groups: KD's extra false alarms are now seen in all three seeds** – clean no-person images 0.887 / 0.889 / 0.876
  against 0.899 without KD (27), while persons of every size gain 4–6 pp. This is a consistent property of the recipe,
  not a seed effect.

### Student: attention transfer + Hinton KD on the stride-1 student – 28 + AT term, β = 50 (notebook 33, 2026-12-16)

Feature-KD group (notebooks 33–38): a 2×2 design per method on the student of 27/28 – with / without Hinton KD ×
with / without the feature term – all with seed 25 and the augmentations of 28 (one of the 32 stored views per image
and step). Baselines: 28 (Hinton KD) and 35 (CE on the same views). This run: **the only change against 28 is the AT
term** β/2 · Σ mean((A_s − A_t)²), β = 50 as in notebook 22, teacher maps of notebook 21 (MobileNetV2 160, the same
views) at 12×12 / 6×6 / 3×3; the student maps of `b5/b7/b9_pw_relu6` (24×24 / 12×12 / 6×6 here) are average-pooled
2× to those sizes. Val loss = KD loss + AT term on the clean val images. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_at50_vkd_96_seed25`. git `256084c`. 135 epochs, 53 s/epoch, 120 min.

| Run | Epochs run | Best epoch | Val acc (best) | Max val acc | Val CE (best) | Val KD term (best) | Train acc (best epoch) | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 | 148 | 128 | 0.8630 | 0.8644 | 0.3385 | 0.765 | 0.8722 | 2.5e-4 | after 106 |
| `..._b2s1_kd_T4_a09_at50_vkd_96_seed25` (33) | 135 | 115 | 0.8574 | 0.8605 | 0.3580 | 0.803 | 0.8656 | 3.1e-5 | after 59 |

AT term (unweighted): 0.0215 in epoch 1, 0.0143 after 5 epochs, 0.0101 at the best epoch (train = val). Cosine
similarity of the student's attention maps with the teacher's on the clean val images (12×12 / 6×6 / 3×3): **0.963 /
0.975 / 0.963**, against 0.918 / 0.945 / 0.762 for 28.

Test (8,059 images), Keras float32: **accuracy 0.8548**, precision 0.8543, recall 0.8345, F1 0.8442, specificity
0.8730, ROC AUC 0.9283; confusion TP/FP/TN/FN 3171 / 541 / 3718 / 629. Val: accuracy 0.8574, F1 0.8496, ROC AUC 0.9336.
ECE 0.053. McNemar (exact, test): against 28 432 / 444 (−0.15 pp, p = 0.71); against 30 +0.35 pp (p = 0.36); against
31 +0.21 pp (p = 0.58); **+0.14 pp over the three-seed mean of 28** (0.8535 ± 0.0026); against 27 +1.70 pp
(p = 1·10⁻⁵); against 12b +2.53 pp. Agreement with the teacher 0.875 (28: 0.871–0.874).

| Test accuracy by group | 27 | 28 | 30 | 31 | **33 (28 + AT)** |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.889 | 0.876 | 0.887 | 0.887 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.743 | 0.764 | 0.770 | 0.768 |
| Person < 2 % (584) | 0.524 | 0.596 | 0.575 | 0.568 | 0.599 |
| Person 2–10 % (1,465) | 0.790 | 0.848 | 0.845 | 0.837 | 0.838 |
| Person > 10 % (1,751) | 0.865 | 0.913 | 0.921 | 0.911 | 0.910 |

**Analysis.**

* **Attention transfer adds nothing on top of Hinton KD, also for the stronger student.** 0.8548 against 0.8563 for
  28 with the same seed (p = 0.71) and +0.14 pp over the three-seed mean of the recipe – well inside the seed spread
  (0.26 pp). Every group is within the range of the three KD seeds. The same result as notebook 22 on 09 (−0.10 pp).
* **The AT term works mechanically:** it is learned in the first epochs and then stays flat (0.010, train = val), and
  the student's maps become almost identical to the teacher's – most at the deepest layer (6×6 map, cosine 0.76 →
  0.96). The student now looks where the teacher looks, and it does not change a single group's accuracy.
* **So the explanation of notebook 22 holds independently of capacity.** On 09 we read the null result as "the
  student does not lack *where* to look but *what* to compute"; the stride-1 student has more capacity (train accuracy
  0.87 vs 0.84) and the result is the same. Hinton KD already brings the spatial focus: 28's maps were at 0.92–0.94 in
  the two shallower layers without any AT term, and the deepest-map alignment that AT adds is not what limits the
  accuracy. The remaining errors (clean no-person images, tiny persons) are about recognizing what is in the image,
  not about where to look.
* **A small cost in the KD fit:** the val KD term at the best epoch is higher (0.803 vs 0.765) and the val accuracy
  0.6 pp lower; the AT term competes a little with the logit matching, and the LR plateau came earlier (after 59 vs
  106). Not visible on the test.
* **Next in this group:** 34 (AT without KD vs 35) answers whether AT helps when there is no Hinton term to provide the
  focus.

### Student: attention transfer without Hinton KD – CE on the stored views + AT term, β = 50 (notebook 34, 2026-12-17)

Feature-KD group, AT without KD: loss = CE with the true labels + β/2 · Σ mean((A_s − A_t)²), β = 50, α = 0 (no
teacher logits in the loss). The student sees the augmentations of 28 (one of the 32 stored views per image and step),
because the teacher maps exist only for those views. **Its proper baseline is notebook 35** (the same training without
the AT term, still to run); 27 (CE with fresh random augmentations) differs in two things. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_views_at50_96_seed25`. git `256084c`. 129 epochs, 54 s/epoch, 116 min.

| Run | Epochs run | Best epoch | Val acc (best) | Max val acc | Val CE (best) | Train acc (best epoch) | Train − val | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 (CE, random augmentations) | 114 | 94 | 0.8404 | 0.8407 | 0.3511 | 0.8582 | 1.8 pp | – | – |
| `..._b2s1_views_at50_96_seed25` (34) | 129 | 109 | 0.8586 | 0.8611 | 0.3262 | 0.8746 | 1.6 pp | 6.25e-5 | after 73 |

AT term (unweighted) 0.0198 in epoch 1, 0.0094 at the best epoch; cosine with the teacher maps on clean val images
(12×12 / 6×6 / 3×3) **0.969 / 0.978 / 0.965** (33 with KD: 0.963 / 0.975 / 0.963; 28: 0.918 / 0.945 / 0.762).

Test (8,059 images), Keras float32: **accuracy 0.8517**, precision 0.8569, recall 0.8229, F1 0.8396, specificity
0.8774, ROC AUC 0.9268; confusion TP/FP/TN/FN 3127 / 522 / 3737 / 673. Val: accuracy 0.8586, F1 0.8501, ROC AUC 0.9323.
**ECE 0.024** (mean confidence 0.871; KD runs 0.053–0.057). McNemar (exact, test): against 27 535 / 423 (**+1.39 pp,
p = 3·10⁻⁴**); against 28 −0.46 pp (p = 0.24); against 30 +0.04 pp; against 31 −0.10 pp; against 33 −0.31 pp
(p = 0.41). Agreement with the teacher 0.872 (28: 0.871–0.874).

| Test accuracy by group | 27 (CE) | **34 (CE + AT)** | 28 (KD) | 33 (KD + AT) |
|---|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.887 | 0.889 | 0.887 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.802 | 0.743 | 0.768 |
| Person < 2 % (584) | 0.524 | 0.592 | 0.596 | 0.599 |
| Person 2–10 % (1,465) | 0.790 | 0.832 | 0.848 | 0.838 |
| Person > 10 % (1,751) | 0.865 | 0.892 | 0.913 | 0.910 |

**Analysis (written before notebook 35; resolved there: the fixed views do not matter (35 = 27), so explanation (a) holds, with a caveat on training length – see notebook 35).**

* **Without a Hinton term, the AT run reaches the level of the KD recipe:** 0.8517, +1.39 pp over 27 (p = 3·10⁻⁴),
  inside the three-seed range of 28 (0.8513–0.8563) and not different from 33 (p = 0.41). Train accuracy 0.875 at a
  similar train − val gap as 27 – the student fits the data better, it does not overfit more.
* **Two explanations, and notebook 35 decides between them:** (a) the attention maps carry the useful part of the
  teacher's knowledge – where the person is – which on top of Hinton KD (33) was redundant because the soft labels
  already carry it; (b) the gain comes from training on the 32 fixed views instead of fresh random augmentations (the
  change 34 shares with every KD run), and AT itself adds nothing. If 35 lands near 27, (a) holds and AT alone is as
  good as Hinton KD; if 35 lands near 34, the "KD gain" of 28 over 27 has to be re-read as well.
* **Different profile from KD:** the gain is in persons (< 2 %: +6.8 pp, 2–10 %: +4.2, > 10 %: +2.7) and in no-person
  images with a tiny person (0.802, the best of all students), while clean no-person images drop a little (0.887 vs
  0.899) – the same false-alarm cost as with KD. Unlike KD, the student is **well calibrated** (ECE 0.024): AT
  transfers the teacher's focus without its over-confident logit scale.

### Student: control – CE on the stored views, no feature term (recipe 28 with α = 0, notebook 35, 2026-12-17)

Feature-KD group, the baseline of the runs without Hinton KD (34, 38): plain CE with the true labels, but on the
augmentations of 28 (one of the 32 stored views per image and step) instead of fresh random augmentations (27).
Everything else as 27/28. It is also the "α = 0 with the same views" control postponed in notebook 11 (Beyer et al.
2022): 28 − 35 is the KD gain from the soft labels alone, 35 − 27 the effect of the fixed views. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_views_96_seed25`. git `256084c`. 82 epochs, 51 s/epoch, 69 min.

| Run | Epochs run | Best epoch | Val acc (best) | Max val acc | Val CE (best) | Train acc (best epoch) | Train − val | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 (CE, random augmentations) | 114 | 94 | 0.8404 | 0.8407 | 0.3511 | 0.8582 | 1.8 pp | – | – |
| `..._b2s1_views_96_seed25` (35) | 82 | 62 | 0.8486 | 0.8505 (epoch 74) | 0.3402 | 0.8552 | 0.7 pp | 5e-4 | after 56 |
| 34 (CE + AT) | 129 | 109 | 0.8586 | 0.8611 | 0.3262 | 0.8746 | 1.6 pp | 6.25e-5 | after 73 |

Test (8,059 images), Keras float32: **accuracy 0.8399**, precision 0.8511, recall 0.8005, F1 0.8251, specificity
0.8751, ROC AUC 0.9184; confusion TP/FP/TN/FN 3042 / 532 / 3727 / 758. Val: accuracy 0.8486, F1 0.8368, ROC AUC 0.9260.
ECE 0.016. McNemar (exact, test): **35 vs 27 510 / 493 (+0.21 pp, p = 0.61)**; **34 vs 35 +1.18 pp (p = 0.0025)**;
**28 / 30 / 31 vs 35 +1.64 / +1.14 / +1.28 pp (p = 3·10⁻⁵ / 0.004 / 0.0015)**, three-seed mean +1.35 pp; 33 vs 35
+1.49 pp (p = 1·10⁻⁴). Agreement with the teacher 0.856 (KD runs 0.871–0.875).

| Test accuracy by group | 27 (CE, random aug.) | **35 (CE, stored views)** | 34 (CE + AT) | 28 (KD) | 33 (KD + AT) |
|---|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.888 | 0.887 | 0.889 | 0.887 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.776 | 0.802 | 0.743 | 0.768 |
| Person < 2 % (584) | 0.524 | 0.553 | 0.592 | 0.596 | 0.599 |
| Person 2–10 % (1,465) | 0.790 | 0.810 | 0.832 | 0.848 | 0.838 |
| Person > 10 % (1,751) | 0.865 | 0.875 | 0.892 | 0.913 | 0.910 |

**Analysis.**

* **The fixed views do not matter:** 35 = 27 (+0.21 pp, p = 0.61). Training on 32 stored views per image instead of
  fresh random augmentations neither helps nor hurts this student – the concern of Beyer et al. (fixed views = less
  diversity) does not show at K = 32.
* **So the KD gain of the stride-1 student is real and comes from the soft labels:** every KD seed is above 35
  (p ≤ 0.004), +1.35 pp on average – the same size as measured against 27 (+1.57). The comparison 28 vs 27 used in
  the ★ highlights stands.
* **Attention transfer alone does help (34 vs 35: +1.18 pp, p = 0.0025)**, almost as much as Hinton KD (+1.35 pp on
  average), and with a calibrated student (ECE 0.024 vs 0.053). Together they do not add up: 33 (KD + AT) vs 28 is
  −0.15 pp. Both carry the same useful information – where the person is – and either one alone delivers it. That
  matches the group profile: AT and KD raise the same groups (persons of every size, + tiny persons in "no person"
  images for AT), and neither fixes clean no-person images (0.887–0.889 for all four views-trained runs, 27 0.899).
* **One caveat on the size of the AT effect: training length.** 35 stopped early – its best val CE (0.3402) was a
  single low point at epoch 62 that the next 20 epochs did not beat by min_delta, while val accuracy kept rising (0.8505
  at epoch 74, 0.8500 at epoch 82, still at LR 1.25e-4). 34 ran 47 epochs longer down to LR 6e-5, partly because its
  val loss includes the slowly falling AT term. At equal epochs the two curves are level (val acc at epoch 50:
  0.8386 / 0.8386; epoch 80: 35 0.8486, 34 0.8426). The gap at the end (val 0.8586 vs 0.8505 even at 35's best epoch)
  and on the test (+1.18 pp) may therefore be partly a longer schedule rather than AT. A check: continue 35 from its
  final checkpoint with patience 40 (as notebook 29 did for 28) – if it rises to ~0.85 on the test, AT's own share is
  smaller. **Checked 2026-12-31 (notebook 87, next section): it does not rise; the caveat is withdrawn.**

### Student: notebook 35 trained longer – early-stopping patience 40 instead of 20 (notebook 87, 2026-12-31)

The check announced in the caveat above, done as notebook 29 did for 28: the final checkpoint of 35 (end of epoch 82, LR 1.25e-4)
continued with patience 40, nothing else changed. Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_views_es40_96_seed25`. git `2722cb3`.
20 extra epochs (83–102, 17 min), LR down to 3.1e-5 in the last eight. TF 2.22 (35: 2.21).

**No later epoch beat epoch 62, so the saved model is the model of 35** (test outputs identical on all 8,059 images: 0.8399, val
0.8486). The equal test accuracy is therefore not a separate measurement. The evidence is in the val curve:

| Mean val accuracy (train accuracy) at each LR | 1e-3 | 5e-4 | 2.5e-4 | 1.25e-4 | 6.25e-5 | 3.1e-5 | 1.6e-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **87 = 35 continued (CE)** | 0.788 (0.795) | 0.8435 (0.856) | 0.8476 (0.863) | 0.8479 (0.866) | 0.8482 (0.867) | 0.8480 (0.868) | – |
| 34 (CE + AT) | 0.801 (0.813) | 0.8456 (0.865) | 0.8552 (0.870) | 0.8557 (0.874) | 0.8584 (0.875) | 0.8584 (0.876) | 0.8584 (0.877) |
| 38 (FitNets start, CE) | 0.687 (0.826) | 0.8270 (0.867) | 0.8535 (0.877) | 0.8556 (0.882) | 0.8601 (0.885) | 0.8622 (0.886) | 0.8610 (0.887) |

**Analysis.**

* **35 had converged.** Three further LR halvings change nothing: val accuracy stays at 0.848, val CE at 0.342–0.348, and no epoch
  after 82 exceeds the earlier maximum (0.8505). A longer training by this recipe does not lift the control, as for 28 (notebook 29).
* **The length of the training does not explain the gain of AT.** At equal LR, from 2.5e-4 down, 34 is 0.8–1.0 pp above the
  continued control on val, in line with the +1.18 pp on test (p = 0.0025). The caveat on 34 vs 35 is withdrawn.
* **The same holds for the other findings that use 35 as the control:** Hinton KD (+1.35 pp, three seeds) and the FitNets start
  (38, 40, 46, 68, 72: +1.8 to +2.6 pp).
* **What remains open for AT: one seed.** 34 and 35 exist with seed 25 only, and a seed moves the test accuracy by ~0.3–0.5 pp.
* **Correction to the trainability finding:** the train accuracy of 35 at its best epoch (0.855) was measured early, at LR
  5e-4. At convergence the random start reaches 0.868 (mean of the last eight epochs; 27: 0.858), the FitNets starts
  0.878–0.894 (mean of five 0.885). The gap in fit is about 2 pp, not 3; the val and test gaps do not change.

### FitNets stage 1: hint training of the stride-1 student against MobileNetV2 96 (notebook 36, 2026-12-18)

Original FitNets (Romero et al. 2015), stage 1: the student of 27/28 (seed-25 initialization, as 28) is trained only up
to its guided layer `b7_pw_relu6` (12×12×64, block 7 of 9), followed by a regressor (3×3 conv, linear, 64 → 32
channels), to reproduce the hint layer `block_5_add` (12×12×32, end of the 12×12 stage) of MobileNetV2 1.0 at 96×96
(notebook 23), which runs in flight on the same view (one of the 32 stored views of notebook 11 per image and step).
Loss = mean((regressor(student) − teacher)²) / s, s = 41.35 (mean square of the teacher features on 4,096 clean val
images), i.e. a relative squared error. The hint teacher reproduces its val accuracy (0.90879). Trained: 10,760
student parameters (stem + blocks 1–7) + 18,464 regressor parameters; layers after `b7` untouched. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets_hint_96_seed25`. git `26cfa19`. 93 epochs, 65 s/epoch, 101 min.

| Epoch | 1 | 11 | 31 | 51 | 73 (best) | 93 |
|---|---:|---:|---:|---:|---:|---:|
| train hint loss (stored views) | 0.576 | 0.263 | 0.232 | 0.225 | 0.222 | 0.222 |
| val hint loss (clean images) | 0.579 | 0.355 | 0.313 | 0.271 | **0.264** | 0.263 |
| LR | 1e-3 | 1e-3 | 1e-3 | 5e-4 | 6.25e-5 | 1.6e-5 |

LR halvings after epochs 36, 53, 63, 72, 81, 89. Saved: `models/student/..._fitnets_hint_96_seed25.weights.h5` (the
whole student; stage 2 = notebooks 37 / 38).

**Analysis.**

* **The guided part learns the hint well, but not completely:** the relative error falls from 0.58 to **0.264** on
  the clean val images, i.e. the 12×12 features of the student's first 7 blocks, mapped by the regressor, reproduce
  about three quarters of the teacher's feature energy at that stage. The rest is what 10.8k parameters cannot copy
  from a 2.2M-parameter ImageNet network at the same depth.
* **Converged and stable:** the curve is flat after epoch ~60 at every LR, early stopping ended it after 6 halvings.
  Train (views) is ~0.04 below val (clean images) throughout – the regressor + student fit the training images a
  little better, no sign of divergence.
* **Caveat for reading 37/38:** the regressor (18.5k parameters) is larger than the guided part of the student
  (10.8k), so part of the mapping is done by a layer that is thrown away in stage 2. This is the original FitNets
  design (a convolutional regressor), noted here because it limits how much of the teacher's representation ends up
  in the student's own weights.

### Student: FitNets stage 2 with Hinton KD – the recipe of 28 from the hint-trained weights (notebook 37, 2026-12-19)

FitNets stage 2: the student starts from the weights of notebook 36 (stem and blocks 1–7 hint-trained against
MobileNetV2 96 `block_5_add`; blocks 8–9 and the head at the same seed-25 initialization as 28 – checked in the
notebook, 30 layers from stage 1), then the whole network is trained with exactly the loss and schedule of 28
(Hinton KD from MobileNetV2 160, T = 4, α = 0.9, the same 32 views, val KD loss, Adam 1e-3, LR plateau 8, patience 20).
**The only difference against 28 is the hint-trained initialization.** Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets_kd_T4_a09_vkd_96_seed25`. git `26cfa19`. 149 epochs, 51 s/epoch,
127 min (+ 101 min for stage 1).

| Run | Epochs run | Best epoch | Val KD loss (best) | Val acc (best) | Max val acc | Val CE (best) | Val KD term (best) | Train acc (best) | LR at best | First LR halving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 | 148 | 128 | 0.7219 | 0.8630 | 0.8644 | 0.3385 | 0.765 | 0.8722 | 2.5e-4 | after 106 |
| `..._b2s1_fitnets_kd_T4_a09_vkd_96_seed25` (37) | 149 | 129 | **0.6692** | **0.8698** | 0.8713 | 0.3284 | **0.707** | 0.8780 | 1e-5 | after 12 |

Val accuracy at equal epochs (37 / 28): epoch 10 0.785 / 0.772, epoch 20 0.826 / 0.819, epoch 40 0.851 / 0.809,
epoch 60 0.864 / 0.828, epoch 100 0.869 / 0.846.

Test (8,059 images), Keras float32: **accuracy 0.8620**, precision 0.8630, recall 0.8408, F1 0.8518, specificity
0.8810, ROC AUC 0.9372; confusion TP/FP/TN/FN 3195 / 507 / 3752 / 605. Val: accuracy 0.8698, F1 0.8627, ROC AUC 0.9416.
ECE 0.050. McNemar (exact, test): **against 28 (same seed) 457 / 411, +0.57 pp, p = 0.13**; against 30 +1.07 pp
(p = 0.005); against 31 +0.93 pp (p = 0.016); **+0.86 pp over the three-seed mean of 28 (0.8535 ± 0.0026, 3.3 standard
deviations)**; against 33 (KD + AT) +0.72 pp (p = 0.054); against 35 (CE) +2.21 pp; against 27 +2.42 pp; against the
CNN assistant 16 (304k parameters) +0.56 pp (p = 0.17); against the distilled assistant 18 −1.71 pp. Agreement with
the teacher 0.888 (28: 0.871). Errors: 1,112 (28: 1,158), of which the teacher gets right 741 (28: 797).

| Test accuracy by group | 27 (CE) | 28 | 30 | 31 | **37 (FitNets + KD)** | MobileNetV2 96 |
|---|---:|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.889 | 0.876 | 0.887 | **0.895** | 0.953 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.743 | 0.764 | 0.770 | 0.772 | 0.836 |
| Person < 2 % (584) | 0.524 | 0.596 | 0.575 | 0.568 | 0.591 | 0.584 |
| Person 2–10 % (1,465) | 0.790 | 0.848 | 0.845 | 0.837 | 0.841 | 0.866 |
| Person > 10 % (1,751) | 0.865 | 0.913 | 0.921 | 0.911 | **0.924** | 0.959 |

**Analysis.**

* **The best EdgeDCNet so far: 86.20 % on the test, 86.98 % on val** (all three KD seeds of 28: val 0.855–0.863), with
  the same 37,354 deployed parameters and MACs as 28 – the hint training only changes the starting point.
* **How sure is the gain?** Against 28 with the same seed it is +0.57 pp (p = 0.13, not significant on its own);
  against the seed spread of the recipe it is +0.86 pp over the mean, 3.3 standard deviations, and significant against
  the two other seeds. The val accuracy is higher too (+0.7 pp over 28, above all three seeds), and the val KD term is
  clearly lower (0.707 vs 0.765): the student matches the teacher's soft labels better. A real but modest effect, best
  read as **+0.5 to +0.9 pp** until it is repeated with another seed.
* **The hint-trained start makes the KD training converge much faster:** 0.851 val accuracy at epoch 40 (28: 0.809),
  and the first LR halving already after epoch 12; the run then keeps improving down to the minimum LR (best epoch
  at LR 1e-5). The first 7 blocks arrive with useful MobileNetV2-like features, so the KD phase spends its epochs on
  the deeper blocks and the head.
* **It recovers part of KD's false-alarm cost:** clean no-person images 0.895 (28/30/31: 0.876–0.889; 27 without KD
  0.899) and large persons 0.924 (best of all students), while small persons stay at the level of 28. Unlike AT,
  which matched the teacher's *focus* without effect on top of KD (33), FitNets transfers the teacher's *features* at
  the 12×12 stage – "what to compute", the part the earlier findings pointed to as missing.
* **Caveats:** one seed; the student gets information from two teachers (MobileNetV2 96 in stage 1, MobileNetV2 160 in
  stage 2) and ~100 min of extra training, so the comparison with 28 is "FitNets as a whole" vs "Hinton KD alone".
  Notebook 38 (stage 2 without KD, vs 35) separates the hint initialization from the soft labels.

### Student: FitNets stage 2 without Hinton KD – CE on the stored views from the hint-trained weights (notebook 38, 2026-12-19)

FitNets stage 2 with α = 0: the same start as 37 (stem and blocks 1–7 from notebook 36, hint-trained against
MobileNetV2 96 `block_5_add`; blocks 8–9 and the head at the seed-25 initialization, checked in the notebook), then the
whole network is trained with plain softmax CE with the true labels on the same 32 stored views – exactly the recipe of
the control 35. **The only difference against 35 is the hint-trained initialization; the only difference against 37 is
the absence of the soft labels.** Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets_views_96_seed25`. git `a25f670`.
84 epochs (best 64, LR 6.25e-5), 51 s/epoch, 71 min (+ 101 min for stage 1).

| Run | Init | Loss | Epochs run | Best epoch | Val CE (best) | Val acc (best) | Train acc (best) | Test acc | ECE (test) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 35 | seed 25 | CE on the views | 82 | 62 | 0.3402 | 0.8486 | 0.8552 | 0.8399 | 0.016 |
| 28 | seed 25 | Hinton KD | 148 | 128 | 0.3385 | 0.8630 | 0.8722 | 0.8563 | 0.053 |
| 37 | FitNets stage 1 | Hinton KD | 149 | 129 | 0.3284 | **0.8698** | 0.8780 | **0.8620** | 0.050 |
| `..._b2s1_fitnets_views_96_seed25` (38) | FitNets stage 1 | CE on the views | 84 | 64 | **0.3105** | 0.8665 | **0.8852** | **0.8615** | **0.020** |

Val accuracy at equal epochs (38 / 35 / 37): epoch 10 0.782 / 0.752 / 0.785, epoch 30 0.832 / 0.796 / 0.786,
epoch 50 0.857 / 0.839 / 0.868, epoch 64 0.867 / 0.844 / 0.866, epoch 80 0.863 / 0.849 / 0.868.

Test (8,059 images), Keras float32: **accuracy 0.8615**, precision 0.8643, recall 0.8379, F1 0.8509, specificity
0.8826, ROC AUC 0.9359; confusion TP/FP/TN/FN 3184 / 500 / 3759 / 616. Val: accuracy 0.8665, F1 0.8585, ROC AUC 0.9400.
ECE 0.020, NLL 0.318 (lowest of all EdgeDCNets). McNemar (exact, test): **against 35 (same recipe, random init)
633 / 459, +2.16 pp, p = 2·10⁻⁷**; **against 37 (+ KD) 366 / 370, −0.05 pp, p = 0.91 (90.9 % identical decisions)**;
against 28 +0.52 pp (p = 0.17); against 30 +1.02 pp (p = 0.008); against 31 +0.88 pp (p = 0.023); +0.81 pp over the
three-seed mean of 28 (3.1 standard deviations); against 34 (AT, no KD) +0.98 pp (p = 0.012); against 33 +0.67 pp
(p = 0.081); against 27 +2.37 pp; against 09 +4.45 pp; against the CNN assistant 16 (304k parameters) +0.51 pp
(p = 0.21); against the distilled assistant 18 −1.76 pp; against MobileNetV2 96 −4.29 pp. Agreement with the teacher
0.884.

| Test accuracy by group | 27 (CE) | 35 (CE, views) | 28 (KD) | 34 (AT) | 37 (FitNets + KD) | **38 (FitNets)** | asistent 16 | MobileNetV2 96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No person, clean (3,758) | 0.899 | 0.888 | 0.889 | 0.887 | 0.895 | 0.894 | 0.887 | 0.953 |
| No person, tiny person < 0.5 % (501) | 0.786 | 0.776 | 0.743 | 0.802 | 0.772 | 0.794 | 0.798 | 0.836 |
| Person < 2 % (584) | 0.524 | 0.553 | 0.596 | 0.592 | 0.591 | **0.606** | 0.610 | 0.584 |
| Person 2–10 % (1,465) | 0.790 | 0.810 | 0.848 | 0.832 | 0.841 | 0.831 | 0.837 | 0.866 |
| Person > 10 % (1,751) | 0.865 | 0.875 | 0.913 | 0.892 | 0.924 | 0.921 | 0.907 | 0.959 |

The 2×2 designs (test accuracy, seed 25; 28 also as the three-seed mean):

| | Without Hinton KD | With Hinton KD |
|---|---:|---:|
| No feature term (random init) | 0.8399 (35) | 0.8563 (28); 0.8535 ± 0.0026 (3 seeds) |
| Attention transfer β 50 | 0.8517 (34) | 0.8548 (33) |
| FitNets (hint-trained init) | **0.8615 (38)** | **0.8620 (37)** |

**Analysis.**

* **The hint-trained start alone gives everything that FitNets + KD gives:** 86.15 % on the test without any soft
  labels, +2.16 pp over the same recipe from a random start (35, p = 2·10⁻⁷), and the same as 37 (−0.05 pp, p = 0.91,
  91 % identical decisions). Adding Hinton KD on top of the hint-trained start adds nothing (+0.05 pp), while on a
  random start it adds +1.64 pp (28 vs 35). The three ways of transferring the teacher's knowledge overlap instead of
  adding up: each brings the student to about 85–86 %, and combinations do not go further.
* **It is the best-calibrated strong student:** ECE 0.020 and NLL 0.318 (37: 0.050 / 0.340, 28: 0.053 / 0.359). The
  KD models copy the teacher's confidence; 38 is trained on the true labels only, so its confidence follows its
  accuracy. With the same accuracy, 38 is the cleaner model: one teacher (MobileNetV2 96, only in stage 1), no stored
  soft labels in stage 2, shorter stage 2 (84 epochs vs 149).
* **The hint-trained student fits the training data better than any other EdgeDCNet:** train accuracy 0.885 at the
  best epoch (35: 0.855, 27: 0.858, 28: 0.872, 37: 0.878), with the same gap to val (~1.9 pp) as the CE runs. The
  architecture and the 37,354 parameters are the same as in 27/35 – so a part of the "capacity ceiling" of the
  stride-1 student was an optimization ceiling: from a random start, SGD does not find the solution that the network
  can represent; started from features that imitate MobileNetV2, it does. Added as (f) to the capacity highlight.
* **Training length is not the explanation of the gain in stage 2:** 38 and 35 ran about as long (84 vs 82 epochs,
  best 64 vs 62) and 38 is ahead at every epoch (epoch 30: 0.832 vs 0.796, epoch 64: 0.867 vs 0.844). The extra cost
  is stage 1 (93 epochs of the first 7 blocks + regressor against the teacher's features, 101 min).
* **Groups:** the best EdgeDCNet on small persons < 2 % (0.606, at the level of the 8× larger assistant 16 and above
  MobileNetV2 96) and on "no person" images with a tiny person (0.794); clean no-person images 0.894 (27: 0.899) –
  unlike Hinton KD, it does not add false alarms. Compared with 37, the two make different errors on only 9 % of the
  images, spread evenly over the groups.
* **Caveats:** one seed for stages 1 and 2. The student still learns from a teacher (MobileNetV2 96 features in stage 1),
  so 38 is "knowledge transfer through features only", not "no teacher". Whether the hint start depends on the
  particular stage-1 run is not measured; a second seed of stage 2 (same stage-1 weights) would measure only the
  stage-2 noise, a second seed of both stages the full spread.

### FitNets stage 1 with a 1×1 regressor (notebook 39, 2026-12-19)

The user's variant of notebook 36: everything identical (student of 27/28 with the seed-25 initialization, guided
layer `b7_pw_relu6` 12×12×64, hint layer `block_5_add` 12×12×32 of MobileNetV2 96 in flight on the same stored view,
loss = MSE / s with the same s = 41.35, ES on the val hint loss), except the regressor: **1×1 conv (linear, 64 → 32,
2,080 parameters) instead of 3×3 (18,464)**. Idea: a 3×3 regressor is larger than the guided part of the student
(10,760 parameters) and can absorb part of the mapping itself; a 1×1 regressor is only a per-position linear
projection (the usual connector in later feature-KD work, e.g. Heo et al. 2019), so the student's own features have
to be closer to the teacher's. Stage 2 = notebook 40 (CE on the stored views, compared with 38 and 35). Run
`edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_hint_96_seed25`. git `c135e57`. 101 epochs, 65 s/epoch, 109 min.

| Epoch | 1 | 11 | 31 | 51 | 81 (best) | 101 |
|---|---:|---:|---:|---:|---:|---:|
| train hint loss (stored views) | 0.601 | 0.300 | 0.277 | 0.272 | 0.270 | 0.270 |
| val hint loss (clean images) | 0.598 | 0.381 | 0.330 | 0.324 | **0.314** | 0.314 |
| val hint loss, 36 (3×3 regressor) | 0.579 | 0.355 | 0.313 | 0.271 | 0.264 (best, ep. 73) | – |
| LR | 1e-3 | 1e-3 | 5e-4 | 5e-4 | 1.25e-4 | 1.6e-5 |

LR halvings after epochs 24, 51, 63, 79, 89, 97. Saved: `models/student/..._fitnets1x1_hint_96_seed25.weights.h5`.

**Analysis.**

* **Higher hint error, as expected:** 0.314 instead of 0.264 on the clean val images (train 0.270 instead of 0.222).
  With a 1×1 regressor the student itself must produce features that are a linear projection of the teacher's, and
  it reaches ~69 % of the teacher's feature energy instead of ~74 %. The difference is the part the 3×3 regressor did
  on its own (spatial mixing over 3×3 neighbourhoods).
* **The two numbers are not a quality ranking of the student:** a lower hint loss with a bigger regressor does not mean
  better student features – it may mean the opposite (more of the work in the discarded layer). Only the test accuracy
  after stage 2 (notebook 40 vs 38) answers whether the 1×1 regressor transfers more into the student's weights.
* **Converged and stable** as 36: flat from epoch ~80, train ~0.044 below val throughout (36: ~0.042), six LR halvings.

### Student: FitNets stage 2 from the 1×1-regressor hint training, without Hinton KD – CE on the stored views (notebook 40, 2026-12-19)

Notebook 38 with one difference: the start is the stage-1 student of notebook 39 (1×1 regressor) instead of 36
(3×3 regressor). Stem and blocks 1–7 come from notebook 39 (30 layers, checked in the notebook), the layers after
`b7` are at the seed-25 initialization; plain softmax CE with the true labels on the 32 stored views, α = 0, ES and LR
plateau on the val CE, dropout 0.1. Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_96_seed25`. git
`191a040`. 91 epochs (best 71, LR 6.25e-5), 53 s/epoch, 81 min (+109 min stage 1).

Test (8,059 images), Keras float32: **accuracy 0.8657**, precision 0.8830, recall 0.8245, F1 0.8527, specificity
0.9026, ROC AUC 0.9328; confusion TP 3133 / FP 415 / TN 3844 / FN 667. Val: accuracy 0.8703, F1 0.8601, ROC AUC
0.9407. Calibration (test): mean confidence 0.884, **ECE 0.019**, NLL 0.322 (38: 0.020, 0.318).

| | 35 (random start) | 38 (3×3 regressor) | **40 (1×1 regressor)** |
|---|---:|---:|---:|
| Stage-1 val hint loss (relative) | – | 0.264 | 0.314 |
| Regressor parameters (discarded after stage 1) | – | 18,464 | 2,080 |
| Train acc (best epoch) | 0.855 | 0.885 | 0.884 |
| Val acc | 0.8486 | 0.8665 | **0.8703** |
| Val ROC AUC | 0.9260 | 0.9400 | 0.9407 |
| Test acc | 0.8399 | 0.8615 | **0.8657** |
| Test ROC AUC | 0.9184 | 0.9359 | 0.9328 |
| Recall / specificity (test) | 0.801 / 0.875 | 0.838 / 0.883 | 0.825 / **0.903** |
| First epoch with val acc ≥ 0.85 | 74 | 32 | 31 |

McNemar (test, exact): vs 38 +0.42 pp, 424 / 390, **p = 0.25**; vs 37 +0.37 pp (p = 0.32); vs 35 +2.58 pp
(p = 1·10⁻¹⁰); vs 28 +0.94 pp (p = 0.013); vs 30 +1.44 pp (p = 2·10⁻⁴); vs 31 +1.30 pp (p = 6·10⁻⁴); 4.8 standard
deviations above the three-seed mean of 28 (0.8535 ± 0.0026); vs 27 +2.79 pp; vs 09 +4.88 pp; **vs asistent cnn 16
(304 K parameters) +0.93 pp (p = 0.016)**; vs the distilled assistant 18 −1.34 pp; vs MobileNetV2 96 −3.87 pp.

By person size (test accuracy per group):

| Model | person < 2 % | 2–10 % | > 10 % | no person, clean | no person, tiny person |
|---|---:|---:|---:|---:|---:|
| 27 (CE) | 0.524 | 0.790 | 0.865 | 0.899 | 0.786 |
| 35 (CE, views) | 0.553 | 0.810 | 0.875 | 0.888 | 0.776 |
| 28 (KD) | 0.596 | 0.848 | 0.913 | 0.889 | 0.743 |
| 38 (FitNets 3×3) | 0.606 | 0.831 | 0.921 | 0.894 | 0.794 |
| **40 (FitNets 1×1)** | 0.579 | 0.818 | 0.911 | **0.911** | **0.842** |
| asistent cnn 16 | 0.610 | 0.837 | 0.907 | 0.887 | 0.798 |
| MobileNetV2 96 | 0.584 | 0.866 | 0.959 | 0.953 | 0.836 |

**Analysis.**

* **The most accurate EdgeDCNet so far: 0.8657 test, 0.8703 val**, with the same 37,354 parameters and the same cost
  on the device as 27/28/38. It is the first EdgeDCNet that is significantly better than the 8× larger CE-trained
  assistant (16, +0.93 pp, p = 0.016).
* **The 1×1 regressor is at least as good as 3×3, but the difference from 38 is in the noise of one run** (+0.42 pp,
  p = 0.25; val +0.38 pp). The direction agrees on val and test and with the idea (with only a linear projection the
  student's own features must be closer to the teacher's), but it is not proven by one seed. The two FitNets runs
  together (0.8615, 0.8657) are both above all three KD seeds (0.8513–0.8563), so "FitNets stage 1 as pre-training
  gives ~86 %" is now supported by two independent stage-1 trainings.
* **The stage-1 hint loss does not predict stage 2:** 39 had the higher hint error (0.314 vs 0.264) and gives the same
  or better student – the 3×3 regressor lowered the hint loss partly by doing the mapping itself, in a layer that is
  thrown away.
* **Where the difference comes from:** the same fit (train 0.884 vs 0.885) with a smaller train–val gap (1.4 vs
  1.9 pp). The ranking quality is the same (test AUC 0.933 vs 0.936, val AUC 0.941 vs 0.940), the operating point is
  more specific: specificity +2.0 pp (0.903; best of all EdgeDCNets), recall −1.3 pp. The gain is on images without a
  person – clean ones 0.911 (best EdgeDCNet; 27 0.899) and those with a tiny person below the label threshold 0.842
  (best of all students, above MobileNetV2 96) – while tiny persons < 2 % drop (0.579 vs 0.606). This is exactly the
  group the student was worst at (false alarms), now at the level of the 96 teacher except on clean images (0.953).
* **Well calibrated without KD** (ECE 0.019, as 38; KD students 0.050–0.057). Training time: 81 min stage 2 + 109 min
  stage 1 (38: 71 + 101).
* **Caveats:** one seed for both stages; single-seed differences below ~0.7 pp are not reliable; the INT8 shift towards
  "no person" seen for 27/28/38 would push 40, already the most specific, further in that direction – to be measured.

### FitNets stage 1 with a 1×1 regressor on the 09 student (block 2 at stride 2) (notebook 41, 2026-12-20)

The recipe of notebook 39 on the 09 architecture (strides 1,2,1,2,1,2,1,2,1, MaxPool2D(3×3) head, 37,354 deployed
parameters, 23.4 ms on the ESP32-S3): guided layer **`b5_pw_relu6`** (12×12×32, the last 12×12 layer of 09 – the role
`b7` has in the stride-1 student), the same hint layer `block_5_add` of MobileNetV2 96 and the same s = 41.35, 1×1
regressor 32 → 32 (1,056 parameters). Trained: **3,304 student parameters** (stem + blocks 1–5; 39: 10,760). Run
`edgedcnet9_bn_rlr_stem8pad_ch128_fitnets1x1_hint_96_seed25`. git `4e868ba`. 85 epochs (best 65), 42 s/epoch, 59 min
(two sessions; the second only found the finished training and saved the weights).

| Epoch | 1 | 11 | 31 | 51 | 65 (best) | 85 |
|---|---:|---:|---:|---:|---:|---:|
| train hint loss (stored views) | 0.688 | 0.439 | 0.428 | 0.425 | 0.425 | 0.424 |
| val hint loss (clean images) | 0.727 | 0.508 | 0.494 | 0.490 | **0.486** | 0.486 |
| 39 (stride-1 student, `b7`), val | 0.598 | 0.381 | 0.330 | 0.324 | 0.314 (best, ep. 81) | – |

* The target and the scale are the same as in 39, so the numbers are comparable as "how much of the teacher's 12×12
  features the first part of the student can reproduce": **0.486 vs 0.314** – the first 5 blocks of 09 (3.3 K
  parameters, mostly at 24×24) copy much less than the first 7 blocks of the stride-1 student (10.8 K, three of them
  at 48×48). The curve is flat from epoch ~11; the guided part is saturated early.
* `val_hint_loss_saved_weights_last_regressor` = 0.982 in `training.json` is not meaningful for this run: the second
  session restored only the student's best weights, not the regressor (a fresh regressor gives ≈ 1). The student
  weights are correct (22 layers up to `b5` changed, later layers at the seed initialization, checked again in 42).

### Student: FitNets stage 2 without Hinton KD on the 09 student, from notebook 41 – CE on the stored views (notebook 42, 2026-12-20)

Notebook 40 on the 09 architecture: stem and blocks 1–5 from notebook 41, the layers after `b5` and the head at the
seed-25 initialization (checked), plain softmax CE with the true labels on the 32 stored views (α = 0), ES and LR
plateau on the val CE. Run `edgedcnet9_bn_rlr_stem8pad_ch128_fitnets1x1_views_96_seed25`. git `4e868ba`. 67 epochs
(best 47, LR 5e-4), 28 s/epoch, 32 min (+59 min stage 1).

Test (8,059 images), Keras float32: **accuracy 0.8239**, precision 0.8321, recall 0.7850, F1 0.8079, specificity
0.8587, ROC AUC 0.9027; confusion TP 2983 / FP 602 / TN 3657 / FN 817. Val: accuracy 0.8300, F1 0.8175, ROC AUC
0.909. Calibration (test): ECE 0.015, NLL 0.390.

| | 09 (CE, random start) | 12b (09 + Hinton KD) | **42 (09 + FitNets 1×1 start)** | 35 → 40 (same on the stride-1 student) |
|---|---:|---:|---:|---:|
| Train acc (best epoch) / max over the run | 0.832 / 0.836 | 0.844 / 0.846 | 0.839 / **0.852** | 0.855 → 0.884 |
| Val acc | 0.8206 | 0.8311 | 0.8300 | 0.8486 → 0.8703 |
| Test acc | 0.8170 | 0.8295 | **0.8239** | 0.8399 → 0.8657 |
| Gain of the hint start (test) | – | – | **+0.69 pp (p = 0.12)** | +2.58 pp (p = 1·10⁻¹⁰) |
| Epochs (best), LR at best | 101 (81), 1.25e-4 | 148 (128), 3.1e-5 | 67 (47), 5e-4 | 91 (71), 6.25e-5 |

McNemar (test, exact): vs 09 +0.69 pp, 650 / 594, p = 0.12; vs 12b −0.56 pp (p = 0.20); vs 10 +0.55 pp (p = 0.23);
vs 09 + He (15) +1.41 pp (p = 0.002); vs 27 −1.39 pp (p = 0.001).

By person size (test accuracy): < 2 % 0.555 (09 0.536, 12b 0.565), 2–10 % 0.784 (0.782, 0.818), > 10 % 0.862 (0.824,
0.882), no person – clean 0.870 (0.877, 0.860), no person with a tiny person 0.774 (0.776, 0.760).

**Analysis.**

* **On the 09 architecture the hint start helps much less: +0.69 pp test, +0.94 pp val, not significant (p = 0.12)**,
  below 12b (Hinton KD on 09, 0.8295, p = 0.20). On the stride-1 student the same recipe gave +2.58 pp.
* **It still raises the fit:** the highest train accuracy any 09-architecture model reached (0.852 at the end of the run;
  09 0.836, 12b 0.846), so the trainability effect exists for 09 too, but most of it does not reach the test set. The
  gain is in large persons (> 10 %: +3.8 pp) and a little in tiny ones; images without a person do not improve.
* **Three reasons are mixed in this one run, and it cannot separate them:** (1) a much smaller guided part (3.3 K of
  37 K parameters, 5 of 9 blocks) that copies the teacher's features worse (hint error 0.486 vs 0.314); (2) the
  training stopped early: the best val CE is a lone minimum at epoch 47 (LR 5e-4, one LR halving), while train and val
  accuracy were still rising at the end (val 0.828 at epoch 66) – the same pattern as control 35; (3) the 09
  architecture itself, whose limit the TAKD experiment attributed to capacity.
* **For the thesis:** the "FitNets stage 1 as pre-training" gain depends on the architecture – large on the stride-1
  student (two runs, 0.8615 and 0.8657), small and not significant on 09. The faster 09 (23.4 ms) stays at ~82–83 %;
  the ~86 % level needs the stride-1 architecture (42.8 ms).
* Possible follow-ups (not run): continue 42 with patience 40 (as 29 for 28) to remove reason (2); guide `b7`
  (6×6×64, 7 of 9 blocks) against a 6×6 layer of the teacher to test reason (1).

### Student: notebooks 39 → 40 with a second seed (seed 26; notebooks 45 and 46, 2026-12-23)

The best recipe repeated with `SEED = 26` in both stages (new initial weights, data order, view choice, dropout);
everything else identical. 45 (stage 1, 1×1 regressor): val hint loss 0.318 (39: 0.314), 99 epochs (best 79), 106 min.
46 (stage 2, CE on the stored views): 62 epochs (best 42, LR 1.25e-4), 52 s/epoch, 53 min. Runs
`..._b2s1_fitnets1x1_hint_96_seed26`, `..._b2s1_fitnets1x1_views_96_seed26`, git `04e414a` / `7587107`.

Test (Keras float32): **accuracy 0.8584**, precision 0.8765, recall 0.8145, F1 0.8444, specificity 0.8976, ROC AUC
0.9327; confusion 3095 / 436 / 3823 / 705. Val: 0.8668, F1 0.8561, ROC AUC 0.9383. ECE 0.021, NLL 0.325.

| Test accuracy | seed 25 | seed 26 | seed 27 | seed 28 | mean ± std |
|---|---:|---:|---:|---:|---:|
| FitNets 1×1 start, CE (40 / 46 / 68 / 72; seeds 27, 28 added 2026-12-28/29) | 0.8657 | **0.8584** | 0.8608 | 0.8579 | **0.8607 ± 0.0036** |
| All FitNets starts without KD (38: 3×3, 40, 46, 68, 72) | | | | | 0.8609 ± 0.0031 (n = 5) |
| Hinton KD, random start (28 / 30 / 31) | 0.8563 | 0.8513 | 0.8527 | – | 0.8535 ± 0.0026 |
| CE on the stored views, random start (35) | 0.8399 | – | – | – | – |

McNemar (test): 46 vs 40 −0.73 pp (379 / 438, p = 0.042); vs 38 −0.31 pp (p = 0.41); **vs 35 +1.85 pp (p = 5·10⁻⁶)**;
vs 27 +2.06 pp (p = 2·10⁻⁷); vs 28 +0.21 pp (p = 0.60); vs 30 +0.71 (p = 0.07); vs 31 +0.57 (p = 0.14). FitNets runs (38,
40, 46) vs the three KD seeds: +0.84 pp, Welch t-test p = 0.037 (n = 3 each).

By person size (46 / 40): < 2 % 0.529 / 0.579, 2–10 % 0.825 / 0.818, > 10 % 0.901 / 0.911, no person – clean 0.906 /
0.911, no person with a tiny person 0.836 / 0.842; recall 0.814 / 0.824, specificity 0.898 / 0.903.

**Analysis.**

* **Seed 26 lands 0.73 pp lower than seed 25** – a larger seed spread than the KD recipe had (0.50 pp at most). 40 was
  the favourable draw; the recipe is **86.2 % ± 0.5 pp** (two seeds). With seeds 27 and 28 (68, 72): **86.1 % ± 0.4 pp**
  (four seeds) – this is the number to cite.
* **The FitNets-start gain is robust:** +1.85 pp over the CE control 35 with seed 26 (seed 25: +2.58), and all three
  FitNets starts (38, 40, 46: 0.8615, 0.8657, 0.8584) are above all three KD seeds (0.8513–0.8563): +0.84 pp on average
  (p = 0.037). The trainability finding stands with three independent stage-1 trainings.
* **"1×1 regressor better than 3×3" is not supported:** the two 1×1 seeds average 0.8621, the same as the 3×3 run (38,
  0.8615). The regressor size does not matter within the noise.
* The profile of 46 is that of 40 (high specificity 0.898, strong on images without a person, weaker on tiny persons
  0.529); its training stopped earlier (best epoch 42 at LR 1.25e-4, 62 epochs vs 91), which may account for part of the
  gap.
* **Consequence:** 40 / 43 stays the model for pruning and deployment (it is the trained one), but in the thesis its
  accuracy is reported together with the recipe's seed spread (86.2 ± 0.5 % in float).

### QAT of the deployment variant of 40 (notebook 47, 2026-12-23) – the new main model on the board

Notebook 43 applied to `models.deploy_variant(40)` (input Rescaling folded into the stem, MaxPool2D head; checked on val:
max |Δ logit| vs 40 = 1.2·10⁻⁵). Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_deploy_qat_96_seed25`, 24
epochs (best 14), 21 min, TF 2.22, not deterministic. INT8 `.tflite` written by the notebook: 88,224 B, no float tensors,
input `pixel − 128`, operators CONV_2D, DEPTHWISE_CONV_2D, PAD, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED (no MUL, no
REDUCE_MAX); QAT Keras vs INT8 on the calibration images 99.07 % equal decisions.

QAT Keras model (fake quantization, an estimate): test **0.8647** (val 0.8670), ECE 0.023 – the same as 43's QAT Keras
model (0.8650, p = 0.96) and as 43 INT8 (0.8643, p = 0.87); vs 40 float −0.10 pp (p = 0.70); vs the PTQ deployment
variant of 40 (0.8548) +0.99 pp (p = 4·10⁻⁴). Expected on the board: ~0.864 at ~29.4 ms.

**INT8, PC and board (2026-12-23):** PC **0.8636** (precision 0.882, recall 0.821, specificity 0.902, AUC 0.931);
ESP32-S3 ESP-NN identical decisions on all 8,059 images (outputs identical on 8,047, max 1 LSB). **Latency 29.28 ms**
(per image 29.83 ms), arena 103,244 B in internal SRAM, model 88,224 B; profile DEPTHWISE 15.60, CONV 13.26, PAD 0.41,
MAX_POOL 0.01, FC 0.01 ms – no MUL, no REDUCE_MAX. Comparisons (McNemar on the test split): vs its own QAT Keras model
−0.11 pp (65 flips, p = 0.32); vs 40 float −0.21 pp (146 / 163, p = 0.36); vs 43 INT8 −0.07 pp (172 / 177, p = 0.83, 95.7 %
equal decisions); vs the PTQ deployment variant of 40 +0.88 pp (273 / 202, p = 0.001); vs 38 INT8 +0.34 pp (p = 0.36);
vs 28 INT8 +0.79 pp (p = 0.037).

**Analysis.** QAT on the deployment graph gives the same result as QAT on the original graph (47 = 43 within noise) –
the folded input scaling and the MaxPool head change nothing in the quantization. 47 therefore combines both gains:
the accuracy of QAT (0.864, only 0.2 pp below the float model, while the PTQ loss was 1.1 pp) and the latency of the
deployment graph (29.3 ms instead of 42.9 ms, −32 %), with the same RAM and flash. **47 is the new main model on the
ESP32-S3 and the base for pruning** (the pruning runs start from the float weights of 40 in deployment form; the final
pruned models get their own QAT, so the QAT of 47 is the reference a pruned model has to be compared with).

### Student: EdgeDCNet13 – 09 with 4 more stride-1 blocks at 12×12, 6×6 and 3×3 (more depth and parameters), CE, 96×96 (notebook 25, 2026-12-15)

One change against 09: four extra depthwise-separable blocks with stride 1 (same channels in and out) on the small
maps: 12×12 +1 (32), 6×6 +2 (64), 3×3 +1 (128); 13 blocks, strides 1,2,1,2,1,1,2,1,1,1,2,1,1, channels
8,16,16,32,32,32,64,64,64,64,128,128,128; **66,122 deployed parameters** (09: 37,354, +77 %), ~2.61 M MACs (+35 %),
the same arena estimate and head. CE from scratch, everything else as 09. Run
`edgedcnet13_bn_rlr_stem8pad_ch128_96_seed25`. git `40438d7`. Session 60 min.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | Train acc (best epoch) | s / epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 09 | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 0.8319 | 26.7 |
| 27 (block 2 stride 1) | 114 | 94 | 0.3511 | 0.8404 | 0.8407 | 0.8582 | 52.8 |
| `edgedcnet13_bn_rlr_stem8pad_ch128_96_seed25` (25) | 106 | 86 | 0.3862 | 0.8211 | 0.8269 (epoch 105) | 0.8344 | 30.2 |

LR reductions only after epochs 69, 94, 102 (best epoch at LR 5e-4); early stopping ended the run at epoch 106 while
val accuracy was still rising (0.8269 in the last epoch, at a val loss that had not improved by min_delta for 20
epochs). Train − val gap 1.3 pp.

Test (8,059 images), Keras float32: **accuracy 0.8121**, precision 0.8500, recall 0.7305, F1 0.7857, specificity
0.8850, ROC AUC 0.8929; confusion TP/FP/TN/FN 2776 / 490 / 3769 / 1024. Val: accuracy 0.8211, F1 0.7998, ROC AUC
0.9051. ECE 0.026. McNemar (exact, test): against 09 529 / 568 (−0.48 pp, p = 0.25); against 27 454 / 661
(−2.57 pp, p = 6·10⁻¹⁰); against 12b 498 / 638 (−1.74 pp).

| Test accuracy by group | 09 | **25** | 27 |
|---|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.895 | 0.899 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.810 | 0.786 |
| Person < 2 % (584) | 0.536 | 0.483 | 0.524 |
| Person 2–10 % (1,465) | 0.782 | 0.750 | 0.790 |
| Person > 10 % (1,751) | 0.824 | 0.797 | 0.865 |

**Analysis.**

* **77 % more parameters in extra depth bring nothing.** Test 81.21 % against 81.70 % for 09 (−0.48 pp, p = 0.25),
  val equal (0.8211 vs 0.8206), and the training accuracy does not rise either (0.834 vs 0.832): the added blocks do
  not let the network fit the data better. The operating point only moved towards "no person" (recall 0.763 →
  0.731, specificity 0.865 → 0.885): fewer false alarms, more missed persons of every size.
* **The contrast with notebook 27 is the point for the thesis.** +28,768 parameters and +35 % MACs spent on more
  layers at 12×12 / 6×6 / 3×3: nothing; 0 extra parameters and +174 % MACs spent on twice the resolution in the
  middle blocks: +2.08 pp and the first training accuracy above the ceiling. For this student the limit was not
  the number of weights but how much spatial detail the middle layers can work with.
* **Possible reasons and caveats.** Plain stacked depthwise-separable blocks without residual connections are known
  to be harder to optimize as depth grows; the run may also be under-trained (first LR reduction only after epoch
  69, val accuracy still rising when early stopping on the val loss ended it). One seed. Not pursued further as a
  base; a residual version or a combination with 27 stays possible later.

### Student: EdgeDCNet9 with a per-position 1×1 conv head + global max ("score each region, take the max"), CE, 96×96 (notebook 26, 2026-12-15)

One change against 09: the head. Instead of MaxPool2D(3) → Dropout → Flatten → Dense(2), the 3×3×128 map goes
through Dropout → Conv2D(2, 1×1) at each of the 9 positions → GlobalMaxPooling2D, i.e. every region of the image gets
its own "person / no person" score and the strongest score per class wins. Same parameters (37,354 deployed), same
MACs and arena; on the MCU the head becomes CONV_2D + REDUCE_MAX. CE from scratch, everything else as 09. Run
`edgedcnet9_bn_rlr_stem8pad_ch128_convhead_96_seed25`. git `40438d7`. Session 47 min.

| Run | Epochs run | Best epoch | Val loss (best) | Val acc (best) | Max val acc | Train acc (best epoch) | s / epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 09 | 101 | 81 | 0.3928 | 0.8206 | 0.8211 | 0.8319 | 26.7 |
| `edgedcnet9_bn_rlr_stem8pad_ch128_convhead_96_seed25` (26) | 93 | 73 | 0.3911 | 0.8225 | 0.8225 | 0.8281 | 26.5 |

LR reductions after epochs 52, 66, 81, 89 (best epoch at LR 2.5e-4). Train − val gap 0.6 pp.

Test (8,059 images), Keras float32: **accuracy 0.8183**, precision 0.8268, recall 0.7776, F1 0.8015, specificity
0.8547, ROC AUC 0.8964; confusion TP/FP/TN/FN 2955 / 619 / 3640 / 845. Val: accuracy 0.8225, F1 0.8091, ROC AUC
0.9023. ECE 0.018. McNemar (exact, test): against 09 559 / 570 (+0.14 pp, p = 0.77); against 10 538 / 537
(p = 1.0); against 27 643 / 486 (−1.95 pp, p = 3·10⁻⁶); against 12b 579 / 489 (−1.12 pp, p = 0.006). Decisions
agree with 09 on 86.0 % of the test images.

| Test accuracy by group | 09 | **26** | 10 | 27 |
|---|---:|---:|---:|---:|
| No person, clean (3,758) | 0.877 | 0.867 | 0.869 | 0.899 |
| No person, tiny person < 0.5 % (501) | 0.776 | 0.758 | 0.747 | 0.786 |
| Person < 2 % (584) | 0.536 | 0.538 | 0.563 | 0.524 |
| Person 2–10 % (1,465) | 0.782 | 0.784 | 0.787 | 0.790 |
| Person > 10 % (1,751) | 0.824 | 0.852 | 0.841 | 0.865 |

**Analysis.**

* **The per-region head changes nothing in accuracy.** Test 81.83 % against 81.70 % for 09 (+0.14 pp, p = 0.77),
  val +0.2 pp, train accuracy not higher (0.828). It is statistically identical to notebook 10 (538 / 537 different
  images) and clearly below 27 (−1.95 pp).
* **It moves the operating point towards "person", not away from false alarms.** Recall +1.5 pp (0.763 → 0.778,
  large persons 0.824 → 0.852), specificity −1.0 pp; clean no-person images get slightly *worse* (0.877 → 0.867).
  This is the risk named before the run: with a max over regions, "person" wins if *any* region looks like one, so
  animals and human-like scenes are not rejected more easily. The same pattern as notebook 10 (GMP over 6×6): more
  "max over positions" shifts the decision, it does not add discrimination.
* **Consequence.** The head was not the bottleneck; together with 25 (depth) this leaves the middle-block resolution
  of 27 as the only architecture change that helped. Not pursued further. One seed.

### ★ Thesis highlight: where the student fails and the teacher does not – the room left for distillation (2026-12-12)

> **Finding.** Most of the student's errors are *not* the teacher's errors. Of the 1,374 test errors of the best
> distilled student (12b, KD T = 4, α = 0.9), only 363 (26 %) are on images that the teacher also gets wrong; **1,011
> (74 %) are on images the teacher classifies correctly.** The same holds without distillation (09: 76 % of 1,475
> errors). The teacher's own errors (533) form a hard core that the student rarely solves (12b is right on 170 of
> them), but they are only a quarter of the student's errors. The teacher therefore "knows" the correct answer for
> three quarters of what the student still gets wrong: in principle this is the part a better transfer of knowledge
> can still recover. Hinton KD so far recovers only a small part of it (09 → 12b: 1,128 → 1,011 errors where the
> teacher is right, −117 net), so the limit of the current student is not the teacher's knowledge but how much of it
> a 37 k-parameter network at 96×96 can absorb.

Test split (8,059 images); teacher = float32 MobileNetV2 @160 (0.9339, 533 errors); per-image outputs from
`test_outputs_float32.csv` and `results/teacher_mobilenetv2_160_seed25/fp32_pc_outputs.csv`.

| Student | Errors | Both wrong | Student wrong, teacher right | Share of student errors where the teacher is right | Student right, teacher wrong | Decision agreement with teacher |
|---|---:|---:|---:|---:|---:|---:|
| 09 (no KD) | 1,475 | 347 | 1,128 | 76.5 % | 186 | 83.7 % |
| 10 (no KD, 6×6) | 1,463 | 334 | 1,129 | 77.2 % | 199 | 83.5 % |
| 12 (KD T 4 α 0.9, val CE) | 1,473 | 354 | 1,119 | 76.0 % | 179 | 83.9 % |
| **12b (KD T 4 α 0.9, val KD)** | **1,374** | 363 | **1,011** | **73.6 %** | 170 | **85.4 %** |
| 13 (KD T 2 α 0.9, val KD) | 1,417 | 341 | 1,076 | 75.9 % | 192 | 84.3 % |
| 14 (KD T 4 α 0.5, val KD) | 1,403 | 362 | 1,041 | 74.2 % | 171 | 85.0 % |
| 20 (TAKD from asistent cnn + KD, T 4 α 0.9, val KD) | 1,388 | 360 | 1,028 | 74.1 % | 173 | 85.1 % |
| 22 (KD T 4 α 0.9 + attention transfer β 50, val KD) | 1,382 | 342 | 1,040 | 75.3 % | 191 | 84.7 % |
| 27 (no KD, block 2 stride 1, same 37 K params) | 1,307 | 355 | 952 | 72.8 % | 178 | 86.0 % |
| **28 (27 + KD T 4 α 0.9, val KD)** | **1,158** | 361 | **797** | **68.8 %** | 172 | **88.0 %** |
| asistent cnn (no KD, 304 K params) | 1,157 | 348 | 809 | 69.9 % | 185 | 87.7 % |
| asistent ds (no KD, 294 K params) | 1,233 | 338 | 895 | 72.6 % | 195 | 86.5 % |
| **asistent cnn + KD T 4 α 0.9 (18, 304 K params)** | **974** | 363 | **611** | **62.7 %** | 170 | **90.3 %** |

What KD changed (09 → 12b, image by image):

| Images | 09 wrong → 12b right | 09 right → 12b wrong | Net |
|---|---:|---:|---:|
| teacher right (7,526) | 555 | 438 | **−117 errors** |
| teacher wrong (533) | 53 | 69 | **+16 errors** |

The same for the assistant (16 → 18, CE → Hinton KD with the same recipe):

| Images | 16 wrong → 18 right | 16 right → 18 wrong | Net |
|---|---:|---:|---:|
| teacher right (7,526) | 455 | 257 | **−198 errors** |
| teacher wrong (533) | 57 | 72 | **+15 errors** |

TAKD for the student (09 → 20, soft labels from the distilled assistant instead of the teacher):

| Images | 09 wrong → 20 right | 09 right → 20 wrong | Net |
|---|---:|---:|---:|
| teacher right (7,526) | 539 | 439 | **−100 errors** (12b: −117) |
| teacher wrong (533) | 59 | 72 | **+13 errors** (12b: +16) |

Where the remaining errors of 12b lie (by the largest person's share of the image, `max_person_frac`):

| Group | Images | Teacher errors | 12b errors | 12b wrong, teacher right | Both wrong |
|---|---:|---:|---:|---:|---:|
| no person, clean | 3,758 | 97 | 527 | **481** | 46 |
| no person, tiny person (< 0.5 %) | 501 | 66 | 120 | 82 | 38 |
| person, < 2 % of the image | 584 | 201 | 254 | 100 | **154** |
| person, 2–10 % | 1,465 | 130 | 267 | 169 | 98 |
| person, > 10 % | 1,751 | 39 | 206 | **179** | 27 |

**Analysis.**

* **Two kinds of errors.** (a) *Shared errors* (363 for 12b) concentrate on tiny persons: in the < 2 % group the
  teacher itself fails on 201 of 584 images and 154 of the student's 254 errors there are shared. These are hard or
  label-ambiguous images (a person near the 0.5 % threshold, small at 160×160 and almost invisible at 96×96); no
  amount of distillation from this teacher can fix them. (b) *Student-only errors* (1,011) are where the knowledge
  exists but is not transferred.
* **The student-only errors are not the tiny persons.** Most of them are on clean no-person images (481: false
  alarms) and on large persons (179 of the 206 errors on persons covering > 10 % of the image). These are "easy" for
  the teacher. This points at capacity and resolution of the student, not at missing information, as the main limit:
  the largest recoverable reserve lies in the classes the teacher finds easiest.
* **KD transfers the teacher's knowledge – and some of its errors.** On images the teacher gets right, KD fixes 555
  errors of 09 and introduces 438 (net −117); on images the teacher gets wrong it does the opposite (net +16): the
  student moves toward the teacher on both, agreement rises from 83.7 % to 85.4 %. A lower α (more weight on the true
  labels) is the natural test of whether the +16 can be avoided without losing the −117. Notebook 14 (α = 0.5)
  answers no: net +15 on teacher-wrong images, −87 on teacher-right ones (09 → 14) – less of the useful transfer,
  the same harmful one.
* **Large churn behind a small net gain.** 09 → 12b changes the correctness of ~1,100 images to gain 101: the
  distilled student is a different model, not a corrected copy of 09. Seed variation is not yet measured, so part of
  the churn may be training noise.
* **What the student-only errors look like (inspection, 2026-12-12).** Finer size bins (persons, 12b / teacher error
  rate): < 2 % 0.435 / 0.344; 2–5 % 0.221 / 0.115; 5–10 % 0.148 / 0.066; 10–20 % 0.124 / 0.030; 20–40 % 0.110 /
  0.017; 40–70 % 0.114 / 0.010. The student keeps an ~11–12 % miss rate on persons covering 10–70 % of the image,
  where the teacher is almost perfect; single-person images are the worst (12b 15.4 % vs 5.3 % with ≥ 6 persons).
  These errors are confident, not boundary cases: 62 % of the student-only misses of large persons have
  P(person) < 0.2, and half of the student-only false alarms on clean images have P(person) > 0.8. A random sample
  of 24 + 24 such images (12b wrong, teacher right) shows two patterns:
  - *Missed "large" persons* are mostly **partial persons** (15 of 24): hands holding food or a phone, legs only,
    backs of heads, a torso with a tie, a back in bed. The COCO box of an arm or of legs reaching across the image is
    large, so `max_person_frac` is high although no body or face is visible. The rest are whole persons in unusual
    views (children with a teddy bear, a skateboarder against the sky, an old black-and-white photo).
  - *False alarms on clean images* are **animals and person-like objects** (8 + 1 of 24: dogs, cats, elephants, a
    sheep, a dog in a costume, dressed teddy bears) and **scenes where people usually are** (14 of 24: streets with
    traffic lights, offices with desks and monitors, rooms, a station, a kitchen, a luggage hall, bicycles and
    motorcycles).
  The small student relies on coarse cues – a body-like shape (four-legged animals) and the scene context – instead of
  recognizing human parts; the ImageNet-pretrained teacher at 160×160 separates them. These are recognition
  (capacity / features) errors, not resolution errors, which supports the capacity direction (assistant, larger
  student) over a higher early resolution for these groups.
* For the thesis: the upper bound for this teacher is not 93.4 % but set by the shared errors; if the student fixed
  all its student-only errors it would reach (8,059 − 363) / 8,059 = 95.5 % on test, i.e. above the teacher. The
  realistic target is much lower; the table quantifies how far each KD variant moves toward it.

### ★ Thesis highlight: keeping the early layers at a higher resolution – the user's idea that broke the student's ceiling (2026-12-14)

> **Finding.** Removing a single downsampling step in the early layers of the student (block 2 at stride 1 instead
> of 2, idea of the author of the thesis, 2026-12-12) raised EdgeDCNet from 81.70 % to **83.78 %** with CE and,
> combined with Hinton KD, to **85.63 %** – with exactly the same 37,354 parameters. It is the largest gain of any
> single change of the student, the only one that broke the ~84 % training-accuracy ceiling that every distillation
> method had hit (TAKD, attention transfer, T / α), and it made the student as accurate as a 304 K-parameter CNN.

| Model (test, 8,059 images) | Block 2 stride | Internal maps (blocks 1–9) | Params | MACs | Train acc | Test acc | Clean no-person | Persons > 10 % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 09 (CE) | 2 | 48, 24, 24, 12, 12, 6, 6, 3, 3 | 37,354 | 1.93 M | 0.832 | 0.8170 | 0.877 | 0.824 |
| 12b (09 + KD) | 2 | as 09 | 37,354 | 1.93 M | 0.844 | 0.8295 | 0.860 | 0.882 |
| **27 (CE)** | **1** | 48, 48, 48, 24, 24, 12, 12, 6, 6 | 37,354 | 5.28 M | **0.858** | **0.8378** | **0.899** | 0.865 |
| **28 (27 + KD)** | **1** | as 27 | 37,354 | 5.28 M | **0.872** | **0.8563** | 0.889 | **0.913** |
| CNN assistant 16 (CE) | – | 48, 24, 12, 6 | 304,594 | ~41 M | – | 0.8564 | 0.887 | 0.907 |
| 10 (09, block 8 stride 1) | 2 | 48, 24, 24, 12, 12, 6, 6, 6, 6 | 37,354 | 2.64 M | – | 0.8185 | 0.869 | 0.841 |
| 25 (09 + 4 stride-1 blocks at 12/6/3, CE) | 2 | 13 blocks: 48, 24, 24, 12, 12, 12, 6, 6, 6, 6, 3, 3, 3 | 66,122 | 2.61 M | 0.834 | 0.8121 | 0.895 | 0.797 |

Why it matters for the thesis:

* **Capacity is not only the number of parameters.** The same weights are applied at 4× more positions in blocks
  3–9; the network computes 2.7× more and fits the data better (training accuracy 0.832 → 0.858 with the same weights
  and data). For a microcontroller this is a different trade-off than adding parameters: Flash stays the same, the
  cost moves to latency and activation memory (to be measured on the ESP32-S3).
* **Parameters added as depth at low resolution do not do the same.** Notebook 25 adds 77 % parameters (+35 % MACs)
  as four more blocks at 12×12 / 6×6 / 3×3: test 81.21 % (−0.48 pp against 09), training accuracy unchanged (0.834).
* **Where the resolution is kept matters.** Higher resolution only in the last two blocks (notebook 10) gave
  nothing (+0.15 pp); keeping it in the middle blocks (24×24 / 12×12 instead of 12×12 / 6×6), where parts and
  objects are formed, is what helps.
* **It fixed the error type that distillation could not.** The false alarms on clean no-person images (the largest
  error group of every EdgeDCNet, and the one KD even made worse: 09 0.877 → 12b 0.860) dropped to 0.899. The
  expectation stated before the run (that early resolution would help tiny persons and not the false alarms) was
  wrong: tiny persons did not change (0.524), the false alarms did.
* **It makes distillation work better.** On this student the same KD recipe gives +1.85 pp (19 % of the gap to the
  teacher) instead of +1.25 pp (11 %) – the positive confirmation of the capacity finding above.
* **The cost on the ESP32-S3 (measured, INT8, ESP-NN):** 42.79 ms per inference instead of 23.36 ms (1.83× for 2.7×
  the MACs: ESP-NN handles the larger maps more efficiently per MAC) and an arena of 103.3 KB instead of 85.1 KB
  (+21 %, still internal SRAM); the model file is the same size (82.9 KB). PTQ keeps the accuracy (85.57 % INT8 on
  the PC and on the device, identical decisions on all 8,059 images). 85.6 % at 43 ms on a 240 MHz microcontroller,
  against 82.6 % at 23 ms (12b) and 93.1 % at 661 ms (teacher).
* Caveats: one seed per run, except 28, which was repeated with seeds 26 and 27 (notebooks 30, 31): 0.8513 and 0.8527,
  so the recipe gives **85.3 % ± 0.26 pp** (three seeds, range 85.1–85.6 %). The seed-to-seed spread (largest pairwise
  difference 0.5 pp) is well below the gains this finding rests on (+2.08 pp for the architecture, +1.35 to +1.85 pp,
  +1.57 pp on average, for KD on top of it). The CE run 27 has a single seed; the control 35 (CE on the same stored views as the KD runs) lands at 0.8399 (= 27, p = 0.61), so the KD gain comes from the soft labels, not from the fixed views (+1.35 pp over 35, three seeds).

### ★ Thesis highlight: the teacher-assistant experiment – the limit is the student's capacity, not the teacher–student gap (2026-12-13)

> **Finding.** The modest gain that Hinton KD gives EdgeDCNet9 (+1.25 pp) is not caused by the size gap between the
> MobileNetV2 teacher (~2.2 M parameters, 160×160) and the 37 K-parameter student, but by the capacity of the student
> itself. A teacher assistant placed halfway between them (TAKD, Mirzadeh et al. 2020: a 304 K-parameter CNN at the
> student's 96×96 input, 87.9 % test after its own distillation) does not raise the student above direct KD from the
> teacher (82.78 % vs 82.95 %, p = 0.68), although the student imitates it far more easily. Whatever the source of
> its soft labels, the student converges to the same training accuracy of about 84 % and a test accuracy of about
> 83 %, while a larger network trained with exactly the same KD recipe gains almost twice as much.

Independent observations support it (one seed each; test split, 8,059 images):

| Observation | Evidence |
|---|---|
| (a) A larger student absorbs more of the same knowledge | Same KD recipe (T 4, α 0.9, same 32 views): EdgeDCNet9 09 → 12b +1.25 pp (closes 11 % of its gap to the teacher); asistent cnn 16 → 18 +2.27 pp (closes 29 %) |
| (b) A closer teacher does not help the small student | KD from the assistant (20) vs KD from the teacher (12b): −0.17 pp, p = 0.68; the KD term (distance to the soft labels) is ~30 % lower with the assistant, yet test accuracy does not move |
| (c) The student's fit is capped at ~84 % whatever it learns from | Train accuracy at the best epoch: CE 0.832 (09); KD from the teacher 0.844 / 0.845 / 0.843 (12b, 13, 14: T and α changed); KD from the assistant 0.841 (20). Test: 0.817 → 0.824–0.830. The assistant reaches 0.881 (CE) and 0.912 (KD) on the same data |
| (d) Copying *where* the teacher looks does not help either (added after notebook 22) | KD + attention transfer (22): the student's attention maps match the teacher's almost exactly (val cosine 0.96–0.98, 12b 0.72–0.90), yet test 0.8285 vs 0.8295 (p = 0.83) and train accuracy 0.839. The same on the stronger stride-1 student (33, after this table was written): maps at cosine 0.96–0.98 (28: 0.76–0.94), test 0.8548 vs 0.8563 for 28 (p = 0.71), +0.14 pp over the three-seed mean – so the null result of AT does not depend on capacity |
| (e) Give the student more capacity and KD works better (added after notebook 28) | Block 2 at stride 1 (same 37 K parameters, 2.7× the computation): CE 0.8378 → KD 0.8563, +1.85 pp, 19 % of the gap to the teacher closed (09: +1.25 pp, 11 %); net KD transfer on teacher-right images −155 errors (09: −117) |
| (f) Part of the ceiling is optimization, not capacity (added after notebook 38) | The same stride-1 architecture and 37 K parameters, started from FitNets hint-trained weights (first 7 blocks matched to MobileNetV2 96 features) and trained with plain CE: train accuracy 0.885 (random start 0.855–0.858), test 0.8615 vs 0.8399 (+2.16 pp, p = 2·10⁻⁷), = FitNets + KD (37, 0.8620). Hinton KD adds nothing on top of the hint start. A second stage-1 training with a 1×1 regressor (39 → 40) gives train 0.884 and test 0.8657. So a better starting point raises the fit that the 37 K network reaches; on the 09 architecture the same hint start (41 → 42) raises the fit (max train 0.852, 09 0.836) but gives only +0.69 pp test (p = 0.12), so there the capacity limit largely stands |

| Model | Deployed params | Train acc (best epoch) | Test acc, CE | Test acc, KD from the teacher | Test acc, KD from the assistant |
|---|---:|---:|---:|---:|---:|
| EdgeDCNet9 (09 architecture) | 37,354 | 0.832 (CE) / 0.841–0.845 (KD) | 0.8170 | **0.8295** (12b) | 0.8278 (20) |
| asistent cnn | 304,594 | 0.881 (CE) / 0.912 (KD) | 0.8564 | **0.8791** (18) | – |
| Teacher MobileNetV2 @160 | ~2.2 M | – | 0.9339 | – | – |

Together with the error analysis above (three quarters of the student's errors are on images the teacher gets
right), the conclusion for the thesis is: the knowledge needed to correct most of the student's errors exists and
can be transferred – a larger network does absorb it – but a 37 K-parameter network at 96×96 cannot hold more of
it. Further gains for EdgeDCNet9 must come from its capacity (architecture) or from a different kind of
supervision, not from a better-matched teacher.

Caveats: one seed per run. On the validation split the assistant-distilled student is +1.0 pp above 12b (0.8411 vs
0.8311), the opposite of the test result, and its val − test difference (1.33 pp) is the largest of all runs; the
test split is the thesis criterion, and repeated seeds (planned for later) are needed before the "no gain from
TAKD" part is stated as final. The capacity part rests on (a) and (c) as well and does not depend on this point.

### ★ Thesis highlight: part of the student's "capacity ceiling" is trainability – the same network fits better from a better start (2026-12-19)

> **Finding.** The training accuracy at which EdgeDCNet stalls was read as the limit of its capacity (what a network
> of 37,354 parameters can represent). Notebook 38 shows that, for the stride-1 student, a large part of it is a limit
> of **trainability** (what Adam with our schedule finds from a random start). With the identical architecture,
> parameters, data (the 32 stored views), loss (plain CE with the true labels), optimizer and schedule, and only a
> different starting point – the first 7 blocks pre-trained to reproduce MobileNetV2 96 features (FitNets stage 1) –
> the network reaches **0.885 train accuracy instead of 0.855** and **86.15 % test instead of 83.99 %** (+2.16 pp,
> p = 2·10⁻⁷), with the same train–val gap. A solution with a better fit therefore exists in the same network; from a
> random start the optimizer does not reach it. The hint training acts as the pre-training that tiny networks do not
> otherwise have: the gain comes without enlarging the model, so without any cost on the device.

| Same stride-1 network (37,354 parameters), CE on the stored views | Start | Train acc (best epoch) | Val acc | Test acc | Epochs (best) |
|---|---|---:|---:|---:|---:|
| 35 | random (seed 25) | 0.855 | 0.849 | 0.8399 | 82 (62) |
| 38 | FitNets stage-1 weights (notebook 36, 3×3 regressor), rest seed 25 | **0.885** | 0.867 | 0.8615 | 84 (64) |
| 40 (added 2026-12-20) | FitNets stage-1 weights (notebook 39, 1×1 regressor), rest seed 25 | 0.884 | **0.870** | **0.8657** | 91 (71) |
| 46 (added 2026-12-23) | as 40 with seed 26 (stage 1 = notebook 45) | 0.877 | 0.867 | 0.8584 | 62 (42) |
| 68 (added 2026-12-28) | as 40 with seed 27 (stage 1 = notebook 67) | 0.891 | 0.862 | 0.8608 | 90 (70) |
| 72 (added 2026-12-29) | as 40 with seed 28 (stage 1 = notebook 71) | 0.875 | 0.864 | 0.8579 | 72 (52) |
| For reference: 28 (Hinton KD, random start) | random (seed 25) | 0.872 | 0.863 | 0.8563 | 148 (128) |

Train accuracy at convergence (mean of the last eight epochs, added 2026-12-31): random start 0.858 (27) and 0.868 (87 = 35 continued),
FitNets start 0.887 / 0.885 / 0.882 / 0.894 / 0.878 (38 / 40 / 46 / 68 / 72). The 0.855 of 35 is its best epoch, early in the LR schedule; compared at
convergence the gap in fit is about 2 pp, not 3.

* **Two different limits:** *capacity* is what the network can represent – if it were the limit, the only way forward
  would be a larger or different network; *trainability* is what the optimizer finds from a random start. Until
  notebook 38 only the second had been observed, and it was read as the first.
* **Interpretation for the thesis – FitNets stage 1 as pre-training for a tiny network:** large networks start from
  pre-trained weights (the MobileNetV2 teacher was fine-tuned from ImageNet), but no pre-trained weights exist for a
  37 K-parameter network like EdgeDCNet. Stage 1 of FitNets replaces that pre-training: the network is pre-trained to
  imitate the features of a large pre-trained model instead of on ImageNet. For a large network on a dataset of
  VWW's size (~104 K training images), ImageNet pre-training is expected mainly to **shorten** the training (the
  generic low-, mid- and high-level features need not be learned again), not to raise the final accuracy much: He et
  al. 2019 ("Rethinking ImageNet Pre-training") reach the pre-trained accuracy from scratch on COCO with a longer
  schedule, and pre-training made a large difference only with ≤ ~10 K images (the user's view; a MobileNetV2 trained
  from scratch on VWW was not run). **For the tiny student the hint start changes the end point, not only the speed:**
  from a random start the network was trained to convergence (27: LR down to 1.6e-5, 114 epochs; a longer schedule did
  not help the KD student either, notebook 29) and still stopped at 0.858 train accuracy, while the hint start ends at
  0.885 (35 → 38; 35 continued with patience 40, notebook 87: converged at 0.868 train accuracy and 0.848 val accuracy). Stated this way: **trained from scratch, the network stops at ~84 %; pre-trained from the teacher's
  features, the same network reaches ~86 %** (35 → 38). This is a stronger and more useful claim than "the network is
  too small", because the gain comes **without enlarging the model – no cost in latency, arena or Flash on the
  ESP32-S3** (same architecture and parameters as 28: 42.8 ms, 103 KB arena with ESP-NN).
* **Not a longer training:** 38 and 35 ran about as long and 38 is ahead at every epoch (epoch 30: 0.832 vs 0.796 val
  accuracy). The extra cost is stage 1 (101 min).
* **Hinton KD acts partly in the same way:** soft labels also raise the train accuracy of the random-start network
  (28: 0.872 vs 0.855), and KD adds nothing once the start is hint-trained (37 = 38) – both help the optimizer to the
  same better region rather than adding capacity.
* **What it changes in the earlier capacity finding (TAKD highlight):** "the student is capped by its capacity" must
  be read as "capped by its capacity *when trained from a random start*". The architecture still matters (block 2 at
  stride 1: +2 pp over 09 with CE; the 8× larger assistant is still stronger), and the true capacity limit of the
  stride-1 student is unknown – it is at least 0.885 train accuracy. Whether the 09 architecture (ceiling ~0.84) would
  also rise with a hint-trained start was not tested.
* **Caveats:** one seed for both stages; the start still comes from a teacher (MobileNetV2 96 features), so this is
  "a better start found through the teacher", not a teacher-free initialization.

### ★ Thesis highlight: the knowledge-transfer methods overlap – attention transfer is redundant with Hinton KD and FitNets (2026-12-19)

> **Finding.** On the stride-1 student, each of the three methods transfers useful knowledge on its own, but they do
> not add up: every one brings the student to about 85–86 % test accuracy and combining them gives nothing more.
> Attention transfer in particular is redundant: alone it helps nearly as much as Hinton KD, but on top of Hinton KD it
> adds nothing, because the other methods very probably already carry the information it brings – where in the image
> the evidence for "person" is.

| Test accuracy (seed 25) | Without Hinton KD | With Hinton KD |
|---|---:|---:|
| No feature term (random init) | 0.8399 (35) | 0.8563 (28); 0.8535 ± 0.0026 over 3 seeds |
| Attention transfer β 50 | 0.8517 (34): +1.18 pp, p = 0.0025 | 0.8548 (33): −0.15 pp vs 28, p = 0.71 |
| FitNets (hint-trained start) | 0.8615 (38): +2.16 pp, p = 2·10⁻⁷ | 0.8620 (37): −0.05 pp vs 38, p = 0.91 |

* **Why AT is a subset of the others:** an attention map keeps only *where* a layer is active (mean of squared
  activations over channels: 189 numbers per image at 12×12 + 6×6 + 3×3) and discards *what* was recognized. Hinton
  KD already teaches much of the focus without an AT term (28's maps match the teacher's at val cosine 0.92 / 0.94 /
  0.76 at 12×12 / 6×6 / 3×3; 38, without any teacher term in stage 2: 0.95 / 0.96 / 0.86), and FitNets matches the full 12×12×32 feature tensor (4,608
  numbers per image), which contains the spatial pattern too. Forcing the maps closer (33: cosine 0.96–0.98) does not
  change any group of images.
* **AT alone is useful and suited to the task:** it is a classification method (Zagoruyko & Komodakis 2017), and on
  VWW its gain falls on persons (< 2 %: 0.553 → 0.592, 2–10 %: 0.810 → 0.832, > 10 %: 0.875 → 0.892, 34 vs 35) –
  telling the student where the person is helps to find small persons. It is the cheapest signal of the three and the
  best-calibrated (ECE 0.024), but the weakest.
* **The same on the 09 student:** KD + AT (22) = KD (12b), −0.10 pp, p = 0.83.
* **Caveats:** one seed per cell; 34 trained 47 epochs longer than its control 35 (the AT term delays early
  stopping). Checked with notebook 87 (35 continued with patience 40): the control had converged, and at equal LR 34
  stays 0.8–1.0 pp above it on val, so AT's solo gain is not training length.

## Structured pruning – design notes (2026-12-22, before any pruning run)

Decided with the user; recorded here because they are part of the method chapter.

* **Pipeline of the deployed model:** training of the stride-1 architecture with a FitNets start (feature distillation
  as pre-training, notebooks 39 → 40) → **structured pruning → fine-tuning → QAT → INT8 → ESP32-S3**, each step a
  separate run with its own results (no merged steps).
* **Finding (deployment): only structured (channel) pruning can reduce latency and RAM on this device:** TFLM and ESP-NN run dense kernels –
  a zero weight is still multiplied, the tensors keep their shapes and sizes, and there are no sparse kernels (and no
  N:M sparsity hardware on the ESP32-S3). Removing whole channels makes the network physically smaller (fewer MACs,
  smaller activations → smaller arena). Unstructured pruning and weight clustering only shrink the compressed file
  (zip) of a model that is already ~85 KB; they stay as a last, optional experiment.
* **Pruning unit:** an output channel of a pointwise (1×1) convolution or of the stem, together with everything that
  only exists because of it – its BN channel, the matching channel of the next depthwise convolution (depthwise
  channels are tied 1:1 to their input channels) and its BN, and the matching input column of the next pointwise
  convolution (or of the Dense head after `b9`). No residual connections, so every layer can be pruned independently.
* **Criterion: first-order Taylor on BatchNorm** (Molchanov et al. 2019): importance of a channel =
  (γ·∂L/∂γ + β·∂L/∂β)², summed over the training images – the estimated change of the loss when the channel (its scale
  and its shift) is removed. **Measured where the channel really ends:** a channel of block l is scored on
  `b{l+1}_dw_bn` (zeroing only the pointwise output would leave the next depthwise BN shift as a constant), the stem
  channels on `b1_dw_bn`, the last block on `b9_pw_bn`. The loss is the fine-tuning loss (CE on the stored views).
  **Control: random selection with the same number of channels in every layer as the Taylor result**, so that only
  *which* channels are kept differs (random channel pruning is often competitive: Li et al., CVPR 2022 – so the
  per-layer widths may matter more than the criterion).
* **Criteria not used, and why (arguments, not measurements):**
  * *L1/L2 norm of the filters* (Li et al. 2017): every convolution is followed by BatchNorm, which re-normalizes each
    channel, so the scale of a filter's weights does not determine the scale of its output – a filter with a small
    norm can have a large output. In principle a weak signal here; however, Li et al. (CVPR 2022) find that newer
    criteria are only comparable to plain L1/L2 under equal conditions, so it is **not called weak without our own
    measurement** – kept as an optional late test.
  * *BN γ alone* (Network Slimming, Liu et al. 2017): meant to be used with an L1 penalty on γ during training, which
    pushes unimportant channels to γ ≈ 0; our models were trained without it, so small γ is not a reliable signal.
  * *Mean activation / APoZ*: data-driven but blind to the effect on the loss.
* **Threshold: global** – one ranking over all layers by importance per cost (cost = what removing the channel saves;
  MACs or, better, measured latency), with a minimum width per layer to avoid bottlenecks; local (uniform ratio)
  later as a comparison.
* **Schedule: iterative** – remove a step of the budget, fine-tune briefly, re-score, repeat; models saved at the
  target levels, which then get the full fine-tuning → QAT → INT8 → device chain. One-shot and gradual pruning later.
* **Latency is measured before any training:** latency and arena depend on the network's shape, not on its weight
  values, so untrained width variants (`build_edgedcnet9(channels=...)`, INT8 conversion, `mcu_run.py --bench-only`)
  give the real cost of each layer width on the ESP32-S3 – including whether ESP-NN prefers channel counts that
  match its SIMD width (16 int8 lanes) – and can serve as the cost in the global ranking.
* **Selection only on val (mentor's review, 2026-12-23):** pruning levels, criteria and compression pipelines are
  compared and chosen on the val split; the test split is evaluated once per final model. (The stride-1 idea came from an
  error analysis that also looked at test-set errors – to be stated in the methodology chapter.)
* **Controls, later:** random selection (above); the pruned architecture trained from scratch (do the inherited
  weights matter? Liu et al. 2019 compare exactly this – linked to our trainability finding); fine-tuning with KD
  (teacher: the unpruned 40 or MobileNetV2).

### Latency table of untrained width variants on the ESP32-S3 (2026-12-22, `scripts/latency_sweep.py`)

42 untrained INT8 variants of the stride-1 architecture (one unit narrowed at a time, the others at full width),
ESP-NN build, 50 consecutive `Invoke()` each (std ≤ 0.013 ms). Raw data: `results/latency_sweep/latency_espnn.csv`.

> **★ Methodology finding (the user asked to keep it): latency and arena on the device can be measured before any
> training.** They depend only on the network's shape (layer types, widths, resolutions), not on the weight values:
> an untrained network of the same shape, converted to INT8 and run with `--bench-only`, gives the same numbers as
> the trained model – untrained `base` 42.792 ms vs the trained model 40 42.79 ms; untrained `ref_09` 23.346 ms vs
> the trained 09 23.37 ms (same arena within a few hundred bytes). So architecture and pruning decisions can be
> costed on the real hardware in minutes, without a single training run (`scripts/latency_sweep.py`; the idea of
> latency-guided pruning: NetAdapt, Yang et al. 2018). Weights: Keras initialization; BN statistics set from 256
> calibration images so that the INT8 ranges are realistic.

| Unit (full width) | Narrowed to a multiple of 8: saved ms | Narrowed to a non-multiple of 8: ms (base 42.79) |
|---|---|---|
| stem (8) | – (no smaller multiple of 8) | 4: 52.6 · 6: 54.5 · 7: 55.8 |
| b1 (8) | – | 4: 61.7 · 6: 65.7 · 7: 67.4 (arena 94–101 KB) |
| b2 (16, 48×48) | 8: **0.19** | 12: 70.4 · 14: 74.4 · 15: 76.2 (arena 177–191 KB) |
| b3 (16, 48×48) | 8: **0.94** | 12: 54.9 · 14: 57.2 · 15: 58.3 (arena 138–147 KB) |
| b4 (32) | 24: 0.25 · 16: **1.46** | 28: 57.9 · 31: 60.9 |
| b5 (32) | 24: 0.28 · 16: **0.89** | 28: 49.7 · 31: 51.3 |
| b6 (64) | 56: −0.11 · 48: 0.44 · 32: **0.87** | 63: 53.1 |
| b7 (64) | 56: −0.03 · 48: 0.31 · 32: **0.61** | 63: 48.7 |
| b8 (128) | 112: 0.13 · 96: 0.50 · 64: **0.78** | 127: 51.1 |
| b9 (128) | 112: 0.57 · 96: 1.14 · 64: **2.27** | 127: 42.82 (= base) |

`all_x0.75` (6, 6, 12, 12, 24, …): 98.5 ms, arena 176 KB; `all_x0.5` (4, 4, 8, 8, 16, …): 50.0 ms – both slower than the
full network, because the stem / early widths are not multiples of 8.

**Findings.**

* **ESP-NN is fast only when the channel counts are multiples of 8.** Any other width falls back to slower kernels:
  +6 to +34 ms (up to +78 %) and, in the 48×48 layers, a much larger arena (b2 with 12 channels: 177 KB instead of
  103 KB). Pruning must therefore keep every width a multiple of 8; the stem and b1 (8 channels) cannot be pruned
  at all.
* **At a fixed resolution the number of channels barely matters:** halving any one layer (to a multiple of 8) saves
  only 0.2–2.3 ms although it removes 0.3–0.6 M MACs – 0.3–8 µs per thousand MACs saved, while the network costs
  8.1 µs per kMAC on average. b2 16 → 8 (−11.5 % of all MACs) saves 0.19 ms. The 16-lane SIMD of the ESP32-S3
  processes 8 and 16 channels in about the same time.
* **Latency is driven by the spatial resolution, not by the MAC count:** the 09 shape (blocks 2–3 at 24×24 instead of
  48×48, same channels) is 19.4 ms faster; the sum of all multiple-of-8 halvings would save only ≈ 8 ms (−19 %, if the
  savings add up – to be measured), for roughly half the network's channels.
* **Consequence for the pruning plan:** channel pruning alone has a small latency upside on this device. The levers
  that move latency are the spatial resolution and the number of layers working at high resolution (whole-block
  removal, i.e. depth pruning, of the stride-1 blocks).
* **The explicit padding costs nothing extra:** the TFLite converter already fuses `ZeroPadding2D(1)` + a 3×3 'valid'
  stride-1 depthwise convolution into one convolution with 'same' padding – the INT8 graph of `base` has only 4 PAD
  operations (stem and the three stride-2 blocks), the same as `base_samepad` (built with padding='same', checked:
  identical outputs with the trained weights of 40). The idea "remove the PAD operations" is therefore void.

### Second round of the latency study and per-operator profile (2026-12-22, firmware "vww_bench 4")

Untrained variants, ESP-NN build (`base` re-measured on the new firmware: 42.744 ms, before 42.792 ms).

| Variant | Widths (stem, b1..b9) | Blocks | ms | vs base | M MAC | Arena |
|---|---|---:|---:|---:|---:|---:|
| all_half8 | 8 8 8 8 16 16 32 32 64 64 | 9 | 35.14 | −7.61 | 2.32 | 81,708 |
| late_half8 | 8 8 16 16 16 16 32 32 64 64 | 9 | 36.22 | −6.52 | 3.19 | 100,220 |
| no_b1 | 8 16 16 32 32 64 64 128 128 | 8 | 37.34 | −5.40 | 4.97 | 102,828 |
| no_b3 | 8 8 16 32 32 64 64 128 128 | 8 | 37.27 | −5.48 | 4.36 | 105,836 |
| no_b5 | 8 8 16 16 32 64 64 128 128 | 8 | 39.91 | −2.84 | 4.53 | 102,444 |
| no_b7 | 8 8 16 16 32 32 64 128 128 | 8 | 41.16 | −1.59 | 4.61 | 101,932 |
| no_b9 | 8 8 16 16 32 32 64 64 128 | 8 | 41.55 | −1.19 | 4.65 | 100,908 |
| base_samepad | as base | 9 | 42.74 | 0.00 | 5.28 | 103,292 |

The single-unit savings add up: `all_half8` measured 35.14 ms, predicted 35.11; `late_half8` 36.22 vs 36.14.

**Per-operator profile** (`PROFILE 20`; the profiled Invoke is 0.05 ms slower than the plain one):

| ms (share) | base = architecture of 40 | ref_09 = architecture of 09 |
|---|---:|---:|
| **MUL – the input `Rescaling(1/255)`** | **9.59 (22 %)** | **9.61 (41 %)** |
| DEPTHWISE_CONV_2D (9 layers) | 15.59 (36 %) | 7.18 (31 %) |
| CONV_2D (stem + 9 pointwise) | 13.38 (31 %) | 6.18 (26 %) |
| **REDUCE_MAX – the GMP head over 6×6×128** | **3.79 (9 %)** | – (MAX_POOL_2D 3×3: 0.016) |
| PAD (4: stem + stride-2 blocks) | 0.41 | 0.34 |
| FULLY_CONNECTED | 0.01 | 0.02 |
| Sum | 42.78 | 23.34 |

Per layer (base): the 48×48 part costs 23.5 ms (stem conv 1.76; b1 dw 4.05 + pw 1.41; b2 dw 4.05 + pw 2.73; b3 dw 3.19
+ pw 2.33), the 24×24 part 4.9 ms, the 12×12 part 2.7 ms, the 6×6 part 1.9 ms.

**Findings.**

* **A third of the latency is spent in two operators that compute nothing useful and can be removed without
  changing the network's function or retraining:**
  * *The input MUL (9.6 ms):* the `Rescaling(1/255)` layer becomes an int8 MUL over the 96×96×3 input. With the input
    quantized as `pixel − 128` (scale 1) and the MUL output at scale 1/255, zero point −128, the MUL maps every int8
    value to itself – an identity that costs 9.6 ms (the int8 MUL has no fast ESP-NN kernel). Folding the 1/255 into
    the stem kernel (the stem is linear, without bias, before BN; the zero padding is zero in both domains) removes
    it exactly. The same holds for every EdgeDCNet model (09: 41 % of its latency); the teacher has a MUL + ADD
    (scaling to [−1, 1]) in the same place.
  * *The GMP head (3.8 ms):* `GlobalMaxPooling2D` becomes REDUCE_MAX, which is slow; on the 6×6 map it is exactly
    `MaxPool2D(6×6)`, which ESP-NN runs in ~0.02 ms (09's MaxPool2D(3×3): 0.016 ms).
  * Together ≈ −13.4 ms: the architecture of 40 would run at ≈ 29.4 ms instead of 42.8 ms (−31 %) **with identical
    outputs** – more than the ceiling of channel pruning (−7.6 ms for halving every layer), at no accuracy cost.
* **Depthwise convolutions with 8 channels are slow:** b1/b2 depthwise (8 channels, 48×48) take 4.05 ms each, b3
  depthwise (16 channels, 48×48) only 3.19 ms; in `all_half8` b3 depthwise with 8 channels takes 4.05 ms again.
  ESP-NN's depthwise kernel is efficient from 16 channels on – narrowing a layer to 8 can make its depthwise
  convolution slower, and widening the stem / b1 from 8 to 16 might even make them faster (to be measured).
* **Depth pruning saves more per layer than channel pruning:** removing one 48×48 block (b1 or b3) saves 5.4–5.5 ms,
  as much as halving all channels of b4–b9; removing a late block 1.2–2.8 ms. The savings of separate changes add up.

**Deployment variant (`src/models.deploy_variant`, `convert_tflite.py --deploy`) – local check on the 1,500
calibration images (2026-12-22, test files in the scratchpad only, nothing on Drive):**

| Model (head) | Keras: deploy vs original | INT8 operators (deploy) | INT8 deploy vs existing PTQ INT8 |
|---|---|---|---|
| 40 (GMP) | max \|Δ logit\| 7.6·10⁻⁶, 1500/1500 decisions | PAD 4, CONV 10, DW 9, **MAX_POOL_2D**, FC – no MUL, no REDUCE_MAX | 1234/1500 identical outputs, **1500/1500 decisions**, max \|Δ gap\| 0.15 (2 LSB) |
| 09 (MaxPool 3×3) | 6.2·10⁻⁶, 1500/1500 | PAD 5, CONV 10, DW 9, MAX_POOL_2D, FC – no MUL | 1499/1500 identical, 1500/1500 decisions |
| 07 (GAP) | 3.0·10⁻⁶, 1500/1500 | …, **AVERAGE_POOL_2D**, FC – no MUL, no MEAN | – (not converted before) |

Input quantization stays `pixel − 128`. The few 1–2 LSB differences come from the re-calibrated activation ranges
(the float activations differ by ~10⁻⁶), not from a different function. Test-split accuracy and the board latency
are measured by the user (`eval_tflite.py`, `mcu_run.py` on `<run>_int8_deploy.tflite`).

**Deployment variant on the test split and on the ESP32-S3 (2026-12-23, PTQ, firmware vww_bench 4, ESP-NN).**

| Model | Test acc. INT8: original → deploy | Same decisions (original vs deploy) | Invoke (bench) | Per image | Arena | `.tflite` |
|---|---|---:|---|---|---|---|
| **40** | 0.8547 → **0.8548** (5 / 4 images, p = 1.0) | 8,050 / 8,059 | **42.81 → 29.34 ms (−31.5 %)** | 43.38 → 29.84 ms | 103,308 → 103,196 B | 83,440 → 84,008 B |
| **09** | 0.8147 → **0.8147** (identical confusion matrix) | 8,059 / 8,059 | **23.37 → 13.48 ms (−42.3 %)** | 23.91 → 13.98 ms | 85,148 → 85,036 B | 79,832 → 80,520 B |

ESP32-S3 = PC on every image (40: 8,048 identical outputs, the rest within 1 LSB; 09: 8,041). Profile of 40-deploy
(`int8_deploy_mcu_espnn_profile.json`): depthwise 15.58 ms, CONV_2D 13.36, PAD 0.41, MAX_POOL_2D 0.01, FC 0.01 –
sum 29.36 ms; the MUL (9.59 ms) and REDUCE_MAX (3.79 ms) are gone, everything else unchanged.

**Findings.**

* **The prediction held to 0.05 ms:** 42.81 − 9.59 − 3.78 = 29.4 ms expected, 29.34 ms measured; for 09 23.37 − 9.6 =
  13.8 expected, 13.48 measured. **Same accuracy, 31 % (40) and 42 % (09) less latency, no training** – a graph-level
  optimization that beats the whole budget of channel pruning (−7.6 ms for halving every layer).
* **Lesson for the thesis:** a third of the inference time of the deployed models was spent in two operators that
  compute nothing the network needs (an identity rescaling of the input and a global max implemented by a slow
  reduction). They only became visible with a per-operator profile on the device – a FLOPs/MAC count does not show them
  (the input MUL has 27,648 multiplications, 0.5 % of the MACs, but 22 % of the time).
* **Consequences:** (1) every EdgeDCNet model should be deployed in this form (the QAT model 43 needs a QAT run on the
  deploy version of 40, because its input MUL scale is not exactly 1/255); (2) the latency table for pruning has to be
  re-measured on the deploy base: the savings of narrowing b9 partly came from the REDUCE_MAX over its channels
  (b9 128 → 64 saved 2.27 ms, of which ~1.9 ms was REDUCE_MAX), so with a MaxPool head they shrink.

### Latency table on the deployment base (2026-12-23, `latency_sweep.py --deploy`, firmware vww_bench 5, ESP-NN)

The 51 untrained variants again, in deployment form (input Rescaling folded, MaxPool head). Raw data:
`results/latency_sweep/latency_espnn_deploy.csv`, profiles `profile_*_deploy_espnn.json`. **Method validated again:**
untrained `base` 29.329 ms vs the trained 40-deploy 29.34 ms; `ref_09` 13.469 ms vs the trained 09-deploy 13.48 ms.

* Every variant is ~13.5 ms faster than in the plain table (the removed MUL + REDUCE_MAX); the per-unit savings are
  unchanged except **b9: halving it now saves 0.37 ms (plain table 2.27 ms)** – most of that saving was the REDUCE_MAX
  over its channels. The penalty for widths that are not multiples of 8 is the same (+6 to +34 ms).
* **Saved ms on the deployment base (29.33 ms):**

| Change | Saved | Result |
|---|---:|---:|
| halve b2 / b3 / b4 / b5 / b6 / b7 / b8 / b9 (multiple of 8) | 0.22 / 0.95 / 1.46 / 0.90 / 0.87 / 0.60 / 0.72 / 0.37 ms | – |
| halve every prunable unit (`all_half8`, 2.32 M MAC) | **5.67 ms (−19 %)** | 23.66 ms |
| halve b4…b9 (`late_half8`) | 4.58 ms | 24.75 ms |
| remove b1 / b3 (48×48) | **5.42 / 5.46 ms** | 23.91 / 23.87 ms |
| remove b5 / b7 / b9 | 2.83 / 1.59 / 1.16 ms | 26.50 / 27.74 / 28.17 ms |

* **Profile of the deployment base (29.36 ms):** the 48×48 part – stem 1.74, b1 dw 4.05 + pw 1.41, b2 dw 4.05 + pw 2.72,
  b3 dw 3.18 + pw 2.33 ms – is **19.5 ms, two thirds of the latency**; 24×24 4.9 ms, 12×12 2.7 ms, 6×6 1.9 ms, PAD 0.4,
  head 0.02. The 8-channel depthwise layers (b1, b2: 4.05 ms each) are slower than the 16-channel one (b3: 3.18 ms).
* **Consequence for pruning:** on this device one 48×48 block removed (depth pruning) saves as much as halving every
  channel of the network; channel pruning alone can bring the model at most to ~23.7 ms, and only by halving all layers.
  The candidates for the latency goal are therefore block removal of the stride-1 blocks (b1, b3 first) and channel
  pruning of b3–b8, with this table as the cost; the stem and b1 widths cannot be pruned (8 = smallest fast width).

### Block-removal check without training on the val split (2026-12-23, model 40, before any depth-pruning run)

Each stride-1 block (b1, b3, b5, b7, b9 – equal input and output width, so removable) of the float model 40 replaced by
the identity, no training; val split (11,523 images). Two versions: as is, and with the BatchNorm statistics of the
remaining layers re-estimated layer by layer on 8,192 random training images. Script `scripts/block_identity_check.py`
(written for the scratchpad), output `results/block_identity/model40_val.json`. Full model 40 on val: 0.8703 (= the
training notebook), CE 0.307.

| Removed block | Saves (deploy, ms) | Val acc as is | Recall / spec. | Val acc, BN re-estimated | Recall / spec. | Val CE (BN re-est.) |
|---|---:|---:|---|---:|---|---:|
| – (model 40) | – | 0.8703 | 0.832 / 0.905 | – | – | 0.307 |
| b1 (48×48, 8 ch.) | 5.42 | 0.4945 | 0.764 / 0.246 | **0.6528** | 0.599 / 0.702 | 0.777 |
| b3 (48×48, 16 ch.) | 5.46 | 0.5207 | 0.000 / 1.000 | 0.5466 | 0.399 / 0.683 | 0.981 |
| b5 (24×24, 32 ch.) | 2.83 | 0.5207 | 0.000 / 1.000 | 0.5322 | 0.450 / 0.608 | 1.073 |
| b7 (12×12, 64 ch.) | 1.59 | 0.5141 | 0.020 / 0.969 | 0.5022 | 0.293 / 0.695 | 1.074 |
| b9 (6×6, 128 ch.) | 1.16 | 0.4975 | 0.714 / 0.298 | 0.4942 | 0.753 / 0.256 | 0.890 |

**Analysis.** Removing any single block without training destroys the network: as is, every variant falls to chance
level (0.49–0.52, often predicting one class for everything). Re-estimating the BatchNorm statistics helps only for b1
(0.653) and a little for b3 (0.547); b5–b9 stay at chance. This is the expected behaviour of a plain (non-residual)
chain: every block is the only path from its input to the next block, so the identity hands the next layer a feature
space it was never trained on – unlike residual networks, where deleting a block barely changes the output (Veit et al.
2016). Two consequences for the pruning plan: (1) **depth pruning of this network is never "free"** – every removed
block needs a real fine-tuning run, which is closer to retraining a smaller architecture from a good start; the
control "the same reduced architecture trained from scratch / from a FitNets start" therefore becomes important for
depth pruning; (2) as a ranking signal the check points to **b1 as the least damaging removal** (the only one where most
of the function survives a BN re-estimation), and b1 is also the cheapest-to-lose block in latency terms per accuracy
(5.42 ms, 18 % of the deploy latency). Caveat: zero-shot damage does not necessarily predict accuracy after
fine-tuning; it is only an ordering hint, chosen on val.

### Depth pruning 1: model 40 without block b1, CE fine-tuning (notebook 48, 2026-12-23)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_ce_96_seed25`. The trained float model 40 with block
b1 (48×48, 8 channels; 7 layers) removed (`models.remove_blocks`); all other layers keep the weights of 40. Fine-tuned
with the training recipe of 40: CE on the 32 stored views (α = 0), Adam 1e-3, LR plateau (×0.5 after 8, min 1e-5),
early stopping on val CE (patience 20), dropout 0.1, seed 25, deterministic; trained in the original form (Rescaling +
GMP), the deployment form is made at conversion. 39,746 Keras / **37,202 deployed parameters** (40: 37,354); expected
deploy latency ~23.9 ms (latency table: −5.42 ms from 29.33). 60 epochs (best 40, LR 2.5e-4; reductions after 21, 31,
48, 56), 46 s/epoch, 46 min. Selection between pruning steps is made on val; the test numbers below are the ones the
training notebook writes for every run.

| | Val acc | Test acc | Recall (test) | Spec. (test) | ROC AUC (test) | ECE (test) |
|---|---:|---:|---:|---:|---:|---:|
| 40 (full) | 0.8703 | 0.8657 | 0.824 | 0.903 | 0.933 | 0.019 |
| 40 without b1, before fine-tuning | 0.4945 | – | – | – | – | – |
| **48 = 40 without b1, fine-tuned** | **0.8588** | **0.8540** | 0.807 | 0.896 | 0.927 | 0.025 |
| 46 (recipe of 40, seed 26) | 0.8668 | 0.8584 | 0.814 | 0.898 | 0.933 | 0.021 |
| 35 (full architecture, CE from a random start) | 0.8486 | 0.8399 | 0.801 | 0.875 | 0.918 | 0.016 |
| 28 (full architecture, Hinton KD) | 0.8630 | 0.8563 | 0.839 | 0.872 | 0.932 | 0.053 |

McNemar (exact, test; "48 right only / other right only"): 40 348 / 443 (−1.18 pp, p = 8·10⁻⁴); 46 440 / 476
(−0.45 pp, p = 0.25); 38 433 / 494 (−0.76 pp, p = 0.049); 28 448 / 467 (−0.24 pp, p = 0.55); 35 594 / 481 (+1.40 pp,
p = 6·10⁻⁴); 27 577 / 447 (+1.61 pp, p = 5·10⁻⁵); 12b +2.44 pp (p = 8·10⁻⁹); 09 +3.70 pp.

Test accuracy by group:

| Group | n | 48 | 40 | 46 | 35 | 28 |
|---|---:|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.557 | 0.579 | 0.529 | 0.553 | 0.596 |
| person, 2–10 % | 1,465 | 0.805 | 0.818 | 0.825 | 0.810 | 0.848 |
| person, > 10 % | 1,751 | 0.892 | 0.911 | 0.901 | 0.875 | 0.913 |
| no person, tiny person | 501 | 0.834 | 0.842 | 0.836 | 0.776 | 0.743 |
| no person, clean | 3,758 | 0.904 | 0.911 | 0.906 | 0.888 | 0.889 |

Val accuracy at equal epochs (48 / 40 / 35): epoch 1 0.745 / 0.657 / 0.600, epoch 10 0.837 / 0.775 / 0.752, epoch 20
0.816 / 0.824 / 0.795, epoch 40 0.859 / 0.864 / 0.816, epoch 60 0.859 / 0.868 / 0.833.

**Analysis.**

* **Fine-tuning recovers almost all of the damage, but not all of it.** Without b1 the network is at chance (val
  0.494); fine-tuning brings it to 0.8588, i.e. 97 % of the way back to 40 (0.8703). The remaining loss is −1.15 pp on
  val and −1.18 pp on test, and on test it is significant against 40 (p = 8·10⁻⁴). Against the second seed of the same
  recipe (46) it is −0.45 pp and inside one-seed noise (p = 0.25), so the true cost of removing b1 is somewhere between
  ~0.5 and ~1.2 pp – the seed spread of 40/46 (0.73 pp on test) is as large as the effect.
* **The loss is spread evenly, no group collapses.** Every group drops by 0.7–2.2 pp against 40 (large persons −1.9,
  tiny persons −2.2, clean no-person −0.7); the false-alarm advantage of the FitNets students over the KD students
  stays (clean no-person 0.904, no person with a tiny person 0.834 – 28: 0.889 / 0.743).
* **The fit is the same, the generalization a little worse.** Train accuracy at the best epoch is 0.882 (40: 0.884),
  the train−val gap 2.3 pp (40: 1.4 pp). The removed block costs held-out accuracy more than training fit; one seed,
  so this is an observation, not a result.
* **The pruned network starts from a good point and converges fast.** Val 0.837 after 10 epochs (40 at the same epoch:
  0.775, 35: 0.752), flat val loss from epoch ~35, early stop at 60 – the run
  looks converged under this recipe.
* **The pruned, smaller network is still better than the full network trained from a random start.** 48 beats 35
  (the full 37,354-parameter architecture, same loss and views, random start) by +1.40 pp (p = 6·10⁻⁴) and 27 by
  +1.61 pp, and equals 28 (full architecture + Hinton KD, p = 0.55). This fits the trainability highlight: the weights
  inherited from the FitNets-started 40 are worth more than the removed block.
* **Trade-off.** −1.15 pp val for an expected −5.4 ms (29.3 → ~23.9 ms deploy, −18 %), about 0.2 pp per ms. In float
  the model is at the level of 28 (0.854 vs 0.856), whose graph has the shape of 40 (~29.3 ms in deployment form).
* **Open questions (in planned order):** (1) INT8 + board, to confirm the latency and the PTQ loss (the FitNets models
  were the most sensitive to PTQ, 40 lost 1.1 pp); QAT afterwards as for 47; (2) KD fine-tuning instead of CE (teacher
  = the unpruned 40, or MobileNetV2 160), the usual way to recover pruning loss; (3) the control "the same reduced
  architecture (no b1) trained with the 39 → 40 recipe" – only it separates "pruning from 40" from "a smaller
  architecture with a FitNets start"; (4) the next cut (b3, or channel pruning of b3–b8).

**INT8 (PTQ, deployment form) on the PC and the board (2026-12-23).** `convert_tflite.py --formats int8 --deploy`
(fixed calibration set); 82,536 B. PC = board: the same decisions on all 8,059 images (8,055 identical outputs, max
1 LSB). **Board (ESP-NN, vww_bench 5): 23.91 ms** (bench, 50 Invokes; 24.36 ms per image), arena **102,748 B** in
internal SRAM, model 82,536 B. Profile: depthwise 11.56 ms, CONV 11.95, PAD 0.41, MAX_POOL 0.01, FC 0.01 → 23.94 ms.

| | Float test | INT8 test (PC = board) | INT8 − float | Logit-gap shift | Latency (deploy) |
|---|---:|---:|---|---:|---:|
| 40 deploy (PTQ) | 0.8657 | 0.8548 | −1.09 pp | −0.35 | 29.34 ms |
| 47 (40 deploy + QAT) | 0.8657 | 0.8636 | −0.21 pp | −0.07 | 29.28 ms |
| **48 (40 without b1, PTQ)** | 0.8540 | **0.8465** | −0.75 pp (178 / 118, p = 6·10⁻⁴) | −0.31 | **23.91 ms** |

48 INT8 against other INT8 models (McNemar, test): 40 deploy PTQ −0.83 pp (409 / 476, p = 0.026), 47 −1.71 pp
(p = 1·10⁻⁶), 28 −0.92 pp (p = 0.019), 38 −1.36 pp (p = 4·10⁻⁴). By group (INT8): person < 2 % 0.502, 2–10 % 0.765,
> 10 % 0.865, no person with a tiny person 0.870, clean no person 0.920 (recall 0.807 → 0.770, specificity 0.896 →
0.915; 258 of the 296 flips are person → no person; 46 ties).

**Analysis.**

* **The latency table predicted the pruned model exactly:** 23.91 ms measured against 29.33 − 5.42 = 23.91 ms
  predicted from the untrained variants; arena and model size practically unchanged (the largest activations are the
  48×48 maps of the remaining blocks). Removing b1 = **−18.3 % latency** for −1.15 pp val in float.
* **PTQ costs the pruned model 0.75 pp, by the same mechanism as for 40:** a shift of the logit gap towards "no
  person" (−0.31; 40: −0.35) plus rounding noise (logit correlation 0.994), recall −3.7 pp. As for 40, QAT is the
  expected fix (43/47 removed the shift: −0.07); the pruned model is not deployable as a PTQ model at this accuracy.
* **On the board the PTQ comparison is −0.83 pp at −18 % latency against 40 deploy PTQ;** the fair comparison for the
  final pruned model is with 47 (QAT), i.e. after QAT of the best fine-tuned variant (48, 49 or 51 – chosen on val).

### Depth pruning 1 with KD fine-tuning from MobileNetV2 160 (notebook 49, 2026-12-23)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed25`. Exactly notebook 48 (40
without b1, the same start, views, optimizer, seed), only the loss is the Hinton KD recipe of 28 (T 4, α 0.9, teacher
MobileNetV2 160; early stopping and LR plateau on the val KD loss). 115 epochs (best 95, LR 3.1e-5; reductions after
40, 53, 66, 83, 91, 103, 111), 46 s/epoch, 89 min. 37,202 deployed parameters, the graph of 48 (board: 23.91 ms).

| | Val acc | Test acc | Recall (test) | Spec. (test) | ROC AUC (test) | ECE (test) |
|---|---:|---:|---:|---:|---:|---:|
| **49 = 40 without b1, KD fine-tuning** | **0.8739** | **0.8633** | 0.847 | 0.877 | 0.937 | 0.049 |
| 48 = 40 without b1, CE fine-tuning | 0.8588 | 0.8540 | 0.807 | 0.896 | 0.927 | 0.025 |
| 40 (full, FitNets 1×1 start, CE) | 0.8703 | 0.8657 | 0.824 | 0.903 | 0.933 | 0.019 |
| 46 (recipe of 40, seed 26) | 0.8668 | 0.8584 | 0.814 | 0.898 | 0.933 | 0.021 |
| 37 (full, FitNets 3×3 start, KD) | 0.8698 | 0.8620 | 0.841 | 0.881 | 0.937 | 0.050 |
| 28 (full, random start, KD) | 0.8630 | 0.8563 | 0.839 | 0.872 | 0.932 | 0.053 |

McNemar (exact, test; "49 right only / other right only"): 48 399 / 324 (+0.93 pp, p = 0.006); 40 395 / 415 (−0.25 pp,
p = 0.50); 46 455 / 416 (+0.48 pp, p = 0.20); 37 411 / 401 (+0.12 pp, p = 0.75); 28 442 / 386 (+0.69 pp, p = 0.056);
35 617 / 429 (+2.33 pp, p = 7·10⁻⁹).

| Group (test accuracy) | n | 49 | 48 | 40 | 37 | 28 |
|---|---:|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.601 | 0.557 | 0.579 | 0.591 | 0.596 |
| person, 2–10 % | 1,465 | 0.848 | 0.805 | 0.818 | 0.841 | 0.848 |
| person, > 10 % | 1,751 | 0.929 | 0.892 | 0.911 | 0.924 | 0.913 |
| no person, tiny person | 501 | 0.766 | 0.834 | 0.842 | 0.772 | 0.743 |
| no person, clean | 3,758 | 0.892 | 0.904 | 0.911 | 0.895 | 0.889 |

**Analysis.**

* **With KD fine-tuning the pruned network is at the level of the unpruned 40:** val +0.36 pp, test −0.25 pp
  (p = 0.50), with one block less (−18 % latency). KD instead of CE is worth +1.51 pp on val and +0.93 pp on test
  (p = 0.006) from the identical pruned start. Highest val accuracy of all EdgeDCNet students so far.
* **This does not show that block b1 is useless.** 40 itself was never trained with KD, so 49 vs 40 changes two things.
  The closest full-size model with the same ingredients (FitNets start + KD) is 37: 49 is equal to it (+0.12 pp,
  p = 0.75; val +0.41 pp), which supports "no measurable cost of removing b1" – with the caveats that 37 used the 3×3
  regressor and that 49 had an additional training round (40 was already trained, then 115 more epochs).
* **KD helps here although it did not help the FitNets start of the full network (37 = 38).** One possible reading is
  that the teacher signal matters when the network has to be repaired after a cut; untested, one seed.
* **The operating point moves towards "person".** Against 40: 87 fewer missed persons (580 vs 667) but 107 more false
  alarms (522 vs 415). All person groups improve (+2 to +3 pp); no person with a tiny person falls from 0.842 to 0.766,
  clean no person from 0.911 to 0.892 – the known side effect of the Hinton KD in this project. ROC AUC is slightly
  higher (0.937 vs 0.933), so the ranking is not worse, only the threshold sits elsewhere.
* **Over-confident like every KD student** (ECE 0.049 vs 0.025 for 48).
* **Next:** 51 (teacher = the unpruned 40), then QAT of the best of 48 / 49 / 51 on val, and only then the comparison
  with 47 on the board.

### Depth pruning 1 with KD fine-tuning from the unpruned model 40 (notebook 51, 2026-12-23)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd40_T4_a09_vkd_96_seed25`. Exactly notebook 49, only
the teacher is the unpruned model 40 (soft labels of notebook 50) instead of MobileNetV2 160. 131 epochs (best 111, LR
3.1e-5; reductions after 29, 46, 82, 100, 109, 119, 127), 45 s/epoch, 99 min. Same graph as 48 and 49 (23.91 ms).

| | Fine-tuning loss | Val acc | Test acc | Recall (test) | Spec. (test) | ROC AUC (test) | ECE (test) |
|---|---|---:|---:|---:|---:|---:|---:|
| 49 (without b1) | KD, MobileNetV2 160 | **0.8739** | **0.8633** | 0.847 | 0.877 | 0.937 | 0.049 |
| **51 (without b1)** | KD, unpruned 40 | 0.8672 | 0.8597 | 0.818 | 0.896 | 0.932 | 0.021 |
| 48 (without b1) | CE | 0.8588 | 0.8540 | 0.807 | 0.896 | 0.927 | 0.025 |
| 40 (full) | – | 0.8703 | 0.8657 | 0.824 | 0.903 | 0.933 | 0.019 |

McNemar (exact, test; "51 right only / other right only"): 49 357 / 386 (−0.36 pp, p = 0.30); 48 379 / 333 (+0.57 pp,
p = 0.09); 40 235 / 284 (−0.61 pp, p = 0.035); 46 400 / 390 (+0.12 pp, p = 0.75); 35 597 / 438 (+1.97 pp, p = 9·10⁻⁷).

| Group (test accuracy) | n | 51 | 49 | 48 | 40 |
|---|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.567 | 0.601 | 0.557 | 0.579 |
| person, 2–10 % | 1,465 | 0.807 | 0.848 | 0.805 | 0.818 |
| person, > 10 % | 1,751 | 0.912 | 0.929 | 0.892 | 0.911 |
| no person, tiny person | 501 | 0.804 | 0.766 | 0.834 | 0.842 |
| no person, clean | 3,758 | 0.909 | 0.892 | 0.904 | 0.911 |

**Analysis.**

* **Order on val: 49 (0.8739) > 51 (0.8672) > 48 (0.8588); the test order is the same.** Following the protocol
  (choice on val), 49 goes on to QAT. On the test set 49 and 51 are not distinguishable (p = 0.30), one seed each.
* **The student ends up as a slightly weaker copy of its teacher.** 51 makes the same decision as 40 on 93.6 % of the
  test images (49: 89.9 %, 48: 90.2 %) and stays 0.61 pp below it (p = 0.035; val −0.31 pp). It recovers about half of what CE
  fine-tuning lost against 40 (test −1.18 → −0.61 pp), but does not pass its teacher; 49, taught by the stronger
  MobileNetV2 160, reaches the level of 40.
* **The teacher determines the kind of errors.** 51 keeps the profile of 40: 441 false alarms (40: 415, 49: 522) and
  690 missed persons (40: 667, 49: 580). Clean images without a person stay at 0.909 (40: 0.911, 49: 0.892). The extra
  false alarms of the Hinton KD in this project therefore look inherited from MobileNetV2 160, not caused by the
  distillation loss itself (one run per teacher).
* **Good calibration** (ECE 0.021 vs 0.049 for 49), because the logits of 40 are much softer than those of
  MobileNetV2 160 (notebook 50). The over-confidence of the earlier KD students also comes from the teacher.
* **49 vs 51 is only partly a precision / recall choice.** At the default threshold it looks like one (precision 0.861
  vs 0.876, recall 0.847 vs 0.818). But with the threshold of 49 moved until it gives the same 441 false alarms as 51,
  49 misses 621 persons and 51 misses 690; the other way round, at 522 false alarms, 580 vs 614. 49 is ahead at both
  operating points (ROC AUC 0.937 vs 0.932). Descriptive only: these thresholds were read from the test outputs; a
  threshold for use must be chosen on val.
* **Next:** QAT of 49 in the deployment form (recipe of notebook 47 with the KD loss of 49), INT8 on PC and board,
  comparison with 47.

### QAT of the pruned model 49 in the deployment form (notebook 52, 2026-12-23; board 2026-12-24) – the new main model on the board

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed25`: recipe of 47 with
the KD loss of 49. 20 epochs (best 10, LR 2.5e-5), 16 min; deployment form vs 49 on val: max |Δ logit| 1.5·10⁻⁵. INT8
`.tflite` 88,440 B, no float tensors, no MUL / REDUCE_MAX; QAT Keras vs INT8 99.2 % equal decisions on the calibration
images. The table below is the **QAT Keras model** (fake quantization); the INT8 file follows after the analysis.

| | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **52 = 49 + QAT (QAT Keras)** | 0.8709 | 0.8671 | 0.863 | 0.854 | 0.879 | 0.938 | 0.044 |
| 49 (float) | 0.8739 | 0.8633 | 0.861 | 0.847 | 0.877 | 0.937 | 0.049 |
| 47 = 40 + QAT (QAT Keras) | 0.8671 | 0.8647 | 0.882 | 0.823 | 0.902 | 0.932 | – |

McNemar (test): 49 130 / 99 (+0.38 pp, p = 0.047); 47 421 / 402 (+0.24 pp, p = 0.53); 40 404 / 393 (+0.14 pp, p = 0.72).

**Analysis.** Simulated INT8 costs the pruned model nothing measurable: test +0.38 pp, val −0.30 pp against 49 – opposite
signs, so this is noise and not a gain. No shift towards "no person" (mean logit gap 1.45 vs 1.40; the PTQ of 48 shifted
it by −0.31). At the level of the unpruned 47 with one block less.

**INT8 file (2026-12-24).** PC 0.8686; ESP32-S3 (ESP-NN, vww_bench 5) identical decisions on all 8,059 images (outputs
identical on 8,049, max 1 LSB). **Latency 23.92 ms** (bench, 50 Invokes; 24.45 ms per image), arena 102,796 B in internal
SRAM, model 88,440 B.

| INT8 on the board | Test acc | Recall | Spec. | Missed persons | False alarms | Latency |
|---|---:|---:|---:|---:|---:|---:|
| **52 (without b1, KD, QAT)** | **0.8686** | 0.856 | 0.880 | 548 | 511 | **23.92 ms** |
| 47 (full 40, QAT) | 0.8636 | 0.821 | 0.902 | 680 | 419 | 29.28 ms |
| 48 (without b1, CE, PTQ) | 0.8465 | 0.770 | 0.915 | 873 | 364 | 23.91 ms |

McNemar (test, 52 INT8 against): 47 INT8 442 / 402 (+0.50 pp, p = 0.18); 43 INT8 444 / 409 (+0.43, p = 0.24); 28 INT8
485 / 381 (+1.29, p = 5·10⁻⁴); 48 INT8 523 / 345 (+2.21, p = 2·10⁻⁹); float 40 421 / 398 (+0.29, p = 0.44); float 49
138 / 95 (+0.53, p = 0.006); its own QAT Keras model 43 / 31 (+0.15, p = 0.20); assistant 16 (float) 559 / 461 (+1.22,
p = 0.002); assistant 18 (float) 374 / 459 (−1.05, p = 0.004).

| Group (test accuracy) | n | 52 INT8 | 49 float | 47 INT8 |
|---|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.615 | 0.601 | 0.592 |
| person, 2–10 % | 1,465 | 0.859 | 0.848 | 0.820 |
| person, > 10 % | 1,751 | 0.934 | 0.929 | 0.898 |
| no person, tiny person | 501 | 0.768 | 0.766 | 0.830 |
| no person, clean | 3,758 | 0.895 | 0.892 | 0.911 |

* **52 replaces 47 as the main model:** 18 % less latency (−5.36 ms) with no measurable loss of accuracy (+0.50 pp,
  p = 0.18: read this as "equal", not "better"). Same arena and flash.
* **The latency table was right again:** 23.92 ms measured, 23.91 ms predicted from an untrained network.
* **Different error profile from 47:** 132 fewer missed persons, 92 more false alarms, as 49 against 40 (inherited from
  the MobileNetV2 teacher in the KD fine-tuning).
* **The +0.53 pp over its own float model 49 is not a gain to claim,** although p = 0.006: on val the QAT model is 0.30 pp
  *below* 49, and the test split has been read for many configurations. The safe statement is that INT8 costs nothing here.
* **Caveats:** one seed and one non-deterministic QAT run. 47 had no KD, so the pair 52 / 47 changes pruning and the KD
  fine-tuning together; it compares two deployable models, not the effect of pruning alone.

### QAT of the main model with a second seed (notebook 61 = 52 with seed 26, 2026-12-26)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed26`: base 60 (float),
recipe of 52. 40 epochs (best 30, LR 1.25e-5), 33 min; deployment form vs 60 on val: max |Δ logit| 1.2·10⁻⁵. INT8
`.tflite` 88,440 B (as 52), no float tensors, no MUL / REDUCE_MAX; QAT Keras vs INT8 98.9 % equal decisions on the
calibration images. Numbers below are the **QAT Keras model** (fake quantization); the INT8 file follows after the analysis.

| | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **61 = 60 + QAT (QAT Keras, seed 26)** | 0.8714 | 0.8635 | 0.863 | 0.844 | 0.880 | 0.938 | 0.047 |
| 60 (float, seed 26) | 0.8648 | 0.8603 | 0.849 | 0.857 | 0.864 | 0.938 | 0.057 |
| 52 = 49 + QAT (QAT Keras, seed 25) | 0.8709 | 0.8671 | 0.863 | 0.854 | 0.879 | 0.938 | 0.044 |
| **mean ± std of 52 and 61 (QAT Keras)** | **0.8711 ± 0.0004** | **0.8653 ± 0.0025** | | | | | |

McNemar (test; "61 right only / other right only"): 60 201 / 175 (+0.32 pp, p = 0.20); 52 369 / 398 (−0.36 pp,
p = 0.31); 47 QAT Keras 437 / 447 (−0.12 pp, p = 0.76); 46 430 / 389 (+0.51 pp, p = 0.16); 40 405 / 423 (−0.22 pp,
p = 0.56).

| Group (test accuracy) | n | 61 | 60 | 52 (QAT Keras) |
|---|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.599 | 0.613 | 0.613 |
| person, 2–10 % | 1,465 | 0.851 | 0.868 | 0.859 |
| person, > 10 % | 1,751 | 0.921 | 0.928 | 0.930 |
| no person, tiny person | 501 | 0.778 | 0.768 | 0.778 |
| no person, clean | 3,758 | 0.894 | 0.876 | 0.892 |

**Analysis.**

* **The main model repeats with a second seed:** 61 is 0.36 pp below 52 on test (p = 0.31) and equal on val; both seeds
  are above 0.86. Quote the mean, not 52 alone.
* **QAT costs nothing measurable for this seed either:** +0.32 pp on test against its float model 60 (p = 0.20). On val it
  is +0.66 pp, for 52 it was −0.30 pp, so no gain is claimed.
* **QAT moved the operating point of 60 to that of 52:** the logit gap shifts by −0.27 towards "no person" (52: +0.05),
  false alarms 581 → 509, missed persons 545 → 591. The two QAT models end with almost the same profile
  (591 / 509 and 554 / 517), although their float models differ more.
* **The val loss stays noisy at the lowest learning rates** (0.67–0.71 between epochs at LR ≤ 1.25e-5), so the best epoch
  is partly a lucky one. The cause was not investigated.
* Caveats: two seeds give only a rough std; QAT is not deterministic.

**INT8 file on the PC (2026-12-26).** Test **0.8639** (precision 0.864, recall 0.845, specificity 0.881, ROC AUC 0.938; 590
missed persons, 507 false alarms); 99.1 % the same decisions as the QAT Keras model (39 / 36, +0.04 pp, p = 0.82).
McNemar against the INT8 files: 52 369 / 407 (−0.47 pp, p = 0.18); 47 441 / 439 (+0.02 pp, p = 0.97); 54 469 / 396
(+0.91 pp, p = 0.014); 28 464 / 398 (+0.82 pp, p = 0.027). **The main model in INT8, two seeds: 0.8662 ± 0.0033.** The mean
is at the level of the full network 47 (0.8636, one seed), so "equal accuracy, −18 % latency" is the statement both seeds
support. Same graph as 52, so its board latency applies (23.92 ms).

### Depth pruning 2: block b3 removed from model 49, KD fine-tuning (notebook 53, 2026-12-23)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_96_seed25`: 49 without b3 (iterative:
b1, then b3), recipe of 49. 36,770 deployed parameters, 4.05 M MACs (49: 4.97 M); expected deployment latency ~18.5 ms
(29.33 − 5.42 − 5.46). Val 0.5207 before fine-tuning. 100 epochs (best 80, LR 3.1e-5; reductions after 19, 34, 47, 62, 79,
88, 96), 36 s/epoch, 60 min.

| | Expected / measured latency | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40 (full) | 29.3 ms | 0.8703 | 0.8657 | 0.883 | 0.824 | 0.903 | 0.933 |
| 49 (without b1) | 23.9 ms | 0.8739 | 0.8633 | 0.861 | 0.847 | 0.877 | 0.937 |
| **53 (without b1, b3)** | ~18.5 ms | 0.8583 | 0.8576 | 0.863 | 0.829 | 0.883 | 0.931 |
| 09 (blocks 2–3 at 24×24, CE) | 13.5 ms | 0.8206 | 0.8170 | 0.835 | 0.763 | 0.865 | 0.893 |

McNemar (test): 49 336 / 382 (−0.57 pp, p = 0.093); 40 398 / 464 (−0.82 pp, p = 0.027); 28 426 / 416 (+0.12 pp, p = 0.76);
12b (09 + KD) 634 / 408 (+2.80 pp, p = 3·10⁻¹²).

| Group (test accuracy) | n | 53 | 49 | 40 |
|---|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.580 | 0.601 | 0.579 |
| person, 2–10 % | 1,465 | 0.831 | 0.848 | 0.818 |
| person, > 10 % | 1,751 | 0.910 | 0.929 | 0.911 |
| no person, tiny person | 501 | 0.768 | 0.766 | 0.842 |
| no person, clean | 3,758 | 0.898 | 0.892 | 0.911 |

**Analysis.**

* **The first block whose removal has a visible price:** −1.56 pp on val against 49 (test −0.57 pp, p = 0.093). b1 had no
  measurable cost under the same recipe. This matches the check without training (b1 keeps part of the function, b3
  almost none).
* **The loss is in the fit:** training accuracy at the best epoch 0.870 vs 0.881 for 49, and the curve is flat over the
  last epochs, so longer training with this recipe is unlikely to close it.
* **Still above the 85 % goal** (test 0.8576) with an expected −37 % latency against 40, and equal to the full network
  trained with KD from a random start (28). It misses 70 more persons than 49 (650 vs 580); false alarms 498 vs 522.
* **A useful point between 09 and 49,** not a replacement for 49: 49 is the choice for accuracy, 53 for latency.
* One seed; 53 has had one more training round than 49.

### QAT of the pruned model 53 in the deployment form (notebook 54, 2026-12-24)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_deploy_qat_96_seed25`: recipe of 52
from the weights of 53. 19 epochs (best 9, LR 5e-5), 13 min; deployment form vs 53 on val: max |Δ logit| 1.2·10⁻⁵. INT8
`.tflite` 85,240 B, no float tensors, no MUL / REDUCE_MAX; QAT Keras vs INT8 99.1 % equal decisions on the calibration
images. The table is the **QAT Keras model** (fake quantization); the INT8 file follows after the analysis.

| | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **54 = 53 + QAT (QAT Keras)** | 0.8599 | 0.8547 | 0.857 | 0.830 | 0.877 | 0.930 | 0.055 |
| 53 (float) | 0.8583 | 0.8576 | 0.863 | 0.829 | 0.883 | 0.931 | – |
| 52 = 49 + QAT (QAT Keras) | 0.8709 | 0.8671 | 0.863 | 0.854 | 0.879 | 0.938 | 0.044 |

McNemar (test): 53 120 / 143 (−0.29 pp, p = 0.17); 52 QAT Keras 319 / 419 (−1.24 pp, p = 3·10⁻⁴); 47 QAT Keras 417 / 498
(−1.01 pp, p = 0.008); 28 float 433 / 446 (−0.16 pp, p = 0.69).

**Analysis.** QAT again costs nothing measurable (test −0.29 pp, val +0.16 pp against 53) and shifts nothing towards "no
person" (mean logit gap +0.07). Under the same treatment the second removed block costs 1.1 pp on val and 1.2 pp on test
against 52, now clearly outside McNemar noise, for an expected further −5.4 ms (~18.5 ms). The model stays at the 85 %
goal with little margin (0.8547 simulated; 95 % interval of a single test accuracy ±0.8 pp).

**INT8 file (2026-12-24).** PC 0.8548; ESP32-S3 (ESP-NN, vww_bench 5) identical decisions on all 8,059 images (outputs
identical on 8,049, max 1 LSB). **Latency 18.30 ms** (bench, 50 Invokes; 18.84 ms per image; predicted 18.45 ms from the
two separately measured block removals), arena 105,340 B in internal SRAM, model 85,240 B.

| INT8 on the board | Test acc | Recall | Spec. | Missed persons | False alarms | Latency |
|---|---:|---:|---:|---:|---:|---:|
| 47 (no block removed) | 0.8636 | 0.821 | 0.902 | 680 | 419 | 29.28 ms |
| 52 (without b1) | 0.8686 | 0.856 | 0.880 | 548 | 511 | 23.92 ms |
| **54 (without b1, b3)** | **0.8548** | 0.832 | 0.875 | 637 | 533 | **18.30 ms** |
| 09 deploy (PTQ) | 0.8147 | – | – | – | – | 13.48 ms |

McNemar (test, 54 INT8 against): 52 INT8 320 / 431 (−1.38 pp, p = 6·10⁻⁵); 47 INT8 433 / 504 (−0.88, p = 0.022); 28 INT8
450 / 457 (−0.09, p = 0.84); 48 INT8 527 / 460 (+0.83, p = 0.036); 12b INT8 660 / 432 (+2.83, p = 5·10⁻¹²); 09 INT8 782 / 459
(+4.01, p = 4·10⁻²⁰); float 53 115 / 137 (−0.27, p = 0.19); assistant 16 (float) 515 / 528 (−0.16, p = 0.71).

* **Same accuracy as 28 INT8 at 43 % of its latency** (18.30 vs 42.79 ms): deployment form −13.5 ms, two blocks −11 ms.
* **The price of the second block on the board is 1.38 pp for 5.62 ms** (~0.25 pp per ms); the first block cost nothing
  measurable for 5.36 ms. The loss is spread over persons of every size (89 more missed persons, 22 more false alarms than 52).
* **54 is the fast option at the 85 % goal, 52 stays the main model.** One seed: 0.8548 is only 0.5 pp above the goal, about
  the size of a seed difference, so another seed could land below 85 %. (2026-12-31: seeds 26–28 all stay above 85 % as QAT Keras
  models, and the price of the block over four seeds is 0.5–0.8 pp, see "Fast model with seeds 26, 27 and 28".)

### Channel pruning: pre-check of the method on model 49 (2026-12-24, before notebook 55, no training)

`src/pruning.py`; scores from the 1,500 calibration images (train split), one stored view each, KD loss of 49; accuracy on a
random subset of 2,000 val images (model 49: 0.871). Widths = channels of b2…b9.

| Target saving | Widths chosen | Predicted saving | Deployed params | Val subset, no training | Same, BN statistics re-estimated | Random channels, same widths |
|---:|---|---:|---:|---:|---:|---|
| – | 16-16-32-32-64-64-128-128 | 0 | 37,202 | 0.871 | – | – |
| 1.2 ms | 16-16-32-32-64-48-64-96 | 1.24 ms | 19,842 | **0.837** | 0.792 | – |
| 2.4 ms | 16-16-24-32-48-32-64-64 | 2.40 ms | 13,802 | 0.509 | 0.523 | 0.528, 0.527 |
| 3.6 ms | 16-16-16-32-48-32-64-64 | 3.60 ms | 13,330 | 0.548 | 0.501 | – |
| 4.8 ms | 16-16-16-16-32-32-64-64 | 4.92 ms | 11,186 | 0.472 | 0.481 | 0.528, 0.528 |

* **The saving is not proportional to the number of channels** (deployment latency table): b4 at 24 channels saves 0.26 ms,
  at 16 channels 1.46 ms; b6 and b7 at 56 channels are 0.10 and 0.02 ms *slower* than at 64. So only measured widths are
  candidates, and the best combination is found by an exact search instead of a channel-by-channel ranking.
* **The late blocks are the cheap ones for the criterion:** summed importance b8 4.3 and b9 0.4 against 75–317 for b2–b6. The
  first 1.2 ms take half of the parameters (b7, b8, b9) and leave 0.837 without any training.
* **A 2.4 ms cut in one go falls to chance,** as with random channels. Hence the two rounds of notebook 55 with a short
  fine-tuning in between.
* The scores of the two halves of the images rank the channels almost equally (rank correlation 0.90–0.98), but at 2.4 ms the
  halves choose different widths for b4 / b5; the notebook uses all ~103,700 training images.
* Checks: per-image score = γ·∂L/∂γ + β·∂L/∂β (max diff 5·10⁻⁶); the cut network equals the original with the same channels
  switched off (max |Δ logit| 1·10⁻⁶).

### Channel pruning 1: model 49 with −10 % latency, Taylor on BN, KD fine-tuning (notebook 55, 2026-12-24)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_96_seed25`: 49 (without b1) with
channels removed in two rounds (`src/pruning.py`; scores from all 103,705 training images, 44 s and 24 s), 5 epochs of
fine-tuning in between, then the full recipe of 49. Final widths b2…b9 16-16-24-24-48-48-64-64 (49: 16-16-32-32-64-64-128-128):
**15,106 deployed parameters (−59 %), 3.53 M MACs (−29 %), predicted latency 21.5 ms (−10 %; not measured yet).**
101 epochs (best 81, LR 6.3e-5; reductions after 20, 44, 56, 67, 89, 97), 43 s/epoch, 72 min.

| Round | Widths b2…b9 | Predicted saving | Val before fine-tuning | 5 random choices, same widths | Val after |
|---|---|---:|---:|---|---:|
| 1 | 16-16-32-32-64-48-64-96 | 1.24 ms | 0.8281 | 0.536–0.649 | 0.8589 (5 epochs) |
| 2 | 16-16-24-24-48-48-64-64 | 2.41 ms | 0.6983 | 0.521–0.542 | **0.8661** (full recipe) |

| | Latency (deployment, INT8) | Params | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 49 (without b1) | 23.9 ms | 37,202 | 0.8739 | 0.8633 | 0.861 | 0.847 | 0.877 | 0.937 | 0.049 |
| **55 (49 with fewer channels)** | ~21.5 ms (predicted) | 15,106 | 0.8661 | 0.8588 | 0.853 | 0.847 | 0.869 | 0.933 | 0.052 |
| 53 (without b1, b3) | 18.3 ms | 36,770 | 0.8583 | 0.8576 | 0.863 | 0.829 | 0.883 | 0.931 | – |

McNemar (test): 49 309 / 345 (−0.45 pp, p = 0.17); 53 409 / 399 (+0.12 pp, p = 0.75); 40 414 / 470 (−0.69 pp, p = 0.064);
48 462 / 423 (+0.48 pp, p = 0.20); 28 426 / 406 (+0.25 pp, p = 0.51).

| Group (test accuracy) | n | 55 | 49 | 53 | 40 |
|---|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.596 | 0.601 | 0.580 | 0.579 |
| person, 2–10 % | 1,465 | 0.857 | 0.848 | 0.831 | 0.818 |
| person, > 10 % | 1,751 | 0.922 | 0.929 | 0.910 | 0.911 |
| no person, tiny person | 501 | 0.752 | 0.766 | 0.768 | 0.842 |
| no person, clean | 3,758 | 0.885 | 0.892 | 0.898 | 0.911 |

**Analysis.**

* **59 % of the parameters go for 0.78 pp of val accuracy** (test −0.45 pp, p = 0.17), but they bring only ~10 % of the
  latency: 29 % fewer MACs are worth 2.4 ms, because most of the time is spent in the 48×48 blocks, whose channels stay.
* **Per millisecond, channel pruning is not better than removing a block.** Val cost 0.32 pp/ms here, 0.29 pp/ms for b3 (53);
  the val value on the line between 49 and 53 at 21.5 ms is 0.8670, model 55 has 0.8661. The two routes are equal within
  the noise of one seed; the bar set before the run (~0.867) was narrowly missed.
* **The loss is in the fit:** training accuracy at the best epoch ~0.868 vs 0.881 for 49, with a train–val gap close to
  zero. On test the missed persons are unchanged (582 vs 580); the false alarms grow (556 vs 522).
* **Taylor keeps the function much better than a random choice before training** (0.828 vs at most 0.649; 0.698 vs at most
  0.542), and both halves of the images choose the same widths. Whether the advantage survives the fine-tuning is not
  known from this run alone → notebook 56 (next section): in accuracy it does not.
* One seed; 55 has had one more training round than 49. INT8 and the board latency are not measured.

### Channel pruning 1, control: random channels with the widths of 55 (notebook 56, 2026-12-24)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chrandom10_kd_T4_a09_vkd_96_seed25`: 55 with one difference –
the kept channels are drawn at random (selection seed 25). Same base (49), same widths in both rounds, same schedule, hence the
same shape: 15,106 deployed parameters, 3.53 M MACs, predicted 21.5 ms (not measured). 79 epochs (best 59, LR 6.3e-5;
reductions after 21, 34, 44, 58, 67, 75), 42.5 s/epoch, 56 min.

| | Removed importance (Taylor), round 1 / 2 | Val before fine-tuning, round 1 / 2 | Val after 5 epochs (round 1) | Final val acc | Final val KD loss |
|---|---:|---:|---:|---:|---:|
| 55 (Taylor) | the smallest for these widths | 0.8281 / 0.6983 | 0.8589 | 0.8661 | 0.710 |
| **56 (random)** | 0.90 % / 11.4 % (Taylor choice, same widths: 0.18 % / 0.59 %) | 0.5776 / 0.5207 | 0.8452 | 0.8657 | 0.726 |

| | Test acc | Precision | Recall | Spec. | ROC AUC | ECE | Missed persons | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 55 (Taylor) | 0.8588 | 0.853 | 0.847 | 0.869 | 0.933 | 0.052 | 582 | 556 |
| **56 (random)** | 0.8593 | 0.862 | 0.835 | 0.881 | 0.930 | 0.049 | 628 | 506 |

McNemar (test): 55 342 / 338 (+0.05 pp, p = 0.91); 49 311 / 343 (−0.40 pp, p = 0.23); 53 397 / 383 (+0.17 pp, p = 0.64);
48 434 / 391 (+0.53 pp, p = 0.14); 40 397 / 449 (−0.65 pp, p = 0.080); 28 422 / 398 (+0.30 pp, p = 0.42).
ROC AUC on test, 55 − 56: +0.0029, paired bootstrap 95 % interval −0.0001 to +0.0061.

| Group (test accuracy) | n | 56 | 55 | 49 |
|---|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.587 | 0.596 | 0.601 |
| person, 2–10 % | 1,465 | 0.839 | 0.857 | 0.848 |
| person, > 10 % | 1,751 | 0.914 | 0.922 | 0.929 |
| no person, tiny person | 501 | 0.784 | 0.752 | 0.766 |
| no person, clean | 3,758 | 0.894 | 0.885 | 0.892 |

**Analysis.**

* **After the fine-tuning the choice of channels makes no measurable difference in accuracy:** val 0.8657 vs 0.8661, test
  0.8593 vs 0.8588 (p = 0.91), although before the fine-tuning the gap was 25 pp (round 1) and 18 pp (round 2), and still
  1.4 pp after the 5 epochs between the rounds. In line with Li et al. (CVPR 2022): random channel pruning is competitive.
* **A small advantage of Taylor cannot be excluded.** The threshold-free measures lean its way (val KD loss 0.710 vs 0.726,
  val AUC 0.941 vs 0.938, test AUC 0.933 vs 0.930), but the interval of the AUC difference still touches zero. The shift
  from missed persons to false alarms between the two models is mostly the operating point.
* **What is not tested: the layer widths.** They come from the Taylor search with the measured latency in both runs. The
  result says "which channels inside a layer does not matter here", not "the criterion as a whole is useless".
* The fine-tuning is long and starts at LR 1e-3, close to a new training from a good start; with a short fine-tuning at a
  small LR the criterion could matter more.
* One random draw, one seed: differences below ~0.7 pp cannot be resolved.

### QAT of the channel-pruned model 55 in the deployment form (notebook 57, 2026-12-25)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_deploy_qat_96_seed25`: recipe of
52 / 54 from the weights of 55. 19 epochs (best 9, LR 5e-5; reductions after 7, 13, 17), 14 min; deployment form vs 55 on val:
max |Δ logit| 1.2·10⁻⁵. INT8 `.tflite` 60,272 B (52: 88,440 B, −32 %), no float tensors, no MUL / REDUCE_MAX; QAT Keras vs
INT8 99.3 % equal decisions on the calibration images. The table is the **QAT Keras model** (fake quantization); the INT8 file
follows after the analysis.

| | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **57 = 55 + QAT (QAT Keras)** | 0.8674 | 0.8571 | 0.860 | 0.832 | 0.879 | 0.931 | 0.052 |
| 55 (float) | 0.8661 | 0.8588 | 0.853 | 0.847 | 0.869 | 0.933 | 0.052 |
| 52 = 49 + QAT (QAT Keras) | 0.8709 | 0.8671 | 0.863 | 0.854 | 0.879 | 0.938 | 0.044 |
| 54 = 53 + QAT (QAT Keras) | 0.8599 | 0.8547 | 0.857 | 0.830 | 0.877 | 0.930 | 0.055 |

McNemar (test): 55 128 / 142 (−0.17 pp, p = 0.43); 52 QAT Keras 299 / 380 (−1.01 pp, p = 0.002); 54 QAT Keras 420 / 401
(+0.24 pp, p = 0.53); 49 float 309 / 359 (−0.62 pp, p = 0.058); 28 float 426 / 420 (+0.07 pp, p = 0.86).

**Analysis.** QAT costs nothing measurable (test −0.17 pp, val +0.13 pp against 55); it moves the operating point slightly
towards "no person" (mean logit gap −0.16; 638 missed persons vs 582, 514 false alarms vs 556). After the same QAT the
channel pruning costs 0.35 pp on val and 1.0 pp on test against 52 (p = 0.002), for an expected −2.4 ms. The size of the cost
is uncertain, because val and test disagree and 52 was lucky on test (+0.38 pp over its own float model 49, val −0.30 pp). On
test 57 is not distinguishable from 54, which is expected to be ~3 ms faster; on val it is 0.75 pp better. The clear gain is
the size: the smallest `.tflite` of the stride-1 students. One seed.

**INT8 file (2026-12-25).** PC 0.8583 (QAT Keras +0.12 pp, 44 / 34, p = 0.31); ESP32-S3 (ESP-NN, vww_bench 5) identical
decisions on all 8,059 images (outputs identical on 8,045, max 1 LSB). **Latency 21.79 ms** (bench, 50 Invokes; 22.10 ms per
image; predicted 21.51 ms), arena 100,492 B in internal SRAM, model 60,272 B.

| INT8 on the board | Test acc | Recall | Spec. | Missed persons | False alarms | Latency | Arena | Model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 52 (without b1) | 0.8686 | 0.856 | 0.880 | 548 | 511 | 23.92 ms | 102,796 B | 88,440 B |
| **57 (without b1, fewer channels)** | **0.8583** | 0.833 | 0.881 | 636 | 506 | **21.79 ms** | 100,492 B | **60,272 B** |
| 54 (without b1, b3) | 0.8548 | 0.832 | 0.875 | 637 | 533 | 18.30 ms | 105,340 B | 85,240 B |

McNemar (test, 57 INT8 against): 52 INT8 298 / 381 (−1.03 pp, p = 0.002); 54 INT8 420 / 392 (+0.35, p = 0.34); 47 INT8
414 / 457 (−0.53, p = 0.16); 28 INT8 445 / 424 (+0.26, p = 0.50); 48 INT8 524 / 429 (+1.18, p = 0.002); float 55 135 / 139
(−0.05, p = 0.86).

* **59 % of the parameters and 29 % of the MACs bring only 2.1 ms (−9 %)** and 1.03 pp less test accuracy than 52. The loss
  is missed persons (88 more); the false alarms are unchanged.
* **The latency prediction is 0.28 ms too low** (21.51 vs 21.79 ms, 1.3 %). The savings of single layers do not add up
  exactly: for `all_half8` in the deployment table their sum is 6.09 ms, measured 5.67 ms. Good enough to choose widths.
* **As a latency measure 57 is dominated by 54:** the same accuracy within noise, but 3.5 ms slower. On test the channel
  pruning costs ~0.48 pp per ms, the removal of b3 ~0.25 pp per ms; on val (QAT Keras) the two are about equal (0.16 vs
  0.20 pp per ms), so the ranking is not certain. What only channel pruning gives is the flash size (−32 % `.tflite`).
* 52 stays the main model, 54 the fast option; 57 is the smallest of the ≥ 85 % models. (2026-12-31: over four seeds 0.8562 ± 0.0044 (INT8),
  one seed just below 85 %, see "Smallest model with seeds 26, 27 and 28".)

### Depth pruning 1, control: the network without b1 trained from the start (notebooks 58 and 59, 2026-12-25)

Question: does pruning from the trained 40 give a better network than training the same smaller network from the start?
Runs `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_nob1_fitnets1x1_hint_96_seed25` (58, FitNets stage 1, 1×1 regressor) and
`..._nob1_fitnets1x1_views_96_seed25` (59, stage 2, CE on the 32 stored views, no KD): the recipe 39 → 40 on the
architecture without block b1 (39,746 Keras / 37,202 deployed parameters, the graph of 48/49/52). The remaining layers
have the same initial weights as in 39/40 (full network built with seed 25, then b1 removed). "From the start" therefore
means a random start of stage 1, not a random start of the CE training.

* **58:** relative hint error on clean val images 0.318 (39: 0.314; 45, seed 26: 0.318), 94 epochs (best 74), 90 min.
* **59:** 93 epochs (best 73, LR 6.25e-5; reductions after 26, 40, 54, 70, 81, 89), 48 s/epoch, 74 min.

| | Training | Val acc | Test acc | Recall (test) | Spec. (test) | ROC AUC (test) | ECE (test) |
|---|---|---:|---:|---:|---:|---:|---:|
| **59 (never had b1)** | FitNets start, CE | **0.8670** | **0.8592** | 0.823 | 0.892 | 0.934 | 0.027 |
| 48 (40, b1 removed) | CE fine-tuning | 0.8588 | 0.8540 | 0.807 | 0.896 | 0.927 | 0.025 |
| 49 (40, b1 removed) | KD fine-tuning | 0.8739 | 0.8633 | 0.847 | 0.877 | 0.937 | 0.049 |
| 60 (= 49, seed 26) | KD fine-tuning | 0.8648 | 0.8603 | 0.857 | 0.864 | 0.938 | 0.057 |
| 40 (full network) | FitNets start, CE | 0.8703 | 0.8657 | 0.824 | 0.903 | 0.933 | 0.019 |

McNemar (exact, test; "59 right only / other right only"): 48 499 / 457 (+0.52 pp, p = 0.19); 49 433 / 466 (−0.41 pp,
p = 0.29); 40 420 / 473 (−0.66 pp, p = 0.08); 46 438 / 432 (+0.07 pp, p = 0.87); 28 469 / 446 (+0.29 pp, p = 0.47);
35 599 / 444 (+1.92 pp, p = 2·10⁻⁶).

| Group (test accuracy) | n | 59 | 48 | 49 | 60 | 40 | 46 |
|---|---:|---:|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.579 | 0.557 | 0.601 | 0.613 | 0.579 | 0.529 |
| person, 2–10 % | 1,465 | 0.829 | 0.805 | 0.848 | 0.868 | 0.818 | 0.825 |
| person, > 10 % | 1,751 | 0.899 | 0.892 | 0.929 | 0.928 | 0.911 | 0.901 |
| no person, tiny person | 501 | 0.798 | 0.834 | 0.766 | 0.768 | 0.842 | 0.836 |
| no person, clean | 3,758 | 0.904 | 0.904 | 0.892 | 0.876 | 0.911 | 0.906 |

**Analysis.**

* **Pruning from the trained network brings no advantage over training the smaller network from the start.** With the
  same loss (CE), 59 is at least as good as 48: val +0.81 pp, test +0.52 pp (p = 0.19), test ROC AUC +0.0070 (bootstrap
  over the test images, 95 % interval +0.0028 to +0.0114). The accuracy difference is inside one-seed noise, so the
  result is "not worse", not "better". It agrees with Liu et al. 2019 ("Rethinking the Value of Network Pruning"): the
  value is in the architecture that is found, not in the inherited weights.
* **What this does to the pruning result.** That b1 can be left out at almost no cost stands (59 vs 40: val −0.33 pp,
  test −0.66 pp, p = 0.08; equal to 46). The route "train the full network, cut, fine-tune" was not needed to get there.
  The latency table of untrained variants and the block-removal check pointed to b1; training 58 → 59 would do the rest.
* **The training cost is on the side of the small network:** 58 + 59 take 164 min; the chain 39 + 40 + 48 about 236 min.
* **b1 is not needed to copy the teacher's features:** the hint error without it equals that of the full network.
* **48 may have been stopped early:** its best epoch is 40 at LR 2.5e-4, that of 59 is 73 at LR 6.25e-5. At equal LR
  levels val accuracy is close (2.5e-4: 0.8631 vs 0.8625, maximum per level) and 59 gains afterwards, 48 does not.
* **Not a comparison with 49/52:** 49 also has the KD fine-tuning, a second training round. The matched control would be
  the KD fine-tuning of 49 started from 59. On test 59 is 0.41 pp below 49 and 0.11 pp below 60, both inside the noise.
* Limits: one seed of 59; the control holds for the removal of b1, not for b3 or for the channel pruning (55).

### Depth pruning 1 with KD fine-tuning, second seed (notebook 60 = 49 with seed 26, 2026-12-25)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed26`: start 46 (= 40 with seed 26,
val 0.8668), block b1 removed (val 0.523 before fine-tuning), recipe of 49. 74 epochs (best 54, LR 5e-4; reductions after
48, 62, 70), 47 s/epoch, 58 min. Numbers and groups in the two tables above.

McNemar (exact, test; "60 right only / other right only"): 49 407 / 431 (−0.30 pp, p = 0.43); 46 449 / 434 (+0.19 pp,
p = 0.64); 40 427 / 471 (−0.55 pp, p = 0.15); 59 463 / 454 (+0.11 pp, p = 0.79); 48 +0.63 pp (p = 0.11); 28 +0.40 pp
(p = 0.30); 30 +0.89 pp (p = 0.018); 35 +2.03 pp (p = 5·10⁻⁷).

| Seeds 25 and 26 | Val acc (mean ± std) | Test acc (mean ± std) |
|---|---:|---:|
| full network (40, 46) | 0.8685 ± 0.0025 | 0.8621 ± 0.0052 |
| without b1, KD fine-tuning (49, 60) | 0.8693 ± 0.0064 | 0.8618 ± 0.0021 |

**Analysis.**

* **The main result repeats with a second seed:** the network without b1 with KD fine-tuning is at the level of the full
  network it came from (seed 25: test −0.25 pp, seed 26: +0.19 pp; means 0.8618 vs 0.8621), for −18 % latency. The full
  network has no KD step, so this compares the two chains and is not the pure cost of the block.
* **The high val accuracy of 49 (0.8739) was a favourable run:** 60 is 0.91 pp lower on val, 0.30 pp on test. For the
  recipe the mean is quoted, not 49.
* **The KD profile repeats:** fewer missed persons (545; 46: 705), more false alarms (581; 46: 436), overconfident
  (ECE 0.057; 46: 0.021).
* **60 stopped earlier than 49** (74 vs 115 epochs): the val KD loss had its minimum right after the first LR reduction,
  while val accuracy was still at its maximum (0.869) in the last epochs. Part of the seed difference may come from this.

### Depth pruning 1, control for the KD fine-tuning: the never-pruned network fine-tuned with KD (notebook 62, 2026-12-26)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_nob1_fitnets1x1_views_kdft_T4_a09_vkd_96_seed25`. The fine-tuning of 49 (Hinton
KD from MobileNetV2 160, T 4, α 0.9, Adam 1e-3, LR plateau 8, early stopping 20 on the val KD loss, seed 25), started
from 59 – the network without b1 that was trained from the start and never cut – instead of from 40 with b1 cut out.
98 epochs (best 78, LR 6.25e-5), 77 min. Same network as 49: 37,202 deployed parameters, so the latency is that of 52.

| | Start | Val | Test | Missed persons | False alarms | AUC (test) | ECE (test) |
|---|---|---:|---:|---:|---:|---:|---:|
| **62** | 59 (never cut) | **0.8761** | **0.8682** | 576 | 486 | 0.9383 | 0.047 |
| 49 | 40 with b1 cut out | 0.8739 | 0.8633 | 580 | 522 | 0.9371 | 0.049 |
| 60 (49 with seed 26) | 46 with b1 cut out | 0.8648 | 0.8603 | 545 | 581 | 0.9378 | 0.057 |
| 59 (before this fine-tuning) | – | 0.8670 | 0.8592 | 674 | 461 | 0.9335 | 0.027 |
| 40 (full network, CE) | – | 0.8703 | 0.8657 | 667 | 415 | 0.9328 | 0.019 |

McNemar on the test split (images only 62 gets right / only the other): 49 +0.50 pp (435/395, p = 0.18); 60 +0.79 pp
(441/377, p = 0.028); 59 +0.91 pp (348/275, p = 0.004); 48 +1.43 pp (p = 2·10⁻⁴); 40 +0.25 pp (p = 0.51); 46 +0.98 pp
(p = 0.007); 28 +1.19 pp (p = 0.001).

| Accuracy by group | person < 2 % | 2–10 % | > 10 % | no person, tiny person | clean no person |
|---|---:|---:|---:|---:|---:|
| 62 | 0.603 | 0.848 | 0.931 | 0.784 | 0.899 |
| 49 | 0.601 | 0.848 | 0.929 | 0.766 | 0.892 |
| 59 | 0.579 | 0.829 | 0.899 | 0.798 | 0.904 |

**Analysis.** The cut brings nothing here either. With the same fine-tuning the never-cut network ends at least as high as
the pruned one: 62 is above 49 with the same seed on val (+0.22 pp) and on test (+0.50 pp, p = 0.18), and above 60. The
differences are of the size of the seed-to-seed spread (49 and 60 differ by 0.91 pp on val), so the statement is "not
worse", not "better". This is the second matched pair with that outcome, after 59 vs 48 (both CE). Together: the value of
the depth pruning is the architecture it pointed to, not the inherited weights. The training cost of the two chains is
similar: three trainings before QAT in both, 241 min (58, 59, 62) against 279 min (39, 40, 49).

The KD fine-tuning itself helps: +0.91 pp over 59 (p = 0.004; val +0.91 pp), mainly in persons (missed persons 674 → 576)
for a few more false alarms (461 → 486). From the cut network the same loss gave +0.93 pp over CE (49 vs 48, p = 0.006).
62 vs 59 also contains one more round of training; 49 vs 48 does not. This differs from 37 vs 38, where KD in place of CE in
stage 2 added nothing: there it replaced the CE training, here it follows it.

Consequence for the claim "b1 costs nothing": 49 and 60 had this KD fine-tuning and the full network (40, 46) did not, and
the fine-tuning is worth about 0.9 pp. The matched estimate of the price of b1 is therefore 59 vs 40 (val −0.33 pp, test
−0.66 pp, p = 0.08): small and not significant, but probably not zero. The full network with the KD fine-tuning was not run.

62 is the float model with the highest val and test accuracy among the EdgeDCNet runs, by margins inside the noise. The rule set before the run was that
52 stays the main model unless 62 is clearly better; it is not, so 52 stays, and the remaining seeds use its chain.

### Structured pruning: summary of the findings, and what was not run and why (2026-12-26)

**Findings.** Unless stated otherwise each stands on one seed.

1. **Block b1 can be left out at little or no cost** (−5.4 ms, −18 %). Mean of seeds 25–28: test 0.8616 without b1
   (49, 60, 69, 73) vs 0.8607 for the full network (40, 46, 68, 72). That pair also differs in the KD fine-tuning; the comparison without
   it is 59 vs 40 (same recipe, no KD, no cut): val −0.33 pp, test −0.66 pp (p = 0.08). Since the KD fine-tuning is worth
   about 0.9 pp (62 vs 59, 49 vs 48), this second comparison is the fairer price of b1: small, not significant. 40 was the
   best of four seeds; against the mean of the four full networks (val 0.8658, test 0.8607) 59 is +0.12 / −0.15 pp.
2. **Block b3 has a small price:** over four seeds (54 / 76 / 78 / 80 vs 52 / 61 / 70 / 74, QAT Keras) −0.53 pp on test (p = 0.16) and
   −0.84 pp on val (p = 0.013) for −5.62 ms. Seed 25 alone had given −1.38 pp (INT8, board). 54 is the fast option.
3. **Finding for channel pruning on the ESP32-S3: it saves flash, not latency.** 57 vs 52: −59 % parameters, −32 %
   `.tflite`, −29 % MACs, but only −2.1 ms (−9 %), arena −2 %, accuracy −1.03 pp (p = 0.002). Reasons, all measured: most
   of the time is spent in the 48×48 blocks, whose few channels cannot be cut further; ESP-NN is fast only at multiples of
   8 channels; at a fixed resolution the channel count has little effect on the time. Over four seeds (57 / 82 / 84 / 86, QAT Keras)
   the price is −0.73 pp on test (p = 0.030) and −0.85 pp on val (p = 0.015): the same accuracy as the fast model, which saves 5.6 ms.
4. **Which channels are removed makes no measurable difference after the fine-tuning** (56 random vs 55 Taylor: test
   +0.05 pp, p = 0.91; val −0.04 pp).
5. **Cutting the trained network is not better than training the smaller network from the start**, with either loss:
   59 vs 48 (both CE) test +0.52 pp (p = 0.19), 62 vs 49 (both KD) test +0.50 pp (p = 0.18).
   Depth pruning (whole blocks, not channels) served as an architecture search: the measured latency table and the block-removal check pointed to b1, and the
   control showed that the gain is in the architecture and not in the inherited weights (as Liu et al. 2019).

**Not run, and why.**

| Not run | Reason | Evidence | Status of the argument |
|---|---|---|---|
| Stronger channel pruning (−20 % latency) | The ceiling is too low. Halving every layer b2–b9 saves 5.67 ms; from 52 that gives ~18.3 ms, which 54 already has with an accuracy of 0.8548. | `all_half8` 23.66 ms vs `base` 29.33 ms (deployment table); 57 vs 54: equal accuracy (+0.35 pp, p = 0.34) but 3.5 ms slower | latency measured (with b1 in the network, so ~18.3 ms is an estimate); the accuracy at that size is not measured |
| Removing b5, b7 or b9 | They save much less than b1 and b3 (5.42 / 5.46 ms), and the check without training ranks them below b3, which already has a price. | saving 2.83 / 1.59 / 1.16 ms; val with re-estimated BN statistics 0.532 / 0.502 / 0.494 (b1 0.653, b3 0.547) | latency measured; the accuracy after fine-tuning is expected, not measured |
| Other channel criteria (L1/L2 norm, BN γ, activation) | If a random choice reaches the Taylor choice, a third criterion has no visible room for improvement. | 56 vs 55; Li et al. (CVPR 2022): no clear winner among criteria under equal conditions | supported for this network, this cut and the long fine-tuning at LR 1e-3; one draw, one seed |

Limits of the last row, to be kept in the text: the layer widths came from the Taylor search in both runs, so the criterion
was tested only inside the layers; with a short fine-tuning at a small learning rate it could matter more. The correct
statement is "the other criteria were not tested because the choice of channels did not matter", not "they are worse".
Removing b9 would halve the parameters (19,562 deployed in the full network) – a flash option, already covered by 57.

### Soft labels of the unpruned model 40 for the KD fine-tuning of the pruned model (notebook 50, 2026-12-23)

Model 40 (float) reproduces notebook 40 exactly (val 0.87026, test 0.86574, identical confusion matrices; test logits
max |difference| 3.7·10⁻⁵ against `test_outputs_float32.csv`); direct recomputation of views = stored logits
(7.9·10⁻⁶). 4.6 min for the 32 views of 103,705 images. Output `data/kd/<run 40>_k32_seed25/` (the same layout as the
teacher's folder), summary in `results/<run 40>/kd_targets_k32.json`.

| | MobileNetV2 160 (teacher of 28, 49) | Model 40 (teacher of 51) |
|---|---:|---:|
| Accuracy over the training views | 0.948 | 0.889 |
| Mean P(true class), T = 1 / T = 4 | 0.916 / 0.759 | 0.836 / **0.671** |
| Mean \|logit gap\| | 5.81 | 3.52 |
| Share of images whose decision changes between views | 13.3 % | 29.5 % |

Decision agreement 40 – MobileNetV2 on the views 89.9 % (logit-gap correlation 0.864); on the clean val images 88.6 %.
By group (accuracy over the views, 40 / MobileNetV2): clean no person 0.925 / 0.975, no person with a tiny person
0.872 / 0.890, person < 2 % 0.606 / 0.739, 2–10 % 0.863 / 0.939, > 10 % 0.936 / 0.985.

**Analysis.** Model 40 is a weaker and much softer teacher than MobileNetV2: its logit gaps are 40 % smaller, so at
T = 4 its soft labels give the true class only 0.671 (MobileNetV2 0.759), and it is wrong on 11 % of the training
views (MobileNetV2 5 %). What it offers instead is the closest possible target for the pruned network – the function
of the same network with one block more, on the same input (96×96). Notebook 51 uses the recipe of 28 unchanged
(T 4, α 0.9), so with this teacher the KD term carries less certainty than in 49; whether that matters is what 49 vs
51 shows.

### ★ Thesis highlight: a third of the latency was in two operators that compute nothing the network needs (2026-12-23)

> **Finding (the user asked to highlight it).** On the ESP32-S3, about one third of the inference time of every
> deployed EdgeDCNet was spent in two operators that do no useful work: (1) the input scaling `Rescaling(1/255)`,
> which after INT8 conversion is an identity on the int8 values (input `pixel − 128` at scale 1 → output at scale 1/255
> with the same zero point) but runs as an unoptimized int8 MUL over the 96×96×3 input – **9.6 ms, 22 % of the time of
> model 40 and 41 % of model 09, for 0.5 % of the MACs**; and (2) the global max-pooling head, converted to a slow
> REDUCE_MAX (3.8 ms, 9 %), while the equivalent MaxPool2D over the whole map runs in 0.01 ms. **A MAC/FLOP count
> cannot see either of them; they became visible only in a per-operator profile measured on the device** (TFLM
> profiler, firmware vww_bench 4). Removing them changes neither the function nor the weights (the 1/255 is folded into
> the stem kernel, the head becomes a MaxPool) and needs no training: model 40 0.8547 → 0.8548 at **42.81 → 29.34 ms
> (−31.5 %)**, model 09 0.8147 → 0.8147 at **23.37 → 13.48 ms (−42.3 %)** – more than the whole latency budget of
> channel pruning (−7.6 ms for halving every layer).

* Lesson for the method chapter: on a microcontroller the cost model has to be measured per operator, not inferred from
  MACs; preprocessing and pooling operators that are negligible in FLOPs can dominate the latency when the inference
  library has no optimized kernel for them.
* Details: sections "Second round of the latency study and per-operator profile" and "Deployment variant" above;
  `src/models.deploy_variant`, `convert_tflite.py --deploy`.

### ★ Thesis highlight: with ESP-NN the latency follows what the fast kernels support, not the number of operations (2026-12-26)

The user asked to keep this as a finding. From model 28 to the main model 52 (input scaling folded into the stem,
max-pooling head, block b1 removed):

| | 28 | 52 | Change |
|---|---:|---:|---:|
| MACs | 5.28 M | 4.97 M | −6 % |
| Latency, TFLM reference kernels | 2,567 ms | 2,383 ms | −7 % |
| Latency, ESP-NN | 42.79 ms | 23.92 ms | **−44 %** |

**Without ESP-NN the time follows the number of operations. With ESP-NN it depends on which layers the fast kernels
support well, and exactly those that they do not support well were removed:** the int8 MUL of the input scaling (9.6 ms for
0.5 % of the MACs), the REDUCE_MAX of the head (3.8 ms) and the 8-channel depthwise convolution of b1 at 48×48 (4.05 ms,
slower than the 16-channel one of b3, 3.18 ms).

Consequences for the thesis: (1) MACs are not a usable proxy for latency on this device – by MACs this gain would look
negligible; (2) the profile per operator and the latency table had to be measured on the board, with the kernels used in
deployment; (3) the latency work pays off only together with ESP-NN. Limit: the reference build was measured for two
network shapes only (28 and 52), and one slow 8-channel
depthwise layer (b2, 4.05 ms) is still in the network.

### Unstructured pruning – design notes (2026-12-26, before the runs)

Approved by the user; part of the compression study requested by the mentor. Notebooks 63 (50 %) and 64 (75 %), both
from the float model 49, independent of each other.

* **Pruned:** the 1×1 convolutions of the blocks, 32,640 of 36,352 weights (90 %). Stem, depthwise and Dense stay dense.
  Non-zero weights left: 20,032 at 50 %, 11,872 at 75 %.
* **Criterion and threshold:** absolute value; the same sparsity in every layer. A global threshold is not reliable because
  BatchNorm makes the weight scales of different layers not comparable.
* **Schedule:** the sparsity grows during 10 epochs (Zhu & Gupta 2017), then the mask is fixed and the recipe of 49
  continues. Only epochs with the full sparsity can be selected.
* **Implementation:** `src/pruning.py` (`SparseKDTrainer`) instead of the tfmot wrapper, because the training uses its own
  KD step. Same idea as tfmot, except that a removed weight keeps its last value and can return during the ramp. With sparsity 0
  it gives bit-identical weights to the plain KD trainer (local check).
* **What it can save:** only the compressed file. TFLM computes and stores zeros as any other value, so latency, RAM and flash on
  the board stay the same. Estimate from the `.tflite` of 52 (88,440 B) with zeros written into a copy, no accuracy
  measured: gzip 48,061 B now, ~39.4 KB at 50 %, ~30.5 KB at 75 %.
* **Next:** QAT that keeps the zeros, in the deployment form (notebooks 65 and 66). A fixed mask is applied after every step
  (`FixedMaskKDTrainer`) instead of the tfmot prune-preserving scheme; checked locally: every zero is still exactly 0 in the
  INT8 file.
* **Planned comparison for the thesis:** 64 (11,872 non-zero weights) against the channel-pruned 57 (15,106 parameters).

### Unstructured pruning to 50 % (notebook 63, 2026-12-26)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_sparse50_96_seed25`. 78 epochs (10 ramp, best
58, LR 1.25e-4), 62 min. Every 1×1 convolution has exactly 50 % zeros; 20,032 of 36,352 weights are non-zero.

| | Non-zero weights | Val | Test | Missed persons | False alarms | AUC (test) | ECE (test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 49 (start) | 36,352 | 0.8739 | 0.8633 | 580 | 522 | 0.9371 | 0.049 |
| 60 (49 with seed 26) | 36,352 | 0.8648 | 0.8603 | 545 | 581 | 0.9378 | 0.057 |
| 49, 50 % zeros at once, no training | 20,032 | 0.5209 | – | – | – | – | – |
| **63** | **20,032** | **0.8710** | **0.8644** | 566 | 527 | 0.9358 | 0.048 |

McNemar on the test split: 49 +0.11 pp (221/212, p = 0.70; 94.6 % identical decisions), 60 +0.41 pp (p = 0.27), 62 −0.38 pp
(p = 0.30), 55 +0.56 pp (p = 0.086), 40 −0.14 pp (p = 0.73). By group (63 / 49): person < 2 % 0.594 / 0.601, 2–10 % 0.855 /
0.848, > 10 % 0.933 / 0.929, no person with a tiny person 0.756 / 0.766, clean no person 0.892 / 0.892.

**Analysis.** Half of the weights of the 1×1 convolutions can be removed without a measurable loss: val −0.29 pp and test
+0.11 pp against 49, both inside the noise of one seed, no group of images changes, and the calibration is the same. The
training after the pruning is what makes this possible. With the same share of zeros written at once, the network drops to
chance (0.521 on val; it answers "no person" for almost every image). Part of that collapse may come from the BatchNorm
statistics, which no longer fit the changed activations; they were not re-estimated in this check. The val KD loss is slightly
higher than that of 49 (0.664 vs 0.652), the only sign of a cost. This run contains one more round of training than 49, so the
result is "no measurable loss", not "zeros are free".

What it gives in practice is only a smaller compressed file; the shape, latency, RAM and flash of the model are those of 49. The
exact gzip size will be measured on the INT8 file after the QAT that keeps the zeros.

### Unstructured pruning to 75 % (notebook 64, 2026-12-26)

Run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_sparse75_96_seed25`. 71 epochs (10 ramp, best
51, LR 2.5e-4), 57 min. Every 1×1 convolution has exactly 75 % zeros; 11,872 of 36,352 weights are non-zero.

| | Non-zero weights | Val | Test | Missed persons | False alarms | AUC (test) | Val KD loss | Train acc (best epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 49 (start) | 36,352 | 0.8739 | 0.8633 | 580 | 522 | 0.9371 | 0.652 | 0.881 |
| 63 (50 %) | 20,032 | 0.8710 | 0.8644 | 566 | 527 | 0.9358 | 0.664 | 0.878 |
| **64 (75 %)** | **11,872** | **0.8619** | **0.8516** | 660 | 536 | 0.9259 | 0.759 | 0.861 |

"Val KD loss" is the total loss used for the selection. All zeros at once without training: val 0.5207 (always "no person").
McNemar on the test split: 63 −1.28 pp (278/381, p = 7·10⁻⁵); 49 −1.17 pp (284/378, p = 3·10⁻⁴); 60 −0.87 pp (p = 0.021); 55
−0.72 pp (365/423, p = 0.042); 56 −0.77 pp (p = 0.027); 53 −0.60 pp (p = 0.094); 40 −1.41 pp (p = 1·10⁻⁴); 28 −0.47 pp (p = 0.21).
By group (64 / 49): person < 2 % 0.558 / 0.601, 2–10 % 0.827 / 0.848, > 10 % 0.915 / 0.929, no person with a tiny person 0.794 /
0.766, clean no person 0.885 / 0.892.

**Analysis.** At 75 % the pruning has a price: −1.2 pp on val and on test against 49 (p = 3·10⁻⁴), while 50 % had none that
could be measured. The limit of this network for this kind of pruning therefore lies between 50 % and 75 % (one seed). The loss
is in the fit (train accuracy 0.861 against 0.881, no larger gap to val), not overfitting: the remaining weights are too few for
the function. The network mostly misses more persons (580 → 660), above all tiny ones; the false alarms hardly change. It still
reaches 85 %, but only just.

**Against channel pruning.** The expectation was that removing single weights keeps the accuracy better than removing whole
channels. These runs do not show it: 64 is 0.72 pp below the channel-pruned 55 (p = 0.042), but it also has fewer weights
(about 12,700 with the biases against 15,106), so no general ranking of the methods follows. As a small model for this device the
channel-pruned one is better on every count, even on the one thing unstructured pruning is for:

| | Accuracy (test) | `.tflite` in flash | gzip |
|---|---:|---:|---:|
| 52 (main model, INT8) | 0.8686 | 88,440 B | 48,061 B |
| 57 (channel pruning, INT8) | 0.8583 | 60,272 B | **24,251 B** |
| 64 (75 % zeros, float) | 0.8516 | same as 52 | ~30.5 KB (estimate) |
| 63 (50 % zeros, float) | 0.8644 | same as 52 | ~39.4 KB (estimate) |

The zeros of a sparse matrix still have to be coded (their positions carry information), while a removed channel leaves nothing
behind. The accuracies of 63 and 64 are float, those of 52 and 57 INT8.

### QAT of the unstructured-pruned models, zeros kept (notebooks 65 and 66, 2026-12-27)

Recipe of 52 (deployment form, Adam 1e-4, the KD loss) with a fixed mask. 65: base 63 (50 %), 25 epochs (best 15), 21 min. 66: base
64 (75 %), 27 epochs (best 17), 22 min. Both files are fully INT8 with the same operators as 52. All zeros survived: 50.02 %
and 75.02 % of the 1×1 weights are exactly 0 in the `.tflite`. QAT Keras vs INT8 file on the calibration images: 99.1 % identical
decisions for both.

The accuracies in the first table are those of the QAT Keras models (fake quantization); the INT8 files are below.

| | Zeros in the 1×1 weights | Val | Test | Missed persons | False alarms | `.tflite` | gzip |
|---|---:|---:|---:|---:|---:|---:|---:|
| 52 (main model) | ~1 % | 0.8709 | 0.8671 | 554 | 517 | 88,440 B | 48,061 B |
| 61 (52 with seed 26) | – | 0.8714 | 0.8635 | 591 | 509 | 88,440 B | – |
| **65** | 50 % | 0.8694 | **0.8602** | 553 | 574 | 89,952 B | **40,137 B** (−16 %) |
| **66** | 75 % | 0.8599 | **0.8448** | 645 | 606 | 89,952 B | **31,169 B** (−35 %) |
| 57 (channel pruning) | – | 0.8674 | 0.8571 | 638 | 514 | 60,272 B | **24,251 B** (−50 %) |

McNemar on the test split: 65 vs its float base 63 −0.42 pp (86/120, p = 0.021), vs 52 −0.69 pp (203/259, p = 0.010), vs 61
-0.34 pp (387/414, p = 0.36), vs 57 +0.31 pp (p = 0.36). 66 vs its float base 64 −0.68 pp (128/183, p = 0.002), vs 52
−2.23 pp (p = 3·10⁻¹¹), vs 57 −1.23 pp (p = 5·10⁻⁴), vs 54 −0.99 pp (p = 0.007).

**Analysis.** The QAT costs the pruned models a little on test (−0.42 and −0.68 pp), less on val (−0.17 and −0.21 pp), and
mostly as false alarms (63 → 65: 527 → 574; 64 → 66: 536 → 606). The dense model had no such loss (49 → 52: test +0.38, val
−0.30 pp). A possible reason is that a network with fewer weights has less redundancy to absorb the rounding; this was not
tested.

The statement for 50 % therefore has to be more careful than after the float run 63: no measurable loss in float32; after the QAT
the val accuracy is still that of 52 (−0.15 pp), but on test it is 0.69 pp lower (p = 0.010). Part of this is that 52 was a
favourable run on test (its second seed 61 is 0.36 pp lower). A fair summary is "50 % zeros cost between nothing and about 0.7 pp".
At 75 % the loss is clear, and the model falls below the 85 % goal.

**INT8 files on the PC (2026-12-27).** Not run on the board: the graph is that of 52, so latency and RAM are known.

| INT8 | Zeros | Test | Missed persons | False alarms | Flash | gzip |
|---|---:|---:|---:|---:|---:|---:|
| 52 / 61 (main model, two seeds) | – | 0.8686 / 0.8639 | 548 / 590 | 511 / 507 | 88,440 B | 48,061 B (52) |
| **65** | 50 % | **0.8608** | 556 | 566 | 89,952 B | 40,137 B |
| **66** | 75 % | **0.8459** | 644 | 598 | 89,952 B | 31,169 B |
| 57 (channel pruning) | – | 0.8583 | 636 | 506 | 60,272 B | 24,251 B |

The files behave as their QAT Keras models (99.3 % identical decisions each, +0.06 and +0.11 pp, p ≥ 0.30). 65: vs 52 −0.78 pp
(186/249, p = 0.003), vs 61 −0.31 pp (p = 0.40), vs the mean of the two seeds (0.8662) −0.5 pp; vs its float base 63 −0.36 pp
(p = 0.054); vs 57 +0.25 pp (p = 0.47). 66: vs 52 −2.27 pp (p = 2·10⁻¹¹), vs 61 −1.80 pp (p = 9·10⁻⁷), vs 57 −1.24 pp (p = 5·10⁻⁴),
vs 54 −0.89 pp (p = 0.015). **Final reading:** in INT8, 50 % zeros cost about 0.3–0.8 pp depending on which seed of the main model is
the reference, 75 % cost about 2 pp and fall below 85 %. This closes the unstructured pruning.
(2026-12-29, four seeds of the main model: 65 lies 0.26 pp below their INT8 mean 0.8634, inside the seed noise; 66 lies 1.75 pp
below it, outside.)

As a size reduction the method loses to channel pruning also with measured files: 57 is half the gzip size of 52, 65 only 16 %
smaller at the same accuracy as 57, and 66 is both larger and less accurate than 57. The zeros do not shrink the
uncompressed file (89,952 B; the 1.5 KB more than in 52 are almost all longer tensor names, which contain the run name), so
nothing changes in the flash of the board. (Limit added 2027-01-01: this holds for the ordinary `.tflite` used here. Stored as a bit mask
plus the non-zero weights and expanded at every Invoke, which TFLM supports with its `TFLM_DECODE` operator, 65 would save about
12 KB and 66 about 20 KB of flash – computed from the number of weights, not built or measured. Both would still be larger than 57,
and RAM and latency would not improve.)

Side observation: the tensor names take about 19–21 KB of these files (19,349 B of the 88,440 B of 52, counted as printable
text in the file). They are not needed for the inference, so shorter names would make the file in flash smaller without
changing the network. Measured 2027-01-01 with `scripts/strip_names.py` (every field except the names unchanged, outputs identical on
the calibration images):

| INT8 file | With names | Without names | Change | gzip |
|---|---:|---:|---:|---:|
| 52 (main) | 88,440 B | 68,560 B | −22.5 % | 48,061 → 46,858 B |
| 54 (fast) | 85,240 B | 66,568 B | −21.9 % | 47,010 → 45,859 B |
| 57 (smallest) | 60,272 B | 38,688 B | −35.8 % | 24,251 → 23,074 B |

Without the names 57 is 44 % smaller than 52 (with them 32 %): the names hide part of the effect of channel pruning on the file size.

On the board (ESP-NN, `--bench-only`, 2027-01-01) the files without names behave as the originals: 52 23.91 ms (original 23.92), 54
18.36 ms (18.30), 57 21.82 ms (21.79), arena identical (102,796 / 105,340 / 100,492 B). The differences (≤ 0.07 ms) are
probably the changed position of the weights in flash. So the smaller size costs nothing.

### Main model with a third seed (notebooks 67 → 68 → 69 → 70, seed 27, 2026-12-28)

The whole chain of the main model repeated with `SEED = 27`: 67 = 39 (FitNets stage 1), 68 = 40 (stage 2, CE), 69 = 49
(block b1 removed, KD fine-tuning), 70 = 52 (QAT of the deployment form). The stored views and soft targets stay those of
notebook 11. Training times 100 + 79 + 92 + 31 min.

* **67:** relative hint error on clean val images 0.313 (39: 0.314, 45: 0.318); 93 epochs (best 73).
* **68:** 90 epochs (best 70, LR 1.25e-4). **69:** val 0.521 right after the block was removed; 120 epochs (best 100, LR
  6.25e-5). **70:** 39 epochs (best 29, LR 6.25e-6); deployment form vs 69 on val: max |Δ logit| 1.8·10⁻⁵; INT8 `.tflite`
  88,440 B, no float tensors, no MUL / REDUCE_MAX, 99.3 % equal decisions with the QAT Keras model on the calibration images.
  The numbers of 70 below are the **QAT Keras model**; INT8 file on the PC: 0.8590.

| Seed 27 | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 68 (full network, no KD) | 0.8620 | 0.8608 | 0.895 | 0.799 | 0.916 | 0.933 | 0.027 |
| 69 (without b1, KD fine-tuning) | 0.8683 | 0.8621 | 0.866 | 0.837 | 0.885 | 0.934 | 0.052 |
| **70 (69 + QAT, QAT Keras)** | 0.8680 | **0.8587** | 0.861 | 0.836 | 0.879 | 0.933 | 0.052 |

| Test accuracy | seed 25 | seed 26 | seed 27 | mean ± std | Val, mean ± std |
|---|---:|---:|---:|---:|---:|
| Full network, no KD (40 / 46 / 68) | 0.8657 | 0.8584 | 0.8608 | 0.8616 ± 0.0037 | 0.8664 ± 0.0041 |
| Without b1, KD fine-tuning (49 / 60 / 69) | 0.8633 | 0.8603 | 0.8621 | 0.8619 ± 0.0015 | 0.8690 ± 0.0046 |
| **Main model, QAT Keras (52 / 61 / 70)** | 0.8671 | 0.8635 | 0.8587 | **0.8631 ± 0.0042** | 0.8701 ± 0.0018 |
| For reference: Hinton KD, random start (28 / 30 / 31) | 0.8563 | 0.8513 | 0.8527 | 0.8535 ± 0.0026 | 0.8591 ± 0.0040 |

McNemar (exact, test; "first right only / second right only"): 68 vs 40 398 / 438 (−0.50 pp, p = 0.18), vs 46 439 / 420
(+0.24, p = 0.54), vs 35 614 / 446 (+2.08, p = 3·10⁻⁷); 69 vs 68 380 / 369 (+0.14, p = 0.71), vs 49 386 / 395 (−0.11,
p = 0.77), vs 60 414 / 399 (+0.19, p = 0.62); 70 vs 69 109 / 137 (−0.35, p = 0.085), vs 52 362 / 430 (−0.84, p = 0.017), vs
61 367 / 406 (−0.48, p = 0.17), vs 54 468 / 436 (+0.40, p = 0.30), vs 57 405 / 392 (+0.16, p = 0.67) (52, 61, 54, 57 as QAT
Keras models).

| Group (test accuracy) | n | 68 | 69 | 70 | 61 | 52 |
|---|---:|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.541 | 0.570 | 0.575 | 0.599 | 0.613 |
| person, 2–10 % | 1,465 | 0.808 | 0.839 | 0.842 | 0.851 | 0.859 |
| person, > 10 % | 1,751 | 0.877 | 0.924 | 0.917 | 0.921 | 0.930 |
| no person, tiny person | 501 | 0.838 | 0.786 | 0.776 | 0.778 | 0.778 |
| no person, clean | 3,758 | 0.926 | 0.898 | 0.893 | 0.894 | 0.892 |

**Analysis.**

* **The recipe holds with a third seed:** every seed of the main model is above 85 %. To cite: 86.3 % ± 0.4 pp (QAT Keras,
  three seeds; 95 % t-interval about ±1.0 pp). INT8 file of 70 (PC, 2026-12-29): **0.8590**
  (its QAT Keras model 0.8587, 99.3 % equal decisions; vs 52 INT8 −0.96 pp, p = 0.007; vs 61 INT8 −0.48, p = 0.17).
  Superseded by the four-seed numbers in the next section.
* **52 was the favourable seed.** 70 is 0.84 pp lower (p = 0.017) with the same recipe, so a "significant" McNemar result
  between two single runs does not show that two recipes differ: the test covers the test images, not the seed.
* **Leaving out b1 stays without a measurable loss for the chain:** 0.8619 vs 0.8616 (three seeds each; paired differences −0.25, +0.19,
  +0.14 pp). The chain without b1 includes the KD fine-tuning, the full network does not.
* **The FitNets start stays above plain KD:** four FitNets starts without KD (38, 40, 46, 68) average 0.8616 ± 0.0031, three KD
  seeds 0.8535 ± 0.0026: +0.81 pp, Welch p = 0.013 (with n = 3: 0.037).
* **QAT:** −0.35 pp on test (p = 0.085), −0.03 pp on val, no shift of the logit gap (+0.04). Over the three seeds QAT changes the
  test accuracy by +0.38, +0.32 and −0.35 pp: no systematic gain or loss.
* **The lead over 54 and 57 is less certain than the single runs suggested.** Both exist with seed 25 only, and 70 is not
  distinguishable from either (p = 0.30 and 0.67). Their distance to the main model needs their own seeds.
* The KD fine-tuning again moves the operating point towards "person": missed persons 764 → 620, false alarms 358 → 491.

### Main model with the fourth seed (notebooks 71 → 72 → 73 → 74, seed 28, 2026-12-29), and the four-seed summary

The chain of the previous section with `SEED = 28`: 71 = 39, 72 = 40, 73 = 49, 74 = 52. Training times 103 + 67 + 57 + 24 min.

* **71:** relative hint error on clean val images 0.326 (39 / 45 / 67: 0.314 / 0.318 / 0.313); 96 epochs (best 76).
* **72:** 72 epochs (best 52, LR 1.25e-4). **73:** val 0.517 right after the block was removed; 76 epochs (best 56, LR 2.5e-4).
  **74:** 29 epochs (best 19, LR 2.5e-5); deployment form vs 73 on val: max |Δ logit| 1.7·10⁻⁵; INT8 `.tflite` 88,440 B, no
  float tensors, no MUL / REDUCE_MAX, 99.2 % equal decisions with the QAT Keras model on the calibration images. The numbers
  of 74 below are the **QAT Keras model**; its INT8 file gives 0.8620 on the PC (below).

| Seed 28 | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 72 (full network, no KD) | 0.8641 | 0.8579 | 0.864 | 0.829 | 0.884 | 0.930 | 0.019 |
| 73 (without b1, KD fine-tuning) | 0.8690 | 0.8607 | 0.851 | 0.854 | 0.866 | 0.935 | 0.050 |
| **74 (73 + QAT, QAT Keras)** | 0.8736 | **0.8625** | 0.869 | 0.834 | 0.888 | 0.934 | 0.050 |

| Test accuracy | seed 25 | seed 26 | seed 27 | seed 28 | mean ± std | 95 % t-interval | Val, mean ± std |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full network, no KD (40 / 46 / 68 / 72) | 0.8657 | 0.8584 | 0.8608 | 0.8579 | 0.8607 ± 0.0036 | ±0.0057 | 0.8658 ± 0.0036 |
| Without b1, KD fine-tuning (49 / 60 / 69 / 73) | 0.8633 | 0.8603 | 0.8621 | 0.8607 | 0.8616 ± 0.0014 | ±0.0022 | 0.8690 ± 0.0038 |
| **Main model, QAT Keras (52 / 61 / 70 / 74)** | 0.8671 | 0.8635 | 0.8587 | 0.8625 | **0.8629 ± 0.0035** | ±0.0055 | 0.8710 ± 0.0023 |
| **Main model, INT8 file on PC** | 0.8686 | 0.8639 | 0.8590 | 0.8620 | **0.8634 ± 0.0040** | ±0.0064 | |
| For reference: Hinton KD, random start (28 / 30 / 31) | 0.8563 | 0.8513 | 0.8527 | – | 0.8535 ± 0.0026 (n = 3) | ±0.0064 | 0.8591 ± 0.0040 |

McNemar (exact, test; "first right only / second right only"): 72 vs 40 380 / 443 (−0.78 pp, p = 0.031), vs 46 −0.05 (p = 0.92),
vs 68 −0.29 (p = 0.46), vs 35 617 / 472 (+1.80, p = 1·10⁻⁵); 73 vs 72 448 / 426 (+0.27, p = 0.48), vs 49 −0.26 (p = 0.49);
74 vs 73 177 / 162 (+0.19, p = 0.45), vs 52 384 / 421 (−0.46, p = 0.20), vs 61 −0.10 (p = 0.81), vs 70 +0.38 (p = 0.29), vs
54 461 / 398 (+0.78, p = 0.034), vs 57 426 / 382 (+0.55, p = 0.13) (52, 61, 70, 54, 57 as QAT Keras models).

| Group (test accuracy) | n | 72 | 73 | 74 | main model, mean of 4 seeds (QAT Keras) |
|---|---:|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.582 | 0.627 | 0.582 | 0.592 |
| person, 2–10 % | 1,465 | 0.837 | 0.855 | 0.831 | 0.846 |
| person, > 10 % | 1,751 | 0.905 | 0.930 | 0.920 | 0.922 |
| no person, tiny person | 501 | 0.810 | 0.770 | 0.804 | 0.784 |
| no person, clean | 3,758 | 0.893 | 0.879 | 0.899 | 0.895 |

**Analysis.**

* **The number to cite for the main model: 86.3 % ± 0.4 pp (INT8, four seeds, range 85.9–86.9 %, 95 % t-interval ±0.6 pp)**, all
  above the 85 % goal, at 23.92 ms. Recall 0.842 ± 0.010, specificity 0.882 ± 0.004, F1 0.853 ± 0.005, ROC AUC 0.936 ± 0.003. The QAT
  Keras models give the same mean (0.8629 ± 0.0035).
* **INT8 file of 74 (PC, 2026-12-29): 0.8620**, precision 0.8692, recall 0.8326, specificity 0.8882; 99.0 % equal decisions with its
  QAT Keras model (−0.05 pp, 42 / 38, p = 0.74). McNemar: vs 52 381 / 434 (−0.66 pp, p = 0.068), vs 61 −0.19 (p = 0.62), vs 70
  +0.30 (p = 0.41), vs 54 457 / 399 (+0.72, p = 0.051), vs 28 +0.63 (p = 0.089).
* **The integer conversion is lossless in accuracy:** INT8 file minus QAT Keras model +0.15, +0.04, +0.04, −0.05 pp; INT8 file minus
  the float model before QAT +0.53, +0.36, −0.31, +0.14 pp (mean +0.18).
* **Other INT8 models against the four-seed INT8 mean (one run each, t-test for a single new value):** 47 (full network, no KD)
  +0.02 pp (p = 0.96), 65 (50 % zeros) −0.26 (p = 0.60), 57 −0.51 (p = 0.34), 54 −0.86 (p = 0.15), 66 (75 % zeros) −1.75
  (p = 0.030). Only the loss of 66 exceeds the seed noise.
* **Without b1 there is no measurable loss for the chain:** paired by seed −0.25, +0.19, +0.14, +0.27 pp on test (mean +0.09,
  p = 0.51), +0.32 pp on val (p = 0.18), for −18 % latency. The chain without b1 contains the KD fine-tuning, the full network does
  not, so this is not the pure price of the block.
* **QAT neither gains nor loses:** +0.38, +0.32, −0.35, +0.19 pp over the four seeds (mean +0.14, p = 0.47). For seed 28 the logit
  gap moved towards "no person" (−0.24; seed 26: −0.27, seeds 25 and 27: about 0), so QAT can move the operating point.
* **FitNets start vs Hinton KD, both from the full network:** five FitNets starts without KD 0.8609 ± 0.0031, three KD seeds
  0.8535 ± 0.0026: +0.74 pp, Welch p = 0.014.
* **54 and 57 are still open:** their single seed lies 0.83 and 0.59 pp below the mean of the main model, but one run against four
  is not enough to show a difference (t-test for a single new value: p = 0.12 and 0.23). They need their own seeds. (54: done, next section.)

### Fast model with seeds 26, 27 and 28 (notebooks 75 → 76, 77 → 78, 79 → 80, 2026-12-31), and its four-seed summary

Model 54 (without blocks b1 and b3, 36,770 deployed parameters, 18.30 ms) repeated with the other three seeds. Each pair starts
from the network without b1 of its own seed: 75 from 60, 77 from 69, 79 from 73. The odd notebooks are 53 (block b3 removed, KD
fine-tuning), the even ones 54 (QAT in the deployment form); only the seed differs. git `2ea511d`.

* **Training:** 75: 123 epochs (best 103), 76 min; 77: 105 (85), 63 min; 79: 80 (60), 50 min. QAT: 76: 34 (24), 23 min;
  78: 29 (19), 20 min; 80: 22 (12), 16 min. Right after the block is removed val accuracy is 0.508 / 0.520 / 0.523 (chance level).
* **Checks:** deployment form vs the trained model on val max |Δ logit| ≤ 1.4·10⁻⁵; all three INT8 files 85,240 B (= 54), no
  float tensors, no MUL / REDUCE_MAX, 99.2–99.5 % equal decisions with the QAT Keras model on the calibration images. 76, 78 and 80 in the
  first table are the QAT Keras models (fake quantization); their INT8 files are evaluated on the PC (below). The key `val_base_model_49` in the
  JSON files is a leftover name; the value is that of the actual base (60 / 69 / 73).

| Model | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE | Missed persons | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 (seed 26, float) | 0.8702 | 0.8578 | 0.860 | 0.834 | 0.879 | 0.933 | 0.054 | 630 | 516 |
| **76 (75 + QAT)** | 0.8659 | 0.8611 | 0.864 | 0.838 | 0.882 | 0.933 | 0.055 | 616 | 503 |
| 77 (seed 27, float) | 0.8638 | 0.8621 | 0.861 | 0.844 | 0.878 | 0.933 | 0.049 | 592 | 519 |
| **78 (77 + QAT)** | 0.8622 | 0.8595 | 0.855 | 0.846 | 0.872 | 0.932 | 0.056 | 587 | 545 |
| 79 (seed 28, float) | 0.8647 | 0.8577 | 0.859 | 0.835 | 0.878 | 0.932 | 0.056 | 627 | 520 |
| **80 (79 + QAT)** | 0.8623 | 0.8551 | 0.861 | 0.826 | 0.881 | 0.932 | 0.055 | 660 | 508 |

| Test accuracy | seed 25 | seed 26 | seed 27 | seed 28 | mean ± std | 95 % t-interval | Val, mean ± std |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without b1 and b3, float (53 / 75 / 77 / 79) | 0.8576 | 0.8578 | 0.8621 | 0.8577 | 0.8588 ± 0.0022 | ±0.0036 | 0.8643 ± 0.0049 |
| **Fast model, QAT Keras (54 / 76 / 78 / 80)** | 0.8547 | 0.8611 | 0.8595 | 0.8551 | **0.8576 ± 0.0032** | ±0.0051 | 0.8626 ± 0.0025 |
| Main model, QAT Keras (52 / 61 / 70 / 74) | 0.8671 | 0.8635 | 0.8587 | 0.8625 | 0.8629 ± 0.0035 | ±0.0055 | 0.8710 ± 0.0023 |
| **Fast model, INT8 file on PC** | 0.8548 | 0.8611 | 0.8592 | 0.8572 | **0.8581 ± 0.0027** | ±0.0043 | |
| Main model, INT8 file on PC | 0.8686 | 0.8639 | 0.8590 | 0.8620 | 0.8634 ± 0.0040 | ±0.0064 | |

| Price of block b3, paired by seed (pp) | seed 25 | seed 26 | seed 27 | seed 28 | mean | 95 % t-interval | paired t-test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test, QAT Keras (fast − main) | −1.24 | −0.24 | +0.09 | −0.74 | **−0.53** | ±0.93 | p = 0.16 |
| **Test, INT8 file (fast − main)** | −1.38 | −0.27 | +0.01 | −0.48 | **−0.53** | ±0.95 | p = 0.18 |
| Val, QAT Keras (fast − main) | −1.09 | −0.55 | −0.58 | −1.13 | **−0.84** | ±0.50 | p = 0.013 |
| Test, float (with b1 and b3 removed − only b1 removed) | −0.57 | −0.25 | 0.00 | −0.30 | −0.28 | ±0.37 | p = 0.10 |
| Val, float | −1.56 | +0.54 | −0.44 | −0.43 | −0.47 | ±1.37 | p = 0.35 |

McNemar (exact, test, QAT Keras): 76 vs 61 328 / 347 (−0.24 pp, p = 0.49), 78 vs 70 356 / 349 (+0.09, p = 0.82), 80 vs 74
340 / 400 (−0.74, p = 0.030); for seed 25 54 vs 52 319 / 419 (−1.24, p = 3·10⁻⁴). QAT vs float: 76 vs 75 +0.34 (p = 0.052), 78 vs 77
−0.26 (p = 0.22), 80 vs 79 −0.26 (p = 0.26).

| Group (test accuracy, mean of 4 seeds, QAT Keras) | n | main model | fast model |
|---|---:|---:|---:|
| person, largest < 2 % | 584 | 0.592 | 0.577 |
| person, 2–10 % | 1,465 | 0.846 | 0.834 |
| person, > 10 % | 1,751 | 0.922 | 0.921 |
| no person, tiny person | 501 | 0.784 | 0.783 |
| no person, clean | 3,758 | 0.895 | 0.891 |

**Analysis.**

* **The number to cite for the fast model: 85.8 % ± 0.3 pp (INT8, four seeds, range 85.5–86.1 %, 95 % t-interval ±0.4 pp)**, at
  18.30 ms, −23 % latency against the main model. All four seeds are above the 85 % goal, with a small margin.
* **The integer conversion is lossless here too:** INT8 file minus QAT Keras model +0.01, 0.00, −0.04, +0.21 pp; 99.0–99.2 % equal
  decisions. McNemar on the INT8 files: 76 vs 61 333 / 355 (−0.27 pp, p = 0.42), 78 vs 70 353 / 352 (+0.01, p = 1.0), 80 vs 74
  352 / 391 (−0.48, p = 0.16).
* **Block b3 costs less than seed 25 suggested.** The single pair 54 vs 52 gave −1.24 pp (INT8: −1.38 pp, p = 6·10⁻⁵); over four
  seeds the mean is −0.53 pp on test and −0.84 pp on val. In seed 25 the main model had its best run and the fast model its
  worst. A small McNemar p between two single runs did not measure the price of the block.
* **The price is small but probably real.** On val the fast model is worse in all four seeds (p = 0.013); on test in three of
  four (p = 0.16, not significant). Write "about 0.5–0.8 pp", not "no loss". That is ~0.1–0.15 pp per ms, so the second block is a
  cheaper trade than the earlier estimate of ~0.25 pp per ms.
* **Where it loses (hypothesis, not proven):** on average in the groups of small and medium persons (−1.6 and −1.2 pp); large
  persons and images without a person are practically unchanged. This suggests that b3, a block at 48×48, helps with persons that
  cover little of the image. Persons below 10 % of the image (n = 2,049), paired by seed: QAT Keras −3.0, −1.4, +0.3, −1.1 pp (mean
  −1.3, p = 0.15); float −1.8, −3.5, +1.0, −3.2 pp (mean −1.9, p = 0.16). Three of four seeds agree, but the spread is large, and part
  of a recall change can come from a shifted operating point. INT8 files: persons below 10 % −2.5, −1.2, −0.1, −0.6 pp (mean −1.1,
  p = 0.12), larger persons −0.1; images without a person also lose a little (−0.5, −0.1, −0.7, −0.5 pp, p = 0.042). Write "indicates", not "shows".
* **QAT has no systematic effect here either:** −0.29, +0.34, −0.26, −0.26 pp (mean −0.12, p = 0.49).
* **Roles unchanged:** 52 is the main model, 54 the fast option. 57 (−59 % parameters): four seeds in the next section.

### Smallest model with seeds 26, 27 and 28 (notebooks 81 → 82, 83 → 84, 85 → 86, 2026-12-31), and its four-seed summary

Model 57 (without block b1, channel pruning, 15,106 deployed parameters, 21.79 ms) repeated with the other three seeds. Each pair
starts from the network without b1 of its own seed: 81 from 60, 83 from 69, 85 from 73. The odd notebooks are 55 (channel pruning
in two rounds, KD fine-tuning), the even ones 57 (QAT in the deployment form). **The layer widths are fixed to those of 55**, so all
four seeds are the same network (size, latency); which channels are kept is decided by the Taylor scores of each seed. git `465f7af`.

* **Training:** 81: 109 epochs (best 89), 79 min; 83: **41 (21), 30 min**; 85: 92 (72), 65 min. QAT: 82: 23 (13), 17 min;
  84: 52 (42), 38 min; 86: 29 (19), 21 min.
* **Checks:** deployment form vs the trained model on val max |Δ logit| ≤ 1.6·10⁻⁵; all three INT8 files 60,272 B (= 57), no float
  tensors, no MUL / REDUCE_MAX, 99.1–99.3 % equal decisions with the QAT Keras model on the calibration images. 82, 84 and 86 in
  the first table are the QAT Keras models (fake quantization); their INT8 files are evaluated on the PC (below).

| Model | Val acc | Test acc | Precision | Recall | Spec. | ROC AUC | ECE | Missed persons | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 81 (seed 26, float) | 0.8642 | 0.8604 | 0.875 | 0.821 | 0.896 | 0.933 | 0.053 | 680 | 445 |
| **82 (81 + QAT)** | 0.8618 | 0.8603 | 0.858 | 0.844 | 0.875 | 0.932 | 0.053 | 594 | 532 |
| 83 (seed 27, float) | 0.8551 | 0.8449 | 0.841 | 0.828 | 0.860 | 0.924 | 0.066 | 655 | 595 |
| **84 (83 + QAT)** | 0.8572 | 0.8479 | 0.851 | 0.821 | 0.872 | 0.926 | 0.062 | 679 | 547 |
| 85 (seed 28, float) | 0.8618 | 0.8599 | 0.873 | 0.823 | 0.893 | 0.929 | 0.053 | 672 | 457 |
| **86 (85 + QAT)** | 0.8636 | 0.8576 | 0.864 | 0.828 | 0.884 | 0.928 | 0.052 | 652 | 496 |

| Test accuracy, QAT Keras | Latency | seed 25 | seed 26 | seed 27 | seed 28 | mean ± std | 95 % t-interval | Val, mean ± std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main model (52 / 61 / 70 / 74) | 23.92 ms | 0.8671 | 0.8635 | 0.8587 | 0.8625 | 0.8629 ± 0.0035 | ±0.0055 | 0.8710 ± 0.0023 |
| Fast model (54 / 76 / 78 / 80) | 18.30 ms | 0.8547 | 0.8611 | 0.8595 | 0.8551 | 0.8576 ± 0.0032 | ±0.0051 | 0.8626 ± 0.0025 |
| **Smallest model (57 / 82 / 84 / 86)** | 21.79 ms | 0.8571 | 0.8603 | 0.8479 | 0.8576 | **0.8557 ± 0.0054** | ±0.0086 | 0.8625 ± 0.0042 |

| Test accuracy, INT8 file on PC | Latency | seed 25 | seed 26 | seed 27 | seed 28 | mean ± std | 95 % t-interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main model (52 / 61 / 70 / 74) | 23.92 ms | 0.8686 | 0.8639 | 0.8590 | 0.8620 | **0.8634 ± 0.0040** | ±0.0064 |
| Fast model (54 / 76 / 78 / 80) | 18.30 ms | 0.8548 | 0.8611 | 0.8592 | 0.8572 | **0.8581 ± 0.0027** | ±0.0043 |
| **Smallest model (57 / 82 / 84 / 86)** | 21.79 ms | 0.8583 | 0.8595 | 0.8497 | 0.8574 | **0.8562 ± 0.0044** | ±0.0070 |

The float models of the smallest network (55 / 81 / 83 / 85): test 0.8588 / 0.8604 / 0.8449 / 0.8599, mean 0.8560 ± 0.0074; val 0.8618 ± 0.0048.

| Paired by seed (pp) | seed 25 | seed 26 | seed 27 | seed 28 | mean | 95 % t-interval | paired t-test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test, QAT Keras: smallest − main | −1.01 | −0.32 | −1.08 | −0.50 | **−0.73** | ±0.59 | p = 0.030 |
| **Test, INT8 file: smallest − main** | −1.03 | −0.43 | −0.93 | −0.46 | **−0.71** | ±0.49 | p = 0.019 |
| Test, INT8 file: smallest − fast | +0.35 | −0.16 | −0.94 | +0.02 | −0.18 | ±0.87 | p = 0.55 |
| Val, QAT Keras: smallest − main | −0.35 | −0.95 | −1.08 | −1.00 | **−0.85** | ±0.54 | p = 0.015 |
| Test, float (55 … − 49 …) | −0.45 | +0.01 | −1.72 | −0.07 | −0.56 | ±1.28 | p = 0.26 |
| Val, float | −0.78 | −0.06 | −1.32 | −0.73 | −0.72 | ±0.82 | p = 0.068 |
| Test, QAT Keras: smallest − fast | +0.23 | −0.09 | −1.17 | +0.25 | −0.19 | ±1.06 | p = 0.60 |
| Val, QAT Keras: smallest − fast | +0.75 | −0.41 | −0.50 | +0.13 | −0.01 | ±0.92 | p = 0.98 |

McNemar (exact, test, QAT Keras): 82 vs 61 314 / 340 (p = 0.33), 84 vs 70 320 / 407 (p = 0.001), 86 vs 74 306 / 346 (p = 0.13);
82 vs 76 366 / 373 (p = 0.83), 84 vs 78 379 / 473 (p = 0.001), 86 vs 80 422 / 402 (p = 0.51). QAT vs float: 82 vs 81 −0.01, 84 vs 83 +0.30,
86 vs 85 −0.24 pp (all p ≥ 0.24; mean of four seeds −0.03, p = 0.81).

| Group (test accuracy, mean of 4 seeds, QAT Keras) | n | main model | fast model | smallest model |
|---|---:|---:|---:|---:|
| person, largest < 2 % | 584 | 0.592 | 0.577 | 0.571 |
| person, 2–10 % | 1,465 | 0.846 | 0.834 | 0.834 |
| person, > 10 % | 1,751 | 0.922 | 0.921 | 0.916 |
| no person, tiny person | 501 | 0.784 | 0.783 | 0.780 |
| no person, clean | 3,758 | 0.895 | 0.891 | 0.890 |

| Channel selection | seed 25 | seed 26 | seed 27 | seed 28 |
|---|---|---|---|---|
| Round 1, widths of a free search (b2–b9) | 16-16-32-32-64-48-64-96 | the same | the same | the same |
| Round 2, widths used | 16-16-24-24-48-48-64-64 | the same | the same | the same |
| Round 2, widths of a free search | 16-16-24-24-48-48-64-64 | 16-16-16-32-64-48-64-96 | 16-16-32-24-48-32-64-64 | 16-16-24-32-48-32-64-64 |
| Val before fine-tuning, round 1: Taylor / best of 5 random | 0.828 / 0.649 | 0.823 / 0.795 | 0.804 / 0.720 | 0.773 / 0.737 |
| Val before fine-tuning, round 2: Taylor / best of 5 random | 0.698 / 0.542 | 0.704 / 0.521 | 0.580 / 0.539 | 0.691 / 0.522 |

**Analysis.**

* **The number to cite for the smallest model: 85.6 % ± 0.4 pp (INT8, four seeds, range 85.0–86.0 %, 95 % t-interval ±0.7 pp)**, at
  21.79 ms and 60,272 B. The mean is above the 85 % goal, but seed 27 is 0.8497, just below it, and the interval of the mean
  reaches down to 84.9 %. It cannot be called "≥ 85 % with every seed" as the main and the fast model can.
* **The integer conversion is lossless here too:** INT8 file minus QAT Keras model +0.12, −0.07, +0.19, −0.01 pp; 99.0–99.2 % equal
  decisions (McNemar p ≥ 0.10). On the INT8 files: 82 vs 61 311 / 346 (−0.43 pp, p = 0.18), 84 vs 70 314 / 389 (−0.93, p = 0.005),
  86 vs 74 309 / 346 (−0.46, p = 0.16); 82 vs 76 375 / 388 (p = 0.66), 84 vs 78 380 / 456 (p = 0.009), 86 vs 80 417 / 415 (p = 0.97).
* **The price of channel pruning is now shown:** worse than the main model with all four seeds, −0.73 pp on test (p = 0.030; INT8 files
  −0.71 pp, p = 0.019) and −0.85 pp on val (p = 0.015), for −59 % parameters, −32 % `.tflite` and −2.1 ms.
* **Block pruning is the better trade for latency, channel pruning for flash.** The fast and the smallest model have the same
  accuracy (−0.19 pp on test, −0.01 on val), but the fast one saves 5.6 ms and the smallest 2.1 ms. Per millisecond channel
  pruning costs ~0.34 pp on test and block b3 ~0.09 (val ~0.40 and ~0.15). With one seed this comparison was open.
* **Seed 27 stopped early.** Its best val loss is a single dip in epoch 21, right after the first LR reduction; 20 noisy epochs
  later the early stopping ended the run at LR 1.25e-4, while train accuracy was still rising (0.858 → 0.864) and val accuracy was
  slightly higher than at the chosen epoch (0.8577 vs 0.8551). The other three seeds trained 92–109 epochs. The same happened in 35 and 42. The
  run stays in the statistics: the stopping rule is part of the recipe, and repeating only the run that turned out badly would bias
  the mean. Without it: 0.8583 ± 0.0017 (three seeds), −0.61 pp against the main model.
* **The layer widths found by the search are stable at first, less so later.** In round 1 the free search picks the same widths with
  all four seeds; in round 2 a different combination with each seed, with a removed importance only 2–21 % below that of the fixed
  widths. The search agrees that the late layers (b8, b9) can shrink first; the exact split between b4–b7 is not a property of the network.
* **Taylor beats random channels before the fine-tuning with every seed** (table above). That this advantage disappears after the
  fine-tuning (56 vs 55) is still shown with seed 25 only.
* **Roles unchanged:** 52 main, 54 fast, 57 smallest (choose it only when flash is the limit).

### Weight clustering: the cost on the ESP32-S3, measured before any training (2027-01-01)

As with the width variants of the pruning, the cost was measured first on an untrained stand-in: the weights of the three largest 1×1
convolutions of 52 (b7–b9, 28,672 of 36,352 weights) were grouped with k-means without any training and packed as 4- or 3-bit indices into
per-channel tables (`scripts/pack_weights.py --cluster`). The firmware build `packed` (vww_bench 6, ESP-NN) expands them into the tensor
arena at every Invoke and then runs the regular ESP-NN kernel. **The accuracy of these files is meaningless and was not evaluated;** flash,
latency and RAM do not depend on the weight values. All sizes are without tensor names, all runs on the same `packed` firmware
(50 consecutive Invokes).

| Model 52, b7–b9 | Flash (model) | Latency | RAM (tensor arena) |
|---|---:|---:|---:|
| ordinary weights (control) | 68,560 B | 23.88 ms | 102,796 B |
| **16 groups (4 bits)** | **59,416 B (−13.3 %)** | 24.46 ms (+0.58 ms, +2.4 %) | 102,812 B |
| **8 groups (3 bits)** | **53,272 B (−22.3 %)** | 24.41 ms (+0.53 ms, +2.2 %) | 102,812 B |
| 32 groups (5 bits), only computed | 66,568 B (−2.9 %) | – | – |

The outputs of the bench image equal those of the unpacked file on the PC. The control on the `packed` firmware is as fast as on the
ordinary ESP-NN build (23.91 ms), so the new firmware costs nothing by itself. Time per layer (16 groups − control): b7 +0.06, b8 +0.16,
b9 +0.31 ms, together 0.53 ms for 28,672 weights (about 4.4 CPU cycles per weight); all other operators are unchanged.

**Analysis.**

* **Clustering can save flash on the board, at a small price:** up to 15 KB (−22 %) for about half a millisecond. It is not only a
  reduction of the zip size, provided the weights are stored packed and the firmware can unpack them.
* **It saves neither RAM nor time.** The expanded layer (up to 16 KB for b9) fits into arena memory that is free at that
  point, because the peak of the arena is in the early 48×48 layers; so the arena does not grow either.
* **Why 32 groups are not trained** (the mentor's report suggests 16 and 32): the models are quantized per channel, so every channel
  needs its own table, and with only 64–128 weights per channel a table of 32 values costs about as much as the 5-bit indices save. Per
  layer of 52: b7 4,096 → 4,612 B and b8 8,192 → 9,220 B (both would grow), b9 16,384 → 14,340 B; so only b9 gains and the model shrinks
  by 2.9 %. In 57 (48–64 weights per channel) no layer gains. 8 groups are tested instead: with 16 they cover the range in which the
  model really becomes smaller. This follows from the size of these layers, not from the accuracy, which was not measured for 32
  groups; in a network with many more weights per channel 32 groups would pay off.
* **Since the tables are per channel anyway, every channel can have its own centroids at no extra storage.** This is a finer
  grouping than one set of centroids per layer, so it should be the variant to train.
* **Channel pruning remains the stronger size reduction:** 57 has 38,688 B and is 2.1 ms faster than 52. Clustering on top of 57
  would give 36,840 B (16 groups) or 34,248 B (8 groups); these are computed sizes.

### Weight clustering of model 49: 16 and 8 groups per channel (notebooks 88 and 89, 2027-01-01)

Runs `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_clust16_96_seed25` (88) and `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_clust8_96_seed25` (89), float32. The 1×1
convolutions of b7–b9 (28,672 of 36,352 weights) use only 16 / 8 different values per output channel (own centroids for every
channel, exact k-means of the weights of 49 as the start, straight-through training, `src/clustering.py`), fine-tuned with the recipe of
49 (KD from MobileNetV2 160, T = 4, α = 0.9). 88: 90 epochs (best 70, LR 3.1e-5), 70 min; 89: 79 epochs (best 59, LR 6.3e-5),
63 min. Every channel of the saved models uses exactly 16 / 8 values.

| Model | Values per channel (b7–b9) | Val before training | Val | Val KD term | Test | Missed persons | False alarms | Test AUC | Train acc (best epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 49 (start, seed 25) | 64–128 (free) | – | 0.8739 | 0.689 | 0.8633 | 580 | 522 | 0.937 | 0.881 |
| 49, four seeds (49/60/69/73) | free | – | 0.8690 ± 0.0038 | – | 0.8616 ± 0.0014 | – | – | – | – |
| **88 (16 groups)** | 16 | 0.8651 | 0.8745 | 0.676 | **0.8690** | 588 | 468 | 0.938 | 0.885 |
| **89 (8 groups)** | 8 | 0.8512 | 0.8750 | 0.682 | **0.8639** | 590 | 507 | 0.937 | 0.881 |
| 63 (50 % zeros) | – | 0.521 | 0.8710 | 0.702 | 0.8644 | 566 | 527 | 0.936 | 0.878 |
| 55 (channel pruning) | – | – | 0.8661 | 0.752 | 0.8588 | 582 | 556 | 0.933 | 0.868 |

McNemar on the test split: 88 vs 49 +0.57 pp (175/129, p = 0.010); 89 vs 49 +0.06 pp (155/150, p = 0.82); 88 vs 89 +0.51 pp (163/122,
p = 0.018); 88 vs 63 +0.46 pp (p = 0.082), 89 vs 63 −0.05 pp (p = 0.88); 88 vs 55 +1.02 pp (p = 0.001), 89 vs 55 +0.51 pp (p = 0.11). 88 and 89
make the same decision as 49 on 96.2 % of the images. ECE 0.046 / 0.048 (49: 0.049).

Accuracy by person size (test): < 2 % 0.603 / 0.606 (49: 0.601), 2–10 % 0.844 / 0.840 (0.848), > 10 % 0.927 / 0.928 (0.929); clean images
without a person 0.904 / 0.895 (0.892), "no person" with a tiny person 0.788 / 0.776 (0.766) (88 / 89).

**Analysis.**

* **Neither 16 nor 8 groups cost measurable accuracy.** On val both equal the start (+0.06 / +0.13 pp), on test they are at or above it.
* **This is not a gain from clustering.** 88 is 0.57 pp above 49 on test, but only 0.06 pp on val, and both runs contain one more
  round of KD training than 49. That extra round may also hide a small cost of the grouping; 49 trained one more
  round without groups was not run.
* **16 vs 8 groups is undecided:** 88 is better on test (+0.51 pp), 89 on val (+0.04 pp); one seed each, and
  one seed moves the test accuracy by a similar amount.
* **Grouping is a much milder change than zeroing.** Without any training, 16 groups lose 0.9 pp and 8 groups 2.3 pp on val,
  while setting 50 % of the 1×1 weights to zero at once drops the model to chance (0.521). (Not the same layers: the zeros were in all 1×1
  convolutions, the groups in the last three.)
* **The groups settle when the LR falls:** the share of weights that change group per step drops from 0.12 % (88) / 0.07 % (89)
  to practically zero.
* **For the board 8 groups are the more useful point** if the accuracy survives INT8: 53,272 B instead of 68,560 B (−22 %), against
  59,416 B (−13 %) with 16 groups, both for about +0.5 ms (measured above). These are float results; the INT8 files need a QAT that keeps
  the groups (not made yet).

## VWW – test split (COCO minival, 8,059 images)

Statistical resolution: at ~79 % accuracy on 8,059 images the standard error of an accuracy is
√(0.79·0.21/8059) ≈ 0.45 pp (95 % interval ≈ ±0.9 pp). Differences between models below ~1 pp on the test split
are therefore not conclusive from one run; the noise measure in the training sections is the mean absolute change of
val accuracy between consecutive epochs. pp = percentage points (absolute difference of two percentages).

Accuracy is the primary VWW metric; person = positive class. "Keras float32" = the trained Keras model evaluated
in the training notebook (not a deployable file).

| Model | Format | Where | Accuracy | Precision | Recall | F1 | Specificity | ROC AUC | TP / FP / TN / FN |
|-------|--------|-------|---------:|----------:|-------:|---:|------------:|--------:|-------------------|
| Teacher MobileNetV2 1.0 @160 | Keras float32 | Colab T4 | 0.9339 | 0.9546 | 0.9026 | 0.9279 | 0.9617 | 0.9780 | 3430 / 163 / 4096 / 370 |
| MobileNetV2 1.0 @96 (notebook 02 recipe at the student's resolution) | Keras float32 | Colab T4 | 0.9045 | 0.9270 | 0.8655 | 0.8952 | 0.9392 | 0.9650 | 3289 / 259 / 4000 / 511 |
| Teacher MobileNetV2 1.0 @160 | FP32 `.tflite` | PC | 0.9339 | 0.9546 | 0.9026 | 0.9279 | 0.9617 | 0.9780 | 3430 / 163 / 4096 / 370 |
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ `.tflite` | PC | 0.9309 | 0.9634 | 0.8871 | 0.9237 | 0.9700 | 0.9760 | 3371 / 128 / 4131 / 429 |
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.9309 | 0.9634 | 0.8871 | 0.9237 | 0.9700 | 0.9760 | 3371 / 128 / 4131 / 429 |
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ `.tflite`, calib v1 (500 random) | PC | 0.9296 | 0.9617 | 0.8861 | 0.9223 | 0.9685 | 0.9761 | 3367 / 134 / 4125 / 433 |
| EdgeDCNet9 original @96 | Keras float32 | Colab T4 | 0.7593 | 0.7586 | 0.7179 | 0.7377 | 0.7962 | 0.8374 | 2728 / 868 / 3391 / 1072 |
| EdgeDCNet9 logits @96 | Keras float32 | Colab T4 | 0.7592 | 0.7715 | 0.6950 | 0.7313 | 0.8164 | 0.8380 | 2641 / 782 / 3477 / 1159 |
| EdgeDCNet9 logits + BN @96 | Keras float32 | Colab T4 | 0.7888 | 0.7990 | 0.7376 | 0.7671 | 0.8345 | 0.8731 | 2803 / 705 / 3554 / 997 |
| EdgeDCNet9 logits + BN + LR plateau @96 | Keras float32 | Colab T4 | 0.7903 | 0.8049 | 0.7329 | 0.7672 | 0.8415 | 0.8676 | 2785 / 675 / 3584 / 1015 |
| EdgeDCNet9 logits + BN + LR plateau + GAP @96 | Keras float32 | Colab T4 | 0.7766 | 0.7885 | 0.7192 | 0.7523 | 0.8279 | 0.8614 | 2733 / 733 / 3526 / 1067 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 (padded) @96 | Keras float32 | Colab T4 | 0.8054 | 0.8095 | 0.7682 | 0.7883 | 0.8387 | 0.8858 | 2919 / 687 / 3572 / 881 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 @96 | Keras float32 | Colab T4 | 0.8170 | 0.8345 | 0.7632 | 0.7973 | 0.8650 | 0.8934 | 2900 / 575 / 3684 / 900 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 @96 | FP32 `.tflite` | PC | 0.8170 | 0.8345 | 0.7632 | 0.7973 | 0.8650 | 0.8934 | 2900 / 575 / 3684 / 900 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 @96 | INT8 PTQ `.tflite` | PC | 0.8147 | 0.8316 | 0.7613 | 0.7949 | 0.8624 | 0.8925 | 2893 / 586 / 3673 / 907 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8147 | 0.8316 | 0.7613 | 0.7949 | 0.8624 | 0.8925 | 2893 / 586 / 3673 / 907 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 + 6×6 internal res. @96 | Keras float32 | Colab T4 | 0.8185 | 0.8270 | 0.7776 | 0.8016 | 0.8549 | 0.8975 | 2955 / 618 / 3641 / 845 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 + 6×6 internal res. @96 | FP32 `.tflite` | PC | 0.8185 | 0.8270 | 0.7776 | 0.8016 | 0.8549 | 0.8975 | 2955 / 618 / 3641 / 845 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 + 6×6 internal res. @96 | INT8 PTQ `.tflite` | PC | 0.8166 | 0.8340 | 0.7629 | 0.7969 | 0.8645 | 0.8969 | 2899 / 577 / 3682 / 901 |
| EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128 + 6×6 internal res. @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8166 | 0.8340 | 0.7629 | 0.7969 | 0.8645 | 0.8969 | 2899 / 577 / 3682 / 901 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9 @96 | Keras float32 | Colab T4 | 0.8172 | 0.8341 | 0.7645 | 0.7977 | 0.8643 | 0.8956 | 2905 / 578 / 3681 / 895 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, selected by val KD loss @96 | Keras float32 | Colab T4 | 0.8295 | 0.8261 | 0.8087 | 0.8173 | 0.8481 | 0.9062 | 3073 / 647 / 3612 / 727 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, selected by val KD loss @96 | FP32 `.tflite` | PC | 0.8295 | 0.8261 | 0.8087 | 0.8173 | 0.8481 | 0.9062 | 3073 / 647 / 3612 / 727 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, selected by val KD loss @96 | INT8 PTQ `.tflite` | PC | 0.8265 | 0.8248 | 0.8026 | 0.8136 | 0.8479 | 0.9034 | 3050 / 648 / 3611 / 750 |
| 12b QAT (notebook 24) @96 | Keras float32 (fake quantization) | Colab T4 | 0.8280 | 0.8224 | 0.8103 | 0.8163 | 0.8439 | 0.9058 | 3079 / 665 / 3594 / 721 |
| 12b QAT (notebook 24) @96 | INT8 QAT `.tflite` | PC | 0.8252 | 0.8187 | 0.8082 | 0.8134 | 0.8403 | 0.9056 | 3071 / 680 / 3579 / 729 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, selected by val KD loss @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8264 | 0.8246 | 0.8026 | 0.8134 | 0.8476 | 0.9034 | 3050 / 649 / 3610 / 750 |
| EdgeDCNet9 (09) + Hinton KD T=2 α=0.9, selected by val KD loss @96 | Keras float32 | Colab T4 | 0.8242 | 0.8291 | 0.7900 | 0.8091 | 0.8547 | 0.9028 | 3002 / 619 / 3640 / 798 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.5, selected by val KD loss @96 | Keras float32 | Colab T4 | 0.8259 | 0.8272 | 0.7974 | 0.8120 | 0.8514 | 0.9037 | 3030 / 633 / 3626 / 770 |
| EdgeDCNet9 (09) + He initialization @96 | Keras float32 | Colab T4 | 0.8098 | 0.8194 | 0.7653 | 0.7914 | 0.8495 | 0.8910 | 2908 / 641 / 3618 / 892 |
| asistent cnn (pre-act residual CNN, 304 K params) @96 | Keras float32 | Colab T4 | 0.8564 | 0.8575 | 0.8342 | 0.8457 | 0.8763 | 0.9293 | 3170 / 527 / 3732 / 630 |
| asistent ds (pre-act residual depthwise separable, 294 K params) @96 | Keras float32 | Colab T4 | 0.8470 | 0.8464 | 0.8253 | 0.8357 | 0.8664 | 0.9233 | 3136 / 569 / 3690 / 664 |
| asistent cnn + Hinton KD T=4 α=0.9 (val KD loss) @96 | Keras float32 | Colab T4 | **0.8791** | 0.8929 | 0.8450 | 0.8683 | 0.9096 | 0.9437 | 3211 / 385 / 3874 / 589 |
| EdgeDCNet9 (09) + TAKD from asistent cnn + KD, T=4 α=0.9 (val KD loss) @96 | Keras float32 | Colab T4 | 0.8278 | 0.8293 | 0.7992 | 0.8140 | 0.8533 | 0.9051 | 3037 / 625 / 3634 / 763 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9 + attention transfer β=50 (val KD loss) @96 | Keras float32 | Colab T4 | 0.8285 | 0.8293 | 0.8013 | 0.8150 | 0.8528 | 0.9058 | 3045 / 627 / 3632 / 755 |
| EdgeDCNet13 (09 + 4 stride-1 blocks, CE) @96 | Keras float32 | Colab T4 | 0.8121 | 0.8500 | 0.7305 | 0.7857 | 0.8850 | 0.8929 | 2776 / 490 / 3769 / 1024 |
| EdgeDCNet9 (09) + per-position 1×1 conv head + global max (CE) @96 | Keras float32 | Colab T4 | 0.8183 | 0.8268 | 0.7776 | 0.8015 | 0.8547 | 0.8964 | 2955 / 619 / 3640 / 845 |
| EdgeDCNet9 (09) with block 2 at stride 1 (CE) @96 | Keras float32 | Colab T4 | 0.8378 | 0.8597 | 0.7840 | 0.8201 | 0.8859 | 0.9169 | 2979 / 486 / 3773 / 821 |
| EdgeDCNet9 block 2 stride 1 + Hinton KD T=4 α=0.9 (val KD loss) @96 | Keras float32 | Colab T4 | **0.8563** | 0.8536 | 0.8392 | 0.8463 | 0.8716 | 0.9316 | 3189 / 547 / 3712 / 611 |
| Same, trained longer (patience 40, notebook 29) @96 | Keras float32 | Colab T4 | 0.8559 | 0.8544 | 0.8371 | 0.8457 | 0.8727 | 0.9321 | 3181 / 542 / 3717 / 619 |
| Same as 28, seed 26 (notebook 30) @96 | Keras float32 | Colab T4 | 0.8513 | 0.8449 | 0.8387 | 0.8418 | 0.8626 | 0.9274 | 3187 / 585 / 3674 / 613 |
| Same as 28, seed 27 (notebook 31) @96 | Keras float32 | Colab T4 | 0.8527 | 0.8538 | 0.8297 | 0.8416 | 0.8732 | 0.9282 | 3153 / 540 / 3719 / 647 |
| 28 + attention transfer β 50 (notebook 33) @96 | Keras float32 | Colab T4 | 0.8548 | 0.8543 | 0.8345 | 0.8442 | 0.8730 | 0.9283 | 3171 / 541 / 3718 / 629 |
| 27 on the stored views + attention transfer β 50, no KD (notebook 34) @96 | Keras float32 | Colab T4 | 0.8517 | 0.8569 | 0.8229 | 0.8396 | 0.8774 | 0.9268 | 3127 / 522 / 3737 / 673 |
| 27 on the stored views (CE, α = 0 control, notebook 35) @96 | Keras float32 | Colab T4 | 0.8399 | 0.8511 | 0.8005 | 0.8251 | 0.8751 | 0.9184 | 3042 / 532 / 3727 / 758 |
| Same, trained longer (patience 40, notebook 87; best epoch unchanged, the same model as 35) @96 | Keras float32 | Colab T4 | 0.8399 | 0.8511 | 0.8005 | 0.8251 | 0.8751 | 0.9184 | 3042 / 532 / 3727 / 758 |
| FitNets stage 2 + Hinton KD (28 from the hint-trained weights, notebook 37) @96 | Keras float32 | Colab T4 | 0.8620 | 0.8630 | 0.8408 | 0.8518 | 0.8810 | 0.9372 | 3195 / 507 / 3752 / 605 |
| FitNets stage 2 without KD (CE on the stored views from the hint-trained weights, notebook 38) @96 | Keras float32 | Colab T4 | 0.8615 | 0.8643 | 0.8379 | 0.8509 | 0.8826 | 0.9359 | 3184 / 500 / 3759 / 616 |
| FitNets stage 2 without KD from the 1×1-regressor hint training (notebook 40) @96 | Keras float32 | Colab T4 | **0.8657** | 0.8830 | 0.8245 | 0.8527 | 0.9026 | 0.9328 | 3133 / 415 / 3844 / 667 |
| 09 architecture + FitNets 1×1 start (notebook 41), stage 2 without KD (notebook 42) @96 | Keras float32 | Colab T4 | 0.8239 | 0.8321 | 0.7850 | 0.8079 | 0.8587 | 0.9027 | 2983 / 602 / 3657 / 817 |
| FitNets 1×1 start, stage 2 without KD, seed 26 (notebooks 45 → 46) @96 | Keras float32 | Colab T4 | 0.8584 | 0.8765 | 0.8145 | 0.8444 | 0.8976 | 0.9327 | 3095 / 436 / 3823 / 705 |
| FitNets 1×1 start, stage 2 without KD, seed 27 (notebooks 67 → 68) @96 | Keras float32 | Colab T4 | 0.8608 | 0.8945 | 0.7990 | 0.8440 | 0.9159 | 0.9327 | 3036 / 358 / 3901 / 764 |
| FitNets 1×1 start, stage 2 without KD, seed 28 (notebooks 71 → 72) @96 | Keras float32 | Colab T4 | 0.8579 | 0.8640 | 0.8292 | 0.8462 | 0.8835 | 0.9298 | 3151 / 496 / 3763 / 649 |
| 40 without block b1, CE fine-tuning (depth pruning, notebook 48) @96 | Keras float32 | Colab T4 | 0.8540 | 0.8735 | 0.8071 | 0.8390 | 0.8958 | 0.9265 | 3067 / 444 / 3815 / 733 |
| 40 without block b1, KD fine-tuning from MobileNetV2 160 (notebook 49) @96 | Keras float32 | Colab T4 | **0.8633** | 0.8605 | 0.8474 | 0.8539 | 0.8774 | 0.9371 | 3220 / 522 / 3737 / 580 |
| 40 without block b1, KD fine-tuning from the unpruned 40 (notebook 51) @96 | Keras float32 | Colab T4 | 0.8597 | 0.8758 | 0.8184 | 0.8461 | 0.8965 | 0.9322 | 3110 / 441 / 3818 / 690 |
| 49 + QAT, deployment form (notebook 52, fake quantization) @96 | QAT Keras | Colab T4 | 0.8671 | 0.8626 | 0.8542 | 0.8584 | 0.8786 | 0.9383 | 3246 / 517 / 3742 / 554 |
| 49 with seed 26 (notebook 60) @96 | Keras float32 | Colab T4 | 0.8603 | 0.8485 | 0.8566 | 0.8525 | 0.8636 | 0.9378 | 3255 / 581 / 3678 / 545 |
| 49 with seed 27 (notebook 69) @96 | Keras float32 | Colab T4 | 0.8621 | 0.8662 | 0.8368 | 0.8513 | 0.8847 | 0.9345 | 3180 / 491 / 3768 / 620 |
| 69 + QAT, deployment form (notebook 70 = 52 with seed 27, fake quantization) @96 | QAT Keras | Colab T4 | 0.8587 | 0.8607 | 0.8355 | 0.8479 | 0.8793 | 0.9332 | 3175 / 514 / 3745 / 625 |
| 49 with seed 28 (notebook 73) @96 | Keras float32 | Colab T4 | 0.8607 | 0.8507 | 0.8545 | 0.8526 | 0.8662 | 0.9346 | 3247 / 570 / 3689 / 553 |
| 73 + QAT, deployment form (notebook 74 = 52 with seed 28, fake quantization) @96 | QAT Keras | Colab T4 | 0.8625 | 0.8692 | 0.8339 | 0.8512 | 0.8880 | 0.9339 | 3169 / 477 / 3782 / 631 |
| Network without b1 trained from the start, FitNets 1×1 start, CE (notebook 59) @96 | Keras float32 | Colab T4 | 0.8592 | 0.8715 | 0.8226 | 0.8463 | 0.8918 | 0.9335 | 3126 / 461 / 3798 / 674 |
| 59 + KD fine-tuning from MobileNetV2 160 (notebook 62) @96 | Keras float32 | Colab T4 | **0.8682** | 0.8690 | 0.8484 | 0.8586 | 0.8859 | 0.9383 | 3224 / 486 / 3773 / 576 |
| 49 with 50 % of the 1×1 weights set to zero (notebook 63) @96 | Keras float32 | Colab T4 | 0.8644 | 0.8599 | 0.8510 | 0.8554 | 0.8763 | 0.9358 | 3234 / 527 / 3732 / 566 |
| 49 with 75 % of the 1×1 weights set to zero (notebook 64) @96 | Keras float32 | Colab T4 | 0.8516 | 0.8542 | 0.8263 | 0.8400 | 0.8741 | 0.9259 | 3140 / 536 / 3723 / 660 |
| 49 with 16 weight groups per channel in b7–b9 (notebook 88) @96 | Keras float32 | Colab T4 | 0.8690 | 0.8728 | 0.8453 | 0.8588 | 0.8901 | 0.9385 | 3212 / 468 / 3791 / 588 |
| 49 with 8 weight groups per channel in b7–b9 (notebook 89) @96 | Keras float32 | Colab T4 | 0.8639 | 0.8636 | 0.8447 | 0.8541 | 0.8810 | 0.9374 | 3210 / 507 / 3752 / 590 |
| 40 without blocks b1 and b3, KD fine-tuning (notebook 53) @96 | Keras float32 | Colab T4 | 0.8576 | 0.8635 | 0.8289 | 0.8459 | 0.8831 | 0.9312 | 3150 / 498 / 3761 / 650 |
| 53 + QAT, deployment form (notebook 54, fake quantization) @96 | QAT Keras | Colab T4 | 0.8547 | 0.8573 | 0.8300 | 0.8434 | 0.8767 | 0.9300 | 3154 / 525 / 3734 / 646 |
| 53 with seed 26 (notebook 75) @96 | Keras float32 | Colab T4 | 0.8578 | 0.8600 | 0.8342 | 0.8469 | 0.8788 | 0.9326 | 3170 / 516 / 3743 / 630 |
| 75 + QAT, deployment form (notebook 76 = 54 with seed 26, fake quantization) @96 | QAT Keras | Colab T4 | 0.8611 | 0.8636 | 0.8379 | 0.8505 | 0.8819 | 0.9327 | 3184 / 503 / 3756 / 616 |
| 53 with seed 27 (notebook 77) @96 | Keras float32 | Colab T4 | 0.8621 | 0.8608 | 0.8442 | 0.8524 | 0.8781 | 0.9335 | 3208 / 519 / 3740 / 592 |
| 77 + QAT, deployment form (notebook 78 = 54 with seed 27, fake quantization) @96 | QAT Keras | Colab T4 | 0.8595 | 0.8550 | 0.8455 | 0.8502 | 0.8720 | 0.9322 | 3213 / 545 / 3714 / 587 |
| 53 with seed 28 (notebook 79) @96 | Keras float32 | Colab T4 | 0.8577 | 0.8592 | 0.8350 | 0.8469 | 0.8779 | 0.9318 | 3173 / 520 / 3739 / 627 |
| 79 + QAT, deployment form (notebook 80 = 54 with seed 28, fake quantization) @96 | QAT Keras | Colab T4 | 0.8551 | 0.8608 | 0.8263 | 0.8432 | 0.8807 | 0.9320 | 3140 / 508 / 3751 / 660 |
| 55 + QAT, deployment form (notebook 57, fake quantization) @96 | QAT Keras | Colab T4 | 0.8571 | 0.8602 | 0.8321 | 0.8459 | 0.8793 | 0.9311 | 3162 / 514 / 3745 / 638 |
| 63 (50 % zeros) + QAT, deployment form (notebook 65, fake quantization) @96 | QAT Keras | Colab T4 | 0.8602 | 0.8498 | 0.8545 | 0.8521 | 0.8652 | 0.9360 | 3247 / 574 / 3685 / 553 |
| 64 (75 % zeros) + QAT, deployment form (notebook 66, fake quantization) @96 | QAT Keras | Colab T4 | 0.8448 | 0.8389 | 0.8303 | 0.8346 | 0.8577 | 0.9263 | 3155 / 606 / 3653 / 645 |
| 49 with channel pruning, 15,106 parameters, KD fine-tuning (notebook 55) @96 | Keras float32 | Colab T4 | 0.8588 | 0.8527 | 0.8468 | 0.8498 | 0.8695 | 0.9334 | 3218 / 556 / 3703 / 582 |
| 55 with seed 26 (notebook 81) @96 | Keras float32 | Colab T4 | 0.8604 | 0.8752 | 0.8210 | 0.8472 | 0.8955 | 0.9326 | 3120 / 445 / 3814 / 680 |
| 81 + QAT, deployment form (notebook 82 = 57 with seed 26, fake quantization) @96 | QAT Keras | Colab T4 | 0.8603 | 0.8577 | 0.8437 | 0.8506 | 0.8751 | 0.9324 | 3206 / 532 / 3727 / 594 |
| 55 with seed 27 (notebook 83) @96 | Keras float32 | Colab T4 | 0.8449 | 0.8409 | 0.8276 | 0.8342 | 0.8603 | 0.9236 | 3145 / 595 / 3664 / 655 |
| 83 + QAT, deployment form (notebook 84 = 57 with seed 27, fake quantization) @96 | QAT Keras | Colab T4 | 0.8479 | 0.8509 | 0.8213 | 0.8358 | 0.8716 | 0.9259 | 3121 / 547 / 3712 / 679 |
| 55 with seed 28 (notebook 85) @96 | Keras float32 | Colab T4 | 0.8599 | 0.8725 | 0.8232 | 0.8471 | 0.8927 | 0.9290 | 3128 / 457 / 3802 / 672 |
| 85 + QAT, deployment form (notebook 86 = 57 with seed 28, fake quantization) @96 | QAT Keras | Colab T4 | 0.8576 | 0.8639 | 0.8284 | 0.8458 | 0.8835 | 0.9278 | 3148 / 496 / 3763 / 652 |
| 55 with random channels instead of Taylor, same widths, KD fine-tuning (notebook 56) @96 | Keras float32 | Colab T4 | 0.8593 | 0.8624 | 0.8347 | 0.8484 | 0.8812 | 0.9305 | 3172 / 506 / 3753 / 628 |
| EdgeDCNet9 block 2 stride 1 + Hinton KD (28) @96 | FP32 `.tflite` | PC | 0.8563 | 0.8536 | 0.8392 | 0.8463 | 0.8716 | 0.9316 | 3189 / 547 / 3712 / 611 |
| EdgeDCNet9 block 2 stride 1 + Hinton KD (28) @96 | INT8 PTQ `.tflite` | PC | 0.8557 | 0.8627 | 0.8253 | 0.8436 | 0.8828 | 0.9284 | 3136 / 499 / 3760 / 664 |
| EdgeDCNet9 block 2 stride 1 + Hinton KD (28) @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8557 | 0.8627 | 0.8253 | 0.8436 | 0.8828 | 0.9284 | 3136 / 499 / 3760 / 664 |
| EdgeDCNet9 with block 2 at stride 1 (27, CE) @96 | INT8 PTQ `.tflite` | PC | 0.8348 | 0.8765 | 0.7563 | 0.8120 | 0.9049 | 0.9152 | 2874 / 405 / 3854 / 926 |
| EdgeDCNet9 with block 2 at stride 1 (27, CE) @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8348 | 0.8765 | 0.7563 | 0.8120 | 0.9049 | 0.9152 | 2874 / 405 / 3854 / 926 |
| FitNets stage 2 without KD (38) @96 | INT8 PTQ `.tflite` | PC | 0.8602 | 0.8958 | 0.7961 | 0.8430 | 0.9174 | 0.9313 | 3025 / 352 / 3907 / 775 |
| FitNets stage 2 without KD (38) @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8602 | 0.8958 | 0.7961 | 0.8430 | 0.9174 | 0.9313 | 3025 / 352 / 3907 / 775 |
| FitNets 1×1 regressor, stage 2 without KD (40) @96 | INT8 PTQ `.tflite` | PC | 0.8547 | 0.8918 | 0.7874 | 0.8363 | 0.9148 | 0.9267 | 2992 / 363 / 3896 / 808 |
| FitNets 1×1 regressor, stage 2 without KD (40) @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8547 | 0.8918 | 0.7874 | 0.8363 | 0.9148 | 0.9267 | 2992 / 363 / 3896 / 808 |
| 40 + QAT (notebook 43) @96 | INT8 QAT `.tflite` | PC | **0.8643** | 0.8857 | 0.8176 | 0.8503 | 0.9058 | 0.9316 | 3107 / 401 / 3858 / 693 |
| 40 + QAT (notebook 43) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | **0.8641** | 0.8857 | 0.8174 | 0.8502 | 0.9058 | 0.9316 | 3106 / 401 / 3858 / 694 |
| 40 deploy + QAT (notebook 47) @96 | INT8 QAT `.tflite` | PC | **0.8636** | 0.8816 | 0.8211 | 0.8503 | 0.9016 | 0.9314 | 3120 / 419 / 3840 / 680 |
| 40 deploy + QAT (notebook 47) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | **0.8636** | 0.8816 | 0.8211 | 0.8503 | 0.9016 | 0.9314 | 3120 / 419 / 3840 / 680 |
| 40 without b1 (notebook 48) deploy @96 | INT8 PTQ `.tflite` | PC | 0.8465 | 0.8894 | 0.7703 | 0.8256 | 0.9145 | 0.9211 | 2927 / 364 / 3895 / 873 |
| 40 without b1 (notebook 48) deploy @96 | INT8 PTQ `.tflite` | ESP32-S3, ESP-NN | 0.8465 | 0.8894 | 0.7703 | 0.8256 | 0.9145 | 0.9211 | 2927 / 364 / 3895 / 873 |
| 49 deploy + QAT, without b1 (notebook 52) @96 | INT8 QAT `.tflite` | PC | **0.8686** | 0.8642 | 0.8558 | 0.8600 | 0.8800 | 0.9386 | 3252 / 511 / 3748 / 548 |
| 49 deploy + QAT, without b1 (notebook 52) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | **0.8686** | 0.8642 | 0.8558 | 0.8600 | 0.8800 | 0.9386 | 3252 / 511 / 3748 / 548 |
| 52 with seed 26 (notebook 61) @96 | INT8 QAT `.tflite` | PC | 0.8639 | 0.8636 | 0.8447 | 0.8541 | 0.8810 | 0.9382 | 3210 / 507 / 3752 / 590 |
| 52 with seed 26 (notebook 61) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | 0.8639 | 0.8636 | 0.8447 | 0.8541 | 0.8810 | 0.9382 | 3210 / 507 / 3752 / 590 |
| 52 with seed 27 (notebook 70) @96 | INT8 QAT `.tflite` | PC | 0.8590 | 0.8612 | 0.8358 | 0.8483 | 0.8798 | 0.9332 | 3176 / 512 / 3747 / 624 |
| 52 with seed 28 (notebook 74) @96 | INT8 QAT `.tflite` | PC | 0.8620 | 0.8692 | 0.8326 | 0.8505 | 0.8882 | 0.9340 | 3164 / 476 / 3783 / 636 |
| 53 deploy + QAT, without b1 and b3 (notebook 54) @96 | INT8 QAT `.tflite` | PC | 0.8548 | 0.8558 | 0.8324 | 0.8439 | 0.8749 | 0.9301 | 3163 / 533 / 3726 / 637 |
| 53 deploy + QAT, without b1 and b3 (notebook 54) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | 0.8548 | 0.8558 | 0.8324 | 0.8439 | 0.8749 | 0.9301 | 3163 / 533 / 3726 / 637 |
| 54 with seed 26 (notebook 76) @96 | INT8 QAT `.tflite` | PC | 0.8611 | 0.8622 | 0.8397 | 0.8508 | 0.8802 | 0.9326 | 3191 / 510 / 3749 / 609 |
| 54 with seed 27 (notebook 78) @96 | INT8 QAT `.tflite` | PC | 0.8592 | 0.8556 | 0.8437 | 0.8496 | 0.8730 | 0.9322 | 3206 / 541 / 3718 / 594 |
| 54 with seed 28 (notebook 80) @96 | INT8 QAT `.tflite` | PC | 0.8572 | 0.8634 | 0.8282 | 0.8454 | 0.8831 | 0.9319 | 3147 / 498 / 3761 / 653 |
| 55 deploy + QAT, without b1, fewer channels (notebook 57) @96 | INT8 QAT `.tflite` | PC | 0.8583 | 0.8621 | 0.8326 | 0.8471 | 0.8812 | 0.9314 | 3164 / 506 / 3753 / 636 |
| 55 deploy + QAT, without b1, fewer channels (notebook 57) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | 0.8583 | 0.8621 | 0.8326 | 0.8471 | 0.8812 | 0.9314 | 3164 / 506 / 3753 / 636 |
| 57 with seed 26 (notebook 82) @96 | INT8 QAT `.tflite` | PC | 0.8595 | 0.8569 | 0.8429 | 0.8498 | 0.8744 | 0.9322 | 3203 / 535 / 3724 / 597 |
| 57 with seed 27 (notebook 84) @96 | INT8 QAT `.tflite` | PC | 0.8497 | 0.8532 | 0.8229 | 0.8378 | 0.8737 | 0.9260 | 3127 / 538 / 3721 / 673 |
| 57 with seed 28 (notebook 86) @96 | INT8 QAT `.tflite` | PC | 0.8574 | 0.8637 | 0.8284 | 0.8457 | 0.8833 | 0.9278 | 3148 / 497 / 3762 / 652 |
| 63 deploy + QAT, 50 % zeros (notebook 65) @96 | INT8 QAT `.tflite` | PC | 0.8608 | 0.8514 | 0.8537 | 0.8526 | 0.8671 | 0.9361 | 3244 / 566 / 3693 / 556 |
| 64 deploy + QAT, 75 % zeros (notebook 66) @96 | INT8 QAT `.tflite` | PC | 0.8459 | 0.8407 | 0.8305 | 0.8356 | 0.8596 | 0.9263 | 3156 / 598 / 3661 / 644 |
| 38 + QAT (notebook 44) @96 | INT8 QAT `.tflite` | PC | 0.8602 | 0.8909 | 0.8016 | 0.8439 | 0.9124 | 0.9338 | 3046 / 373 / 3886 / 754 |
| 38 + QAT (notebook 44) @96 | INT8 QAT `.tflite` | ESP32-S3, ESP-NN | 0.8603 | 0.8912 | 0.8016 | 0.8440 | 0.9127 | 0.9338 | 3046 / 372 / 3887 / 754 |

Validation split (11,523 images), Keras float32 EdgeDCNet9 original: accuracy 0.7637, F1 0.7484, ROC AUC 0.8435;
EdgeDCNet9 logits: accuracy 0.7699, F1 0.7462, ROC AUC 0.8454; EdgeDCNet9 logits + BN: accuracy 0.7990, F1 0.7811,
ROC AUC 0.8843; EdgeDCNet9 logits + BN + LR plateau: accuracy 0.7985, F1 0.7797, ROC AUC 0.8785; EdgeDCNet9 logits + BN + LR plateau +
GAP: accuracy 0.7924, F1 0.7762, ROC AUC 0.8728; EdgeDCNet9 logits + BN + LR plateau + stem 8 (padded): accuracy
0.8136, F1 0.8008, ROC AUC 0.8957; EdgeDCNet9 logits + BN + LR plateau + stem 8 + channels 8…128: accuracy 0.8206,
F1 0.8047, ROC AUC 0.9011; … + 6×6 internal resolution: accuracy 0.8263, F1 0.8133, ROC AUC 0.9052; 09 + Hinton KD T=4 α=0.9: accuracy 0.8262, F1 0.8104, ROC AUC 0.9057; same, selected by val KD loss: accuracy 0.8311, F1 0.8213, ROC AUC 0.9137; KD T=2 α=0.9 (val KD loss): accuracy 0.8314, F1 0.8206, ROC AUC 0.9095; KD T=4 α=0.5 (val KD loss): accuracy 0.8295, F1 0.8179, ROC AUC 0.9105; 09 + He init: accuracy 0.8135, F1 0.7979, ROC AUC 0.8941. asistent cnn: accuracy 0.8602, F1 0.8529, ROC AUC 0.9357. asistent ds: accuracy 0.8508, F1 0.8418, ROC AUC 0.9288. asistent cnn + KD T=4 α=0.9: accuracy 0.8838, F1 0.8749, ROC AUC 0.9491. 09 + TAKD from asistent cnn + KD: accuracy 0.8411, F1 0.8311, ROC AUC 0.9176. 09 + KD + attention transfer β=50: accuracy 0.8307, F1 0.8204, ROC AUC 0.9097. EdgeDCNet13 (25): accuracy 0.8211, F1 0.7998, ROC AUC 0.9051. 09 + 1×1 conv head (26): accuracy 0.8225, F1 0.8091, ROC AUC 0.9023. 09 with block 2 at stride 1: accuracy 0.8404, F1 0.8273, ROC AUC 0.9215. Same + KD T=4 α=0.9: accuracy 0.8630, F1 0.8547, ROC AUC 0.9379. Same, patience 40 (29): accuracy 0.8633, F1 0.8550, ROC AUC 0.9376. Same as 28, seed 26 (30): accuracy 0.8551, F1 0.8474, ROC AUC 0.9324; same as 28, seed 27 (31): accuracy 0.8593, F1 0.8512, ROC AUC 0.9358; 28 + AT β 50 (33): accuracy 0.8574, F1 0.8496, ROC AUC 0.9336; CE on the stored views + AT β 50 (34): accuracy 0.8586, F1 0.8501, ROC AUC 0.9323; CE on the stored views (35): accuracy 0.8486, F1 0.8368, ROC AUC 0.9260; FitNets + KD (37): accuracy 0.8698, F1 0.8627, ROC AUC 0.9416. FitNets without KD (38): accuracy 0.8665, F1 0.8585, ROC AUC 0.9400. FitNets 1×1 regressor without KD (40): accuracy 0.8703, F1 0.8601, ROC AUC 0.9407. 09 architecture + FitNets 1×1 start without KD (42): accuracy 0.8300, F1 0.8175, ROC AUC 0.909. FitNets 1×1 start without KD, seed 26 (46): accuracy 0.8668, F1 0.8561, ROC AUC 0.9383. 40 without block b1, CE fine-tuning (48): accuracy 0.8588, F1 0.8476, ROC AUC 0.9351. 40 without block b1, KD fine-tuning from MobileNetV2 160 (49): accuracy 0.8739, F1 0.8674, ROC AUC 0.9443. 40 without block b1, KD fine-tuning from the unpruned 40 (51): accuracy 0.8672, F1 0.8577, ROC AUC 0.9385. 49 + QAT (52, QAT Keras): accuracy 0.8709, F1 0.8644, ROC AUC 0.9439. 40 without blocks b1 and b3, KD fine-tuning (53): accuracy 0.8583, F1 0.8509, ROC AUC 0.9361. 53 + QAT (54, QAT Keras): accuracy 0.8599, F1 0.8526, ROC AUC 0.9357; 49 with channel pruning (55): accuracy 0.8661, F1 0.8595, ROC AUC 0.9405; 55 with random channels (notebook 56): accuracy 0.8657, F1 0.8571, ROC AUC 0.9375; 55 + QAT (57, QAT Keras): accuracy 0.8674, F1 0.8589, ROC AUC 0.9393; without b1 from the start (59): accuracy 0.8670, F1 0.8569, ROC AUC 0.9394; 49 with seed 26 (60): accuracy 0.8648, F1 0.8598, ROC AUC 0.9413; 60 + QAT (61, QAT Keras): accuracy 0.8714, F1 0.8638, ROC AUC 0.9417; 59 + KD fine-tuning (62): accuracy 0.8761, F1 0.8688, ROC AUC 0.9458; 49 with 50 % zeros (63): accuracy 0.8710, F1 0.8642, ROC AUC 0.9427; 49 with 75 % zeros (64): accuracy 0.8619, F1 0.8529, ROC AUC 0.9348; 63 + QAT (65, QAT Keras): accuracy 0.8694, F1 0.8628, ROC AUC 0.9427; 64 + QAT (66, QAT Keras): accuracy 0.8599, F1 0.8527, ROC AUC 0.9345; 40 with seed 27 (68): accuracy 0.8620, F1 0.8484, ROC AUC 0.9386; 49 with seed 27 (69): accuracy 0.8683, F1 0.8609, ROC AUC 0.9405; 69 + QAT (70, QAT Keras): accuracy 0.8680, F1 0.8605, ROC AUC 0.9397; 40 with seed 28 (72): accuracy 0.8641, F1 0.8555, ROC AUC 0.9380; 49 with seed 28 (73): accuracy 0.8690, F1 0.8636, ROC AUC 0.9415; 73 + QAT (74, QAT Keras): accuracy 0.8736, F1 0.8650, ROC AUC 0.9405; 53 with seed 26 (75): accuracy 0.8702, F1 0.8629, ROC AUC 0.9399; 75 + QAT (76, QAT Keras): accuracy 0.8659, F1 0.8585, ROC AUC 0.9396; 53 with seed 27 (77): accuracy 0.8638, F1 0.8571, ROC AUC 0.9399; 77 + QAT (78, QAT Keras): accuracy 0.8622, F1 0.8560, ROC AUC 0.9391; 53 with seed 28 (79): accuracy 0.8647, F1 0.8570, ROC AUC 0.9365; 79 + QAT (80, QAT Keras): accuracy 0.8623, F1 0.8540, ROC AUC 0.9361; 55 with seed 26 (81): accuracy 0.8642, F1 0.8536, ROC AUC 0.9374; 81 + QAT (82, QAT Keras): accuracy 0.8618, F1 0.8538, ROC AUC 0.9366; 55 with seed 27 (83): accuracy 0.8551, F1 0.8466, ROC AUC 0.9327; 83 + QAT (84, QAT Keras): accuracy 0.8572, F1 0.8477, ROC AUC 0.9333; 55 with seed 28 (85): accuracy 0.8618, F1 0.8511, ROC AUC 0.9352; 85 + QAT (86, QAT Keras): accuracy 0.8636, F1 0.8550, ROC AUC 0.9354; 49 with 16 weight groups per channel (notebook 88): accuracy 0.8745, F1 0.8669, ROC AUC 0.9450; 49 with 8 weight groups per channel (notebook 89): accuracy 0.8750, F1 0.8677, ROC AUC 0.9450.

Rows without a calibration note use the fixed calibration set (below). Validation split (11,523 images), Keras float32 teacher: accuracy 0.9318, F1 0.9272, ROC AUC 0.9787. MobileNetV2 @96: accuracy 0.9088, F1 0.9022, ROC AUC 0.9667.
The same float32 model re-evaluated on the laptop (from the cached test arrays) gives the identical confusion matrix.

INT8 PTQ: 500 calibration images (first 500 of train shard 000, random by construction), full-integer with int8
input/output (input quantization scale 1, zero point −128, i.e. pixel − 128). `.tflite` size 2,719,536 B
(2,719.5 KB). PTQ costs 0.42 pp accuracy (0.9339 → 0.9296); the model becomes more conservative (recall
0.903 → 0.886, specificity 0.962 → 0.969). PC: `tf.lite.Interpreter` with reference kernels, TF 2.21.0,
Python 3.12.10, Intel i5-1235U. Files: `results/teacher_mobilenetv2_160_seed25/int8_calibv1_pc{.json,_outputs.csv}` (renamed from
`int8_pc*` on 2026-12-10, when all models moved to the fixed 1500-image calibration set).

### Conversion to `.tflite`: FP32 and INT8 PTQ (2026-12-10)

`scripts/convert_tflite.py`, TF 2.21.0 TFLite converter on the laptop. Every model gets two files:

* **FP32**: the unquantized model (BN folded), float32 input (raw pixels 0–255) and float32 logits.
* **INT8**: full-integer post-training quantization; int8 input (scale 1, zero point −128, i.e. pixel − 128) and int8
  output; weights symmetric per channel, activations asymmetric per tensor with the converter's only range
  estimator (global min/max over the calibration images).

**Calibration set** (one fixed set for all models from now on): 1500 images drawn at random (seed 42) from the whole
train split (not val/test), 750 person + 750 no-person, the same image IDs at 96 and 160
(`calibration/vww_calib_1500.csv`). Apart from the forced class balance it matches the train split: 73 % COCO
train2014 (train split 72 %), 11.1 % of the no-person images contain a person below the 0.5 % threshold (12.1 %), and
the largest-person size groups < 2 % / 2–10 % / > 10 % hold 15.3 / 39.7 / 44.9 % of the person images
(15.1 / 39.5 / 45.4 %). No overlap with the test split.

| Model | Format | `.tflite` size (B) | Keras vs `.tflite` decisions, calibration images | Test acc. | vs float (test, per image) | McNemar exact p |
|-------|--------|-------------------:|------:|------:|-------|------:|
| EdgeDCNet9 stem 8 + ch 8…128 @96 | FP32 | 166,576 | 100 % | 0.8170 | identical (0 flips) | 1.0 |
| EdgeDCNet9 stem 8 + ch 8…128 @96 | INT8 | 79,832 | 97.93 % | 0.8147 | −0.22 pp; 126 flips (72 lost, 54 gained) | 0.13 |
| Teacher MobileNetV2 @160 | FP32 | 8,882,396 | 100 % | 0.9339 | identical confusion matrix to Keras | – |
| Teacher MobileNetV2 @160 | INT8 | 2,719,536 | 98.33 % | 0.9309 | −0.30 pp; 158 flips (91 lost, 67 gained) vs FP32 `.tflite` | 0.067 |
| Teacher MobileNetV2 @160 | INT8, calib v1 | 2,719,536 | – | 0.9296 | −0.42 pp vs Keras float (aggregate) | – |
| EdgeDCNet9 … + 6×6 internal res. @96 (10) | FP32 | 167,468 | 100 % | 0.8185 | identical (0 flips) | 1.0 |
| EdgeDCNet9 … + 6×6 internal res. @96 (10) | INT8 | 80,704 | 98.07 % | 0.8166 | −0.19 pp; 179 flips (97 lost, 82 gained) | 0.30 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, val KD loss @96 (12b) | FP32 | 168,812 | 100 % | 0.8295 | identical (0 flips) | 1.0 |
| EdgeDCNet9 (09) + Hinton KD T=4 α=0.9, val KD loss @96 (12b) | INT8 | 82,120 | 97.20 % | 0.8265 | −0.30 pp; 240 flips (132 lost, 108 gained) | 0.14 |

Teacher INT8, calibration v1 (500 random train images, 50.8 % persons) vs the fixed set (1500, 50/50): 99.26 %
equal decisions on test, 60 flips (25 lost, 35 gained), +0.12 pp, McNemar exact p = 0.25.

**Analysis.**

* The FP32 files are exact: same decisions as Keras on all 1500 calibration images (max |Δ P(person)| 2·10⁻⁶ for the
  student, 8·10⁻⁶ for the teacher) and, for the student, the identical confusion matrix on the test split. BN folding
  and conversion change nothing; the FP32 `.tflite` is the deployable reference of the trained model.
* PTQ costs the student 0.22 pp (0.8170 → 0.8147, ROC AUC 0.8934 → 0.8925). 1.6 % of the test decisions flip, in
  both directions (72 lost, 54 gained); McNemar p = 0.13, so the loss is not statistically significant. Precision,
  recall and specificity all move by ≤ 0.3 pp: no shift of the operating point.
* The teacher loses 0.30 pp with the new calibration set (0.42 pp with the old one). The two calibrations differ by
  12 images on test (p = 0.25), i.e. within noise: with global min/max, 500 random or 1500 balanced images give
  practically the same ranges. The teacher's FP32 `.tflite` gives the Keras confusion matrix exactly, so it serves
  as the per-image float reference (notebook 02 did not save per-image outputs).
* The teacher's INT8 error is **systematic, the student's is not.** Teacher: 158 flips (2.0 %), 126 of them
  person → no person and only 32 the other way; the INT8 logit difference (person − no person) is on average 0.26
  lower than in FP32 (mean |Δ| 0.51), so recall falls by 1.6 pp (0.903 → 0.887) while specificity rises by 0.8 pp
  (0.962 → 0.970): the quantized teacher is more conservative. McNemar p = 0.067 (borderline). Student: 61 vs 65
  flips in the two directions, mean shift −0.04 (mean |Δ| 0.15), no change of operating point. A plausible cause is
  the accumulation of rounding and clipping through the teacher's 52 convolutions and 10 residual additions (ADD requantization) and its much
  wider activation ranges; a bias of this kind is what range-estimation methods other than global min/max (or bias
  correction / QAT) should reduce, which makes the teacher a useful test case for the later calibration experiment.
  For KD the teacher is used in float, so this does not affect distillation.
* The calibration-image check is slightly pessimistic for the student (2.1 % flips there vs 1.6 % on test) and is
  in-sample (the ranges come from the same images); it is a conversion sanity check, the test split is the measure.
* Size: INT8 is 2.1× smaller than FP32 for the student but 3.3× for the teacher. 37 k INT8 weights are ≈ 37 KB; the
  rest of the 80 KB file (79,832 B) is constant overhead that quantization does not shrink (int32 biases, per-channel scales
  and zero points, quantization parameters of every activation tensor, graph structure). For comparison, the
  author's EdgeDCNet9Q (~11 k parameters) is 36.2 KB.
* Ops: student `PAD, CONV_2D, DEPTHWISE_CONV_2D, MAX_POOL_2D, FULLY_CONNECTED, MUL` (MUL = the input
  Rescaling(1/255); the Flatten reshape is removed by the converter); teacher also `ADD` and `MEAN`. All are
  registered in the firmware.
* PC timing (reference kernels, i5-1235U) describes the laptop only: the student's INT8 `Invoke` (2.18 ms) is even
  slower than FP32 (1.85 ms), because the x86 reference kernels are not optimized for integer arithmetic. Latency
  for the thesis is measured on the ESP32-S3.

**Models 10 and 12b (converted 2026-12-11, same calibration set).**

| Model | INT8 test acc. | Flips person → no / no → person | Mean shift of the INT8 logit gap | Mean \|Δ gap\| | Output scale | Float logit range |
|---|---:|---:|---:|---:|---:|---:|
| 09 | 0.8147 | 61 / 65 | −0.04 | 0.15 | – | – |
| 10 (6×6) | 0.8166 | 138 / 41 | −0.12 | 0.20 | 0.058 | −7.9 … 7.4 |
| 12b (KD) | 0.8265 | 131 / 109 | −0.11 | 0.40 | 0.071 | −10.9 … 10.8 |
| 28 (block 2 stride 1 + KD) | 0.8557 | 149 / 48 | −0.21 | 0.40 | 0.074 | −9.6 … 20.0 |
| 27 (block 2 stride 1, CE) | 0.8348 | 221 / 35 | −0.20 | 0.28 | 0.060 | −6.5 … 15.2 |
| 38 (FitNets stage 2, no KD) | 0.8602 | 359 / 52 | −0.46 | 0.64 | 0.075 | −8.1 … 17.7 |
| 40 (FitNets 1×1, no KD) | 0.8547 | 304 / 111 | −0.35 | 0.65 | 0.075 | −8.1 … 16.5 |

**Analysis.**

* Both FP32 files are exact (0 flips on test, identical confusion matrices), as for 09 and the teacher.
* **12b keeps its KD gain after PTQ:** INT8 0.8265, −0.30 pp vs its float model (p = 0.14, not significant), still
  +1.18 pp above 09 INT8 (0.8147). The quantization error is larger than for 09 (2.98 % flips vs 1.6 %, mean |Δ gap|
  0.40 vs 0.15): the over-confident KD student has wider logits (up to ±10.9), so the int8 output step is coarser
  (scale 0.071) and the activation ranges before the head are wider. The flips are almost balanced (131 / 109), so the
  operating point stays where it was (recall 0.809 → 0.803, specificity 0.848 → 0.848).
* **10 loses 0.19 pp (p = 0.30), but its error is systematic** like the teacher's: 138 of the 179 flips go person →
  no person, mean shift of the logit gap −0.12, recall 0.778 → 0.763, specificity 0.855 → 0.865. In INT8, 10's
  recall advantage over 09 (+1.45 pp in float) disappears (0.763 vs 0.761). A plausible cause is the GMP over a
  6×6 map (REDUCE_MAX over 36 positions of a requantized tensor) instead of 3×3; to be checked if 10 is used further.
* Calibration-image check: 97.2 % (12b) and 98.1 % (10) equal decisions, consistent with the test split.
* Sizes: 80.7 KB (10) and 82.1 KB (12b) INT8, the same as 09 (79.8 KB); the KD model has the same graph as 09.

Files: `results/<run>/{int8,fp32}_pc{.json,_outputs.csv}`; `.tflite` and conversion JSONs on Drive next to the Keras
models.

**PTQ audit (2026-12-14, 12b INT8 file and the saved per-image outputs; nothing re-run on the test split).** The INT8
file is a real integer model: no float32 tensor at all, input and output int8, 36,489 weights stored as int8 (40 of
69 constant tensors with per-channel scales) and 874 biases as int32 – the 37,354 deployed parameters; constants
take 40.0 KB (FP32 file: 149.5 KB), the remaining 42 KB of the 82 KB file are the graph, the quantization parameters
and the tensor names (which is why the file is 2.1× and not 4× smaller). The small accuracy loss is expected: PTQ
does not remove parameters or change the network, it stores each weight with 255 levels instead of float32; with
per-channel scales the weights use a good part of the int8 range (mean |q| 35–65 in the 1×1 and depthwise layers of
blocks 7–9) and the ReLU6 activations are bounded. The INT8 logit gap correlates with the float one at 0.995 (mean
|difference| 0.40 against a mean |gap| of 4.28), so only images close to the decision boundary change (3.0 %), in
both directions. The MCU (integer ESP-NN kernels, an independent implementation) reproduces the PC decisions on
8,058 / 8,059 images.

**Ties.** With the coarse int8 output step (12b: 0.071 per logit) some images get two equal output values. The
common postprocess rule (PC and MCU) treats a tie as P(person) = 0.5 → "person". 12b: 42 ties (31 of them no-person
images), so its INT8 accuracy is 0.8265 with this rule and 0.8290 if a tie were "no person" (FP32 0.8295); 09: 81
ties, 0.8147 vs 0.8161 (FP32 0.8170); 10: 74 ties, 0.8166 vs 0.8176; teacher: 22 ties, 0.9309 vs 0.9299. The PTQ
loss of the students is therefore 0.05–0.3 pp depending on an arbitrary tie rule; all reported numbers use the
same rule ("person") everywhere.

**28 (block 2 stride 1 + KD), PTQ INT8 and ESP32-S3 (2026-12-14).** Conversion with the fixed 1,500-image calibration
set: 82,936 B (12b 82,120 B), ops `CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MUL, PAD, REDUCE_MAX`, input
`pixel − 128`, output scale 0.074; Keras vs INT8 on the calibration images 97.3 % equal decisions. FP32 `.tflite` =
Keras (identical confusion matrix). INT8 on the PC: **0.8557** (−0.06 pp against float, 197 flips: 101 / 96,
McNemar p = 0.78); the operating point moves a little towards "no person" (recall 0.839 → 0.825, specificity
0.872 → 0.883; flips person → no person 149, no person → person 48; corrected 2026-12-19, first recorded as 116 / 81); 38 output ties (20 no-person), 0.8559 if ties
counted as "no person". ESP32-S3 (ESP-NN): 0.8557, the same decision as the PC on all 8,059 images (8,021 identical
outputs, the rest within 1 LSB), **42.79 ms** per inference (bench, 50 runs, std 5 µs; 12b 23.36 ms), arena
**103,308 B** in internal SRAM (12b 85,148 B). Analysis: PTQ is again practically lossless; the price of the higher
internal resolution on the device is 1.83× the latency and +21 % arena, the Flash size is unchanged.

**27 and 38, PTQ INT8 and ESP32-S3 (2026-12-19).** The same conversion (fixed 1,500-image calibration set, int8 input
`pixel − 128`), the same ops and the same 37,354 weights as 28.

| Model | `.tflite` (B) | Keras vs INT8 decisions, calibration images | Float test acc. | INT8 test acc. | vs float (test, per image) | McNemar p | Recall float → INT8 | Specificity float → INT8 |
|---|---:|---:|---:|---:|---|---:|---|---|
| 27 (CE) | 80,704 | 96.60 % | 0.8378 | 0.8348 | −0.30 pp; 256 flips (140 lost, 116 gained) | 0.15 | 0.784 → 0.756 | 0.886 → 0.905 |
| 28 (KD) | 82,936 | 97.3 % | 0.8563 | 0.8557 | −0.06 pp; 197 flips (101 lost, 96 gained) | 0.78 | 0.839 → 0.825 | 0.872 → 0.883 |
| 38 (FitNets, no KD) | 82,936 | 94.73 % | 0.8615 | **0.8602** | −0.14 pp; 411 flips (211 lost, 200 gained) | 0.62 | 0.838 → **0.796** | 0.883 → **0.917** |
| 40 (FitNets 1×1, no KD; added 2026-12-20) | 83,440 | 94.53 % | **0.8657** | 0.8547 | **−1.10 pp; 415 flips (252 lost, 163 gained)** | **1·10⁻⁵** | 0.825 → 0.787 | 0.903 → 0.915 |

ESP32-S3 (ESP-NN): both reproduce the PC decisions on all 8,059 images (27: 8,052 identical outputs, 38: 8,045, the
rest within 1 LSB); latency 42.79 ms (bench) and arena 103,308 B in internal SRAM, both identical to 28 (same graph).
27's file is 2.2 KB smaller only because its tensor names are shorter (10,761 vs 13,029 characters; the KD and FitNets
models were saved from a trainer wrapper); the weights and the graph are the same.

**Analysis.**

* **38 stays the most accurate EdgeDCNet after quantization: INT8 0.8602**, +0.45 pp above 28 INT8 (0.8557), at the
  same latency, arena and Flash size. The accuracy loss from PTQ is small and not significant for all three
  (−0.06 to −0.30 pp).
* **But all three stride-1 models move their operating point towards "no person" in INT8**, which 09 did not
  (61 / 65 flips, shift −0.04): the INT8 logit gap (person − no person) is on average 0.20 (27), 0.21 (28) and
  **0.46 (38)** lower than in float, and the flips are mostly person → no person (221 / 35, 149 / 48, 359 / 52). For
  38 this costs **4.2 pp of recall** (0.838 → 0.796) and gives back 3.4 pp of specificity – accuracy hides it because
  the two classes are almost balanced. This is the same kind of systematic error as the teacher's (−0.26), not random
  rounding noise.
* 38 is the most sensitive to quantization (411 flips, logit correlation 0.988 vs 0.996 for 27/28, mean |Δ gap| 0.64).
  Possible cause (not checked per layer): the hint-trained early layers reproduce the scale of the teacher's features,
  so some activation ranges are wider and the 8-bit steps coarser. Remedies if the recall matters: a decision threshold
  corrected for the shift (estimated on the calibration set, not on test), per-layer range inspection, or QAT for 38.

**40 (FitNets, 1×1 regressor), PTQ INT8 and ESP32-S3 (2026-12-20).** Same conversion; ESP32-S3 (ESP-NN) reproduces
the PC decisions on all 8,059 images (8,046 identical outputs, the rest within 1 LSB), 42.81 ms, arena 103,308 B in
internal SRAM, 83,440 B (tensor names only differ from 38).

* **The first model that loses significantly in PTQ: 0.8657 → 0.8547 (−1.10 pp, 252 lost / 163 gained, McNemar
  p = 1·10⁻⁵).** In INT8, 40 is below 38 (0.8602, p = 0.14) and equal to 28 (0.8557, p = 0.82): the float advantage of
  the 1×1 regressor disappears after quantization.
* Two parts: the systematic shift towards "no person" seen in 27/28/38 (mean logit-gap shift −0.35, flips 304 / 111,
  recall 0.825 → 0.787), **and** more noise than in any other student (logit correlation 0.984; 38 0.988, 27/28 0.996).
  Both FitNets students are the least robust to 8-bit rounding, consistent with the hypothesis that
  the hint-trained layers carry wider or more uneven activation ranges (not yet checked per layer).
* **Consequence:** for the FitNets students the float gain is only fully kept if the quantization error is reduced –
  QAT (which brought nothing for 12b, whose PTQ loss was 0.3 pp) or per-layer range calibration are now worth
  testing, on 40 and 38. Until then, the best deployed EdgeDCNet is **38 (INT8 0.8602)**.

**Where the INT8 error of the stride-1 students comes from – per-layer check (2026-12-20, 500 calibration images,
not the test split).** Each Keras float activation (stem output and every `*_relu6`) was compared with the dequantized
INT8 tensor of the same `.tflite` file (TFLite interpreter with all intermediate tensors kept). SQNR = 10·log10(signal
power / error power), cumulative (each layer includes the error of the layers before it); "levels" = per-channel
99.9th percentile of the float activation divided by the tensor's int8 step.

| SQNR (dB) | stem | b2_pw | b4_pw | b5_pw | b6_pw | b7_pw | b8_dw | b8_pw | b9_dw | b9_pw | logit gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 (CE) | 31.0 | 21.9 | 20.6 | 18.7 | 19.7 | 18.9 | 19.2 | 18.8 | 18.1 | 15.0 | 19.5 |
| 28 (KD) | 29.1 | 21.1 | 22.7 | 19.0 | 20.3 | 19.2 | 19.2 | 18.7 | 17.9 | 16.4 | 20.3 |
| 38 (FitNets 3×3) | 28.9 | 22.6 | 21.3 | 19.2 | 21.0 | 16.8 | 14.5 | 13.7 | 12.9 | 10.5 | 14.2 |
| 40 (FitNets 1×1) | 29.5 | 23.3 | 23.6 | 18.5 | 20.5 | 17.8 | 14.0 | 13.3 | 11.9 | 9.6 | 14.2 |

Logit-gap shift (INT8 − float) on these calibration images: 27 −0.21, 28 −0.19, 38 −0.50, 40 −0.33 (on test −0.20,
−0.21, −0.46, −0.35: the calibration set predicts the shift well).

* **The hypothesis "wider or uneven activation ranges" is rejected.** ReLU6 caps every activation at 6, so every
  tensor has nearly the same int8 step (6/255); the median channel uses 60–250 of the 255 levels and no channel uses
  fewer than 16 (except 8–25 % of the stem channels, in all four models); no dead channels. The weights (per-channel
  int8) of the hint-trained blocks use somewhat fewer levels in the FitNets models (typical |q| ≈ 30 vs 45), but
  exactly those early blocks quantize as well as in 27/28 (SQNR 19–28 dB).
* **The error grows in the last blocks:** up to `b6` the four models are equal; from `b7_pw` (the end of the hint-trained
  part) the FitNets students lose ~3–5 dB more per stage (`b8_dw` 14 vs 19 dB, `b9_pw` 10 vs 15–16 dB), so their late
  layers – trained from scratch in stage 2 on top of the hint-trained features – amplify the rounding noise. The
  output error is ~6 dB larger (about 2× in amplitude), with a systematic part (the shift towards "no person").
* **Consequence:** a different calibration of the ranges cannot fix this (the ranges are already fixed by ReLU6 and
  well used); QAT, which trains the network under the same rounding noise, is the matching remedy → notebooks 43
  (QAT of 40) and 44 (QAT of 38). A cheaper partial fix would be a bias correction of the logit gap estimated on the
  calibration set (it removes the shift, not the noise).

**QAT of 40 and 38 (notebooks 43, 44, 2026-12-20) – training finished, INT8 files not yet evaluated.** Recipe of 24
with each model's own loss (CE on the stored views), Adam 1e-4, LR plateau 4, ES 10, not deterministic, TF 2.22.
43 (QAT of 40): 22 epochs (best 12), 21 min; 44 (QAT of 38): 23 epochs (best 13), 20 min. INT8 `.tflite` written by the
notebooks (43: 87,320 B, 44: 86,824 B), no float tensors, the same executed ops as the PTQ files; QAT Keras vs INT8
`.tflite` on the calibration images: 99.1 % (43) and 98.7 % (44) equal decisions (PTQ files vs float: 94.5 % / 94.7 %).
Test of the QAT Keras models (fake quantization computed in float32 – an estimate; for 24 the INT8 file was 0.29 pp
below its QAT Keras model):

| | Float | PTQ INT8 (PC = ESP32-S3) | QAT Keras (fake quant) | QAT Keras vs float | Logit-gap shift vs float |
|---|---:|---:|---:|---|---:|
| 40 → 43 | 0.8657 | 0.8547 | **0.8650** | −0.07 pp, p = 0.77 | −0.06 (PTQ −0.35) |
| 38 → 44 | 0.8615 | 0.8602 | 0.8583 | −0.32 pp, p = 0.22 | −0.45 (PTQ −0.46) |

Preliminary: for 40, QAT removes both the shift and the extra noise (logit correlation with float 0.992; QAT Keras vs
PTQ INT8 +1.03 pp, p = 3·10⁻⁵); for 38 it does not remove the shift (recall 0.838 → 0.799, as PTQ). Final numbers
come from `eval_tflite.py` on the INT8 files.

**Final: the QAT INT8 files on the PC and on the ESP32-S3 (2026-12-22).**

| | Float | PTQ INT8 | **QAT INT8 (PC)** | QAT INT8 (ESP32-S3) | QAT INT8 vs float | QAT vs PTQ INT8 | Logit-gap shift vs float | Logit corr. |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 40 → 43 | 0.8657 | 0.8547 | **0.8643** | 0.8641 | −0.14 pp, p = 0.51 | **+0.96 pp, 238 / 161, p = 1·10⁻⁴** | −0.07 (PTQ −0.35) | 0.992 (PTQ 0.984) |
| 38 → 44 | 0.8615 | 0.8602 | 0.8602 | 0.8603 | −0.14 pp, p = 0.63 | 0.00 pp, 196 / 196, p = 1.0 | −0.46 (PTQ −0.46) | 0.987 (PTQ 0.988) |

ESP32-S3 (ESP-NN): same decision as the PC on 8,058 of 8,059 images (one output tie resolved differently, as for 12b),
8,049 identical outputs, the rest within 1 LSB; 42.86 ms (bench), arena 103,276 B in internal SRAM (PTQ 103,308 B),
87,320 B (43) and 86,824 B (44).

* **For 40, QAT recovers the PTQ loss: INT8 0.8643, only −0.14 pp below its float model (p = 0.51), +0.96 pp above PTQ
  (p = 1·10⁻⁴).** The shift towards "no person" disappears (−0.07 instead of −0.35) and the noise drops to the level of
  27/28 (mean |Δ gap| 0.44 vs 0.65); per person-size group the QAT model matches its float model (< 2 %: 0.579 = float,
  PTQ 0.500). **43 is the most accurate EdgeDCNet on the device: 0.8641 on the ESP32-S3**, +0.39 pp over 38 PTQ (0.8602,
  p = 0.27) and +0.86 pp over 28 (0.8557, p = 0.026), at the same 42.9 ms and 103 KB arena.
* **For 38, QAT changes nothing:** INT8 0.8602 = PTQ, the same shift (−0.46) and noise; only the operating point moves
  slightly (< 2 % persons 0.558 vs PTQ 0.531). Why QAT removes the shift for one FitNets student and not for the other
  is not explained (one non-deterministic run each; the shift is already present in the 44 QAT Keras model, so the
  fake-quantization training settled on it).
* **QAT conclusion for the thesis:** QAT is not needed where PTQ is already lossless (12b, 24: no gain), but it is the
  remedy where PTQ loses accuracy (40: −1.10 pp → −0.14 pp); the per-layer check predicted this (the error came from
  the network's sensitivity, not from the ranges). It still does not work every time (38/44).

## ESP32-S3 measurements

**Units (unified 2026-12-23, after the mentor's review):** sizes are given in bytes (B) or in decimal kilobytes,
**1 KB = 1,000 B** (1 MB = 10⁶ B); binary units are not used (1 KiB = 1,024 B would make, e.g., the 79,832 B file of
09 "78.0 KiB" instead of "79.8 KB"). Columns: **arena** = RAM for inference (TFLM tensor arena, activations and scratch
buffers), **`.tflite`** = model size in flash. Checked for 09 (`int8_mcu_espnn.json`): `.tflite` 79,832 B ≈ 79.8 KB,
arena 85,148 B ≈ 85.1 KB in internal SRAM – as in the tables here and in the e-mail to the mentor (the review read the
two columns of the e-mail the other way round).

**Whole-application memory (2026-12-23, firmware "vww_bench 5", `idf.py size`, `results/firmware/size_*.json`).**
Besides the arena and the model, the application itself:

| Build | App image in flash (code + rodata) | Static internal RAM (.text in IRAM + .data + .bss + vectors) | Internal RAM (DIRAM) total |
|---|---:|---:|---:|
| ESP-NN | 531,031 B (code 384,348 + data 66,636 + headers) | 88,087 B | 341,760 B |
| TFLM reference | ≈ 448 KB (.bin 448,112 B; code 301,624 + data 66,332 + headers) | 87,759 B | 341,760 B |

Flash use of a deployment = app image + model partition (the `.tflite` behind a 64-byte header), e.g. 43:
531,031 + 87,384 ≈ 618 KB of 16 MB. Internal RAM = static 88 KB + heap; the arena (103 KB for 27/28/38/40/43) is taken
from the heap, and the firmware leaves 24 KB of internal heap free (`kInternalReserve`). From vww_bench 5 on, INFO
also reports the heap totals, the lowest free internal heap since boot (`heap_internal_min_free`, i.e. the peak use
including the arena and the Invokes) and the free stack of the main task, so the run JSONs carry the whole-application
RAM use; to be measured on the next board runs. Timing: the tables give both the bench latency (50 consecutive
`Invoke()` after a warm-up) and the mean `Invoke()` inside the per-image loop (~0.5 ms higher, colder caches); the
per-image JSONs also hold the preprocessing and postprocessing times.

Firmware `vww_bench 3` (ESP-IDF v5.5.6, esp-tflite-micro 1.4.4, esp-nn 1.6.0), ESP32-S3 N16R8 at 240 MHz, model
memory-mapped from the flash partition, `scripts/mcu_run.py` over the USB-UART bridge at 2 Mbaud. Every test image
is sent as raw uint8 pixels; the board quantizes it (INT8) or converts it to float (FP32) and returns the raw outputs,
which are compared image by image with the same `.tflite` in the PC interpreter (`*_pc_outputs.csv`). Latency
(bench) = mean of 50 consecutive `Invoke()` after one warm-up; per-image values are means over the 8,059 test images.

| Model | Format | Kernels | Test acc. | Same decision as PC | Identical outputs as PC | Invoke (bench) | Invoke (per image) | Arena used | Arena in | `.tflite` |
|-------|--------|---------|----------:|------:|------:|------:|------:|------:|------|------:|
| 09 (stem 8 + ch 8…128) @96 | INT8 | ESP-NN | 0.8147 | 8059 / 8059 | 8041 / 8059 (max 1 LSB) | 23.37 ms | 23.91 ms | 85,148 B | internal SRAM | 79,832 B |
| 10 (09 + 6×6 internal res.) @96 | INT8 | ESP-NN | 0.8166 | 8059 / 8059 | 8048 / 8059 (max 1 LSB) | 28.11 ms | 28.67 ms | 85,052 B | internal SRAM | 80,704 B |
| 12b (09 + Hinton KD T = 4) @96 | INT8 | ESP-NN | 0.8264 | 8058 / 8059 | 8031 / 8059 (max 1 LSB) | 23.36 ms | 23.93 ms | 85,148 B | internal SRAM | 82,120 B |
| **28 (block 2 stride 1 + KD) @96** | INT8 | ESP-NN | **0.8557** | 8059 / 8059 | 8021 / 8059 (max 1 LSB) | **42.79 ms** | 43.36 ms | **103,308 B** | internal SRAM | 82,936 B |
| 27 (block 2 stride 1, CE) @96 | INT8 | ESP-NN | 0.8348 | 8059 / 8059 | 8052 / 8059 (max 1 LSB) | 42.79 ms | 43.36 ms | 103,308 B | internal SRAM | 80,704 B |
| **38 (FitNets stage 2, no KD) @96** | INT8 | ESP-NN | **0.8602** | 8059 / 8059 | 8045 / 8059 (max 1 LSB) | **42.79 ms** | 43.36 ms | **103,308 B** | internal SRAM | 82,936 B |
| 40 (FitNets 1×1, no KD) @96 | INT8 | ESP-NN | 0.8547 | 8059 / 8059 | 8046 / 8059 (max 1 LSB) | 42.81 ms | 43.38 ms | 103,308 B | internal SRAM | 83,440 B |
| **40 deploy** (Rescaling folded, MaxPool head) @96 | INT8 | ESP-NN | 0.8548 | 8059 / 8059 | 8048 / 8059 (max 1 LSB) | **29.34 ms** | 29.84 ms | 103,196 B | internal SRAM | 84,008 B |
| **09 deploy** (Rescaling folded) @96 | INT8 | ESP-NN | 0.8147 | 8059 / 8059 | 8041 / 8059 (max 1 LSB) | **13.48 ms** | 13.98 ms | 85,036 B | internal SRAM | 80,520 B |
| **43 (40 + QAT) @96** | INT8 QAT | ESP-NN | **0.8641** | 8058 / 8059 | 8049 / 8059 (max 1 LSB) | **42.86 ms** | 43.39 ms | **103,276 B** | internal SRAM | 87,320 B |
| 44 (38 + QAT) @96 | INT8 QAT | ESP-NN | 0.8603 | 8058 / 8059 | 8049 / 8059 (max 1 LSB) | 42.86 ms | 43.39 ms | 103,276 B | internal SRAM | 86,824 B |
| **47 (40 deploy + QAT) @96** | INT8 QAT | ESP-NN | **0.8636** | 8059 / 8059 | 8047 / 8059 (max 1 LSB) | **29.28 ms** | 29.83 ms | **103,244 B** | internal SRAM | 88,224 B |
| 48 (40 without b1, depth pruning) deploy @96 | INT8 | ESP-NN | 0.8465 | 8059 / 8059 | 8055 / 8059 (max 1 LSB) | **23.91 ms** | 24.36 ms | 102,748 B | internal SRAM | 82,536 B |
| **52 (49 deploy + QAT, without b1) @96** | INT8 QAT | ESP-NN | **0.8686** | 8059 / 8059 | 8049 / 8059 (max 1 LSB) | **23.92 ms** | 24.45 ms | **102,796 B** | internal SRAM | 88,440 B |
| **61 (52 with seed 26) @96** | INT8 QAT | ESP-NN | **0.8639** | 8059 / 8059 | 8043 / 8059 (max 1 LSB) | **23.92 ms** | 24.45 ms | **102,796 B** | internal SRAM | 88,440 B |
| **54 (53 deploy + QAT, without b1 and b3) @96** | INT8 QAT | ESP-NN | **0.8548** | 8059 / 8059 | 8049 / 8059 (max 1 LSB) | **18.30 ms** | 18.84 ms | **105,340 B** | internal SRAM | 85,240 B |
| **57 (55 deploy + QAT, without b1, fewer channels) @96** | INT8 QAT | ESP-NN | **0.8583** | 8059 / 8059 | 8045 / 8059 (max 1 LSB) | **21.79 ms** | 22.10 ms | **100,492 B** | internal SRAM | 60,272 B |
| Teacher MobileNetV2 1.0 @160 | INT8 | ESP-NN | 0.9309 | 8059 / 8059 | 8058 / 8059 (max 1 LSB) | 660.59 ms | 661.23 ms | 942,092 B | PSRAM | 2,719,536 B |
| 28 @96 | FP32 | TFLM reference (float) | – (bench only) | 1 / 1 | max diff 2.7·10⁻⁶ | 813.03 ms | – | 318,456 B | PSRAM | 169,692 B |
| 28 @96 | INT8 | TFLM reference | – (bench only) | 1 / 1 | 1 / 1 | 2,566.59 ms | – | 87,932 B | internal SRAM | 82,936 B |
| 52 @96 | INT8 QAT | TFLM reference | – (bench only) | 1 / 1 | 1 / 1 | 2,382.80 ms | – | 87,436 B | internal SRAM | 88,440 B |
| Teacher MobileNetV2 1.0 @160 | INT8 | TFLM reference | – (bench only) | 1 / 1 | 1 / 1 | 67,973.5 ms | – | 914,716 B | PSRAM | 2,719,536 B |

**09, INT8, ESP-NN (2026-12-11).**

* **The board reproduces the PC exactly in decisions:** same prediction on all 8,059 images, identical metrics
  (accuracy 0.8147, ROC AUC 0.8925). The raw int8 outputs are identical on 8,041 images and differ by 1 LSB on 18:
  ESP-NN's optimized kernels round some intermediate requantizations differently from the TFLite reference kernels on
  the PC; none of these differences changes a decision.
* **Latency 23.4 ms per inference** (bench, std 7 µs: practically deterministic), i.e. ~43 inferences/s. The
  per-image `Invoke` inside the test loop is 0.5 ms slower (23.9 ms): after each UART receive the caches are cold.
* **Arena 85.1 KB in internal SRAM** (of 256 KB reserved). This is ~1.9× the largest single activation estimated
  earlier (~45 KB): TFLM keeps the input and output of a layer alive at the same time (e.g. 48×48×8 + 48×48×16 int8
  after the stem / first block) plus scratch buffers.
* **The whole loop is dominated by the transfer, not by the model:** 170 ms per image in total, of which 139 ms are
  the UART receive of the 27,648-byte image (≈ 2 Mbaud line rate), 5.5 ms the rest of the round trip, 1.2 ms the
  uint8 → int8 preprocessing and 0.04 ms the postprocessing. On a device with a camera only preprocessing,
  inference and postprocessing would remain (~25 ms).
* Reference point (different MCU and smaller model, not directly comparable): the author's EdgeDCNet9Q @96 on an
  Arduino Nano 33 BLE Sense (Cortex-M4F 64 MHz, CMSIS-NN): 137.5 ms, 64.3 KB arena, 36.2 KB model.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25/int8_mcu_espnn{.json,_outputs.csv}`.

**10, INT8, ESP-NN (2026-12-11).**

* Same decisions as the PC on all 8,059 images (accuracy 0.8166); raw outputs identical on 8,048, 1 LSB on 11.
  The `REDUCE_MAX` head (GMP over the 6×6 map) runs correctly in TFLM.
* **Latency 28.1 ms vs 23.4 ms for 09: +4.7 ms (+20 %)** for +37 % MACs (2.64 M vs 1.93 M). Blocks 8–9 at 6×6
  are mostly 1×1 convolutions with 64–128 channels; a plausible explanation (not profiled per layer) is that ESP-NN
  runs these wide layers more efficiently per MAC than the early, narrow high-resolution layers.
* **Arena unchanged** (85.1 KB, even 96 B smaller): the peak is set by the early high-resolution layers, not by
  the 6×6 maps. Model size +0.9 KB.
* Cost–benefit against 09 on the board: +20 % latency for +0.19 pp test accuracy in INT8 (in the noise; the float
  recall advantage is lost in quantization, see the PTQ analysis). This confirms the decision to keep 09 as the base.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_res6_96_seed25/int8_mcu_espnn{.json,_outputs.csv}`.

**12b, INT8, ESP-NN (2026-12-11).**

* **The KD gain holds on the board:** accuracy 0.8264 vs 0.8147 for 09 on the same firmware (+1.17 pp), at the same
  latency (23.36 vs 23.37 ms) and the same arena (85,148 B): distillation changes only the weights, the graph is 09's.
* Raw outputs identical to the PC on 8,031 images, 1 LSB on 28 (more than for 09: 18, the KD model's activation
  ranges are wider). **One decision differs** (image 1340, no person): PC outputs (0, −1) → no person, board
  (0, 0) → a tie, which the common rule resolves to the higher class index (person), so it becomes a false
  positive (accuracy −0.01 pp: 0.82653 on the PC, 0.82641 on the board). The float model is on the correct side (logit gap
  0.94), but the INT8 model on the PC is already at the boundary (gap 1 output step = 0.071). Such
  boundary cases are expected when ESP-NN and the reference kernels round differently by 1 LSB; ties at the coarse
  output scale make them visible.

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_vkd_96_seed25/int8_mcu_espnn{.json,_outputs.csv}`.

**Teacher MobileNetV2 1.0 @160, INT8, ESP-NN (2026-12-12).**

* **Same decisions as the PC on all 8,059 images** (accuracy 0.9309, ROC AUC 0.9760, confusion matrix identical);
  raw outputs identical on 8,058, 1 LSB on one image. The 2.7 MB model runs memory-mapped from flash without
  problems.
* **Latency 660.6 ms per inference** (bench, std 4 µs), ~1.5 inferences/s. Against the students on the same
  firmware: **28× slower than 09/12b** (23.4 ms), with a 34× larger model (2.72 MB vs 80 KB) and an 11× larger arena.
* **Arena 942 KB – does not fit the internal SRAM** (largest free internal block 287 KB), so it is placed in the
  8 MB octal PSRAM (7 MB reserved). The students' 85 KB arena stays in internal SRAM. Part of the teacher's latency is
  likely the PSRAM access for activations (not separated here; a forced-PSRAM run of a student would measure it).
* Per image in the test loop: 1,055 ms in total, of which 661 ms inference, 386 ms the UART receive of the
  76,800-byte image, 3.5 ms preprocessing; the whole test took 2.4 h.
* **For the thesis:** this is the accuracy–cost trade-off that distillation has to bridge. The teacher is 10.4 pp
  more accurate than 12b in INT8 (0.9309 vs 0.8264) but needs 28× the time and does not fit the internal memory;
  12b keeps 1.17 pp of the gain over 09 at zero cost on the device.

Files: `results/teacher_mobilenetv2_160_seed25/int8_mcu_espnn{.json,_outputs.csv}`.

**Deployment summary (2026-12-19): the main models on the ESP32-S3.** Test accuracy on the full test split
(8,059 images; INT8 rows measured on the board, identical to the PC; the FP32 row: accuracy of the FP32 `.tflite` on
the PC, which equals Keras, latency and RAM from the board bench). Latency = mean of 50 consecutive `Invoke()`. RAM =
tensor arena (all intermediate activations and scratch buffers; the weights stay in flash and are read from there).
Flash = size of the `.tflite` model.

| Model | Format, kernels | Test acc. | Latency | RAM (tensor arena) | Arena in | Flash (model) |
|---|---|---:|---:|---:|---|---:|
| 09 (first modified EdgeDCNet9) | INT8, ESP-NN | 0.8147 | 23.37 ms | 85,148 B | internal SRAM | 79,832 B |
| 27 (block 2 stride 1, CE) | INT8, ESP-NN | 0.8348 | 42.79 ms | 103,308 B | internal SRAM | 80,704 B |
| 28 (27 + Hinton KD) | INT8, ESP-NN | 0.8557 | 42.79 ms | 103,308 B | internal SRAM | 82,936 B |
| 38 (27 + FitNets start, no KD) | INT8, ESP-NN | **0.8602** | 42.79 ms | 103,308 B | internal SRAM | 82,936 B |
| 40 (27 + FitNets start with a 1×1 regressor, no KD; float 0.8657) | INT8, ESP-NN | 0.8547 | 42.81 ms | 103,308 B | internal SRAM | 83,440 B |
| **43 = 40 + QAT** | INT8 (QAT), ESP-NN | **0.8641** | 42.86 ms | 103,276 B | internal SRAM | 87,320 B |
| **40 deploy** (Rescaling folded, MaxPool head; PTQ) | INT8, ESP-NN | 0.8548 | **29.34 ms** | 103,196 B | internal SRAM | 84,008 B |
| **09 deploy** (Rescaling folded; PTQ) | INT8, ESP-NN | 0.8147 | **13.48 ms** | 85,036 B | internal SRAM | 80,520 B |
| **47 = 40 deploy + QAT** (main model until 2026-12-24) | INT8 (QAT), ESP-NN | **0.8636** | **29.28 ms** | 103,244 B | internal SRAM | 88,224 B |
| 48 = 40 without block b1 (depth pruning, CE fine-tuning; PTQ, float 0.8540) | INT8, ESP-NN | 0.8465 | **23.91 ms** | 102,748 B | internal SRAM | 82,536 B |
| **★ 52 = 40 without block b1 (depth pruning, KD fine-tuning), deploy + QAT (main model)** | INT8 (QAT), ESP-NN | **0.8686** | **23.92 ms** | 102,796 B | internal SRAM | 88,440 B |
| 61 = 52 with seed 26 (INT8, four seeds 52 / 61 / 70 / 74: **0.8634 ± 0.0040**) | INT8 (QAT), ESP-NN | 0.8639 | **23.92 ms** | 102,796 B | internal SRAM | 88,440 B |
| **54 = 40 without blocks b1 and b3 (KD fine-tuning), deploy + QAT (fast option; INT8, four seeds 54 / 76 / 78 / 80: 0.8581 ± 0.0027)** | INT8 (QAT), ESP-NN | **0.8548** | **18.30 ms** | 105,340 B | internal SRAM | 85,240 B |
| **57 = 40 without block b1, channel pruning (15,106 parameters, KD fine-tuning), deploy + QAT (smallest; four seeds, INT8: 0.8562 ± 0.0044)** | INT8 (QAT), ESP-NN | **0.8583** | **21.79 ms** | 100,492 B | internal SRAM | **60,272 B** |
| 28 | FP32, TFLM reference | 0.8563 | 813.03 ms | 318,456 B | PSRAM | 169,692 B |
| 28 | INT8, TFLM reference (no ESP-NN) | 0.8557 | 2,566.59 ms | 87,932 B | internal SRAM | 82,936 B |
| 52 | INT8 (QAT), TFLM reference (no ESP-NN) | 0.8686 | 2,382.80 ms | 87,436 B | internal SRAM | 88,440 B |
| Teacher MobileNetV2 1.0 @160 | INT8, ESP-NN | 0.9309 | 660.59 ms | 942,092 B | PSRAM | 2,719,536 B |

**Reference build (TFLM reference kernels, `firmware/build_ref`): 28 in FP32 and INT8, teacher in INT8 (2026-12-15/16).**

The same `.tflite` files as above, run by the portable C++ kernels of TFLM instead of Espressif's ESP-NN (which only
accelerates int8). `--bench-only`: one image (compared with the PC) plus 1 warm-up and 50 timed `Invoke()`; the
accuracy of these files is known from the PC (FP32 `.tflite` = Keras; INT8 identical decisions on the ESP-NN build), so
no full test runs were made (a full teacher test at 68 s per image would take ~6.5 days). 50-image smoke tests of 28
were run by the user before the benchmarks (not recorded). The single bench image matches the PC (FP32: max |diff|
2.7·10⁻⁶; INT8: identical outputs).

| | 28 FP32, reference | 28 INT8, reference | 28 INT8, ESP-NN | Teacher INT8, reference | Teacher INT8, ESP-NN |
|---|---:|---:|---:|---:|---:|
| Latency (bench) | 813 ms | 2,567 ms | **42.8 ms** | 67,974 ms | 660.6 ms |
| Arena | 318,456 B (PSRAM) | 87,932 B (internal) | 103,308 B (internal) | 914,716 B (PSRAM) | 942,092 B (PSRAM) |
| `.tflite` | 169,692 B | 82,936 B | 82,936 B | 2,719,536 B | 2,719,536 B |

* **On the device, quantization pays off only together with the optimized kernels.** For 28: FP32 → INT8 with ESP-NN
  is **19× faster** (813 → 42.8 ms), but INT8 with the reference kernels is **3.2× slower than FP32** (2,567 ms). The
  generic TFLM int8 kernels requantize every output with a 64-bit fixed-point multiply, rounding and shifts and add
  the zero-point offsets in plain loops, while the ESP32-S3 has a single-precision FPU that does float
  multiply-accumulate cheaply; the same effect was seen on the laptop (x86 reference kernels, INT8 slower than FP32).
  The whole speed-up comes from ESP-NN (SIMD / PIE instructions): **60× for 28 and 103× for the teacher** over the
  reference int8 kernels.
* **Memory: INT8 is what makes 28 fit the internal SRAM.** The FP32 arena (318 KB, 4-byte activations) exceeds the
  ~260 KB available internally and goes to PSRAM; the INT8 arena is 88–103 KB. ESP-NN needs ~15 KB more scratch than
  the reference kernels (103,308 vs 87,932 B for 28; for the teacher the reference build is 27 KB smaller). Flash:
  INT8 2.05× smaller for 28 (weights 4× smaller, the graph and quantization metadata are a larger share of a small
  model).
* **Teacher vs student under the same kernels:** 26× (reference) and 15× (ESP-NN) slower than 28. ESP-NN gains more
  on the teacher (103× vs 60×), whose time is dominated by wide 1×1 convolutions that vectorize well.
* **The main model 52 on the reference kernels (2026-12-26):** 2,382.8 ms against 23.92 ms with ESP-NN, **99.6×** (28:
  60×); arena 87,436 vs 102,796 B, so ESP-NN needs 15,360 B more. The bench image gives the same output as the PC.
* **The latency work of this thesis pays off only with ESP-NN.** From 28 to 52 (deployment form, block b1 removed) the MACs
  fall by 6 % (5.28 → 4.97 M). The reference build gets 7 % faster (2,567 → 2,383 ms), the ESP-NN build 44 % (42.79 →
  23.92 ms). On the plain C++ kernels the time follows the MACs; with ESP-NN it is set by the operators and layer shapes
  that the fast kernels do not handle well, and those are what was removed. (Two network shapes only.)
* **For the thesis (28):** FP32 on the reference kernels 813 ms, 318 KB arena in PSRAM, 170 KB model → INT8 PTQ with
  ESP-NN 42.8 ms, 103 KB arena in internal SRAM, 83 KB model, at −0.06 pp accuracy (0.8563 → 0.8557).

Files: `results/edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed25/{fp32,int8}_mcu_ref_bench.json`,
`results/teacher_mobilenetv2_160_seed25/int8_mcu_ref_bench.json`.

## Timing (ms per image)

Measured per image and per stage, so the pure inference time is separate from data handling:

* **load**: reading the raw image (laptop disk);
* **data transfer**: on the MCU, receiving the image over UART incl. CRC (rx) and the rest of the round trip (link);
  on the PC, copying into and out of the interpreter;
* **preprocess**: uint8 pixels → int8 input tensor (on the MCU, done by the board);
* **inference**: `Invoke()` only;
* **postprocess**: dequantize outputs, softmax, decision.

MCU "inference (bench)" is the mean of N consecutive `Invoke()` calls after one warm-up (the headline latency);
the per-image values are means over the test images. PC values describe the laptop, not the target.

| Model | Format | Where | Kernels | Load | Data transfer | Preprocess | Inference | Inference (bench) | Postprocess | Arena (B) | Arena in |
|-------|--------|-------|---------|-----:|--------------:|-----------:|----------:|------------------:|------------:|----------:|----------|
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ, calib v1 | PC | TFLite ref | – | – | – | – | – | – | – | – |
| Teacher MobileNetV2 1.0 @160 | FP32 | PC | TFLite ref | 0.059 | 0.039 | 0.209 | 87.08 | – | 0.059 | – | – |
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ | PC | TFLite ref | 0.890 | 0.021 | 0.211 | 93.38 | – | 0.062 | – | – |
| Teacher MobileNetV2 1.0 @160 | INT8 PTQ | ESP32-S3 | ESP-NN | 1.180 | 389.43 (rx 385.62 + link 3.81) | 3.463 | 661.23 | 660.59 ± 0.004 | 0.058 | 942,092 | PSRAM |
| EdgeDCNet9 stem 8 + ch 8…128 @96 | FP32 | PC | TFLite ref | 0.014 | 0.006 | 0.067 | 1.854 | – | 0.012 | – | – |
| EdgeDCNet9 stem 8 + ch 8…128 @96 | INT8 PTQ | PC | TFLite ref | 0.050 | 0.004 | 0.071 | 2.181 | – | 0.014 | – | – |
| EdgeDCNet9 stem 8 + ch 8…128 @96 | INT8 PTQ | ESP32-S3 | ESP-NN | 0.158 | 144.65 (rx 139.18 + link 5.48) | 1.156 | 23.91 | 23.37 ± 0.007 | 0.043 | 85,148 | internal SRAM |
| EdgeDCNet9 … + 6×6 internal res. @96 (10) | FP32 | PC | TFLite ref | 0.327 | 0.015 | 0.098 | 3.813 | – | 0.024 | – | – |
| EdgeDCNet9 … + 6×6 internal res. @96 (10) | INT8 PTQ | PC | TFLite ref | 0.019 | 0.005 | 0.096 | 3.298 | – | 0.017 | – | – |
| EdgeDCNet9 … + 6×6 internal res. @96 (10) | INT8 PTQ | ESP32-S3 | ESP-NN | 0.153 | 144.47 (rx 139.33 + link 5.14) | 1.157 | 28.67 | 28.11 ± 0.004 | 0.043 | 85,052 | internal SRAM |
| EdgeDCNet9 (09) + KD T=4 @96 (12b) | FP32 | PC | TFLite ref | 0.019 | 0.007 | 0.094 | 2.393 | – | 0.013 | – | – |
| EdgeDCNet9 (09) + KD T=4 @96 (12b) | INT8 PTQ | PC | TFLite ref | 0.019 | 0.005 | 0.096 | 2.802 | – | 0.017 | – | – |
| EdgeDCNet9 (09) + KD T=4 @96 (12b) | INT8 PTQ | ESP32-S3 | ESP-NN | 0.158 | 145.33 (rx 139.75 + link 5.58) | 1.156 | 23.93 | 23.36 ± 0.006 | 0.043 | 85,148 | internal SRAM |

The INT8 teacher PC run with calibration v1 was made before the per-stage timing existed (189 ms/image in total, all
stages together, under other load); its stage split is not measured. PC: data transfer = copy into and out of the
interpreter; load = reading the image from the cached array (the teacher's 160×160 array is memory-mapped, hence the
occasional disk reads). Means over the 8,059 test images.

## Benchmark results (published numbers for Visual Wake Words, collected 2026-12-12)

Published VWW results for comparison with our models. Collected from the papers' text and tables; **many papers show
their VWW accuracies only in figures** (VWW paper Fig. 3, MCUNet Fig. 9, MCUNetV2 Fig. 7, MLPerf Tiny Fig. 5), and those
values are not copied here. The "Source status" column says how each number was obtained. Full references and links:
`references.md`.

**Comparability.** Our test split is COCO 2014 *minival* (8,059 images, person label = a person box > 0.5 % of the
image), the standard split of the VWW paper. Chowdhery et al. and RNNPool evaluate on the same 8k images. MLPerf Tiny
uses a differently labelled and preprocessed set (persons > 2.5 % of the image, and its test images overlap the
training set, mlcommons/tiny issue #135); MicroNets, TI and Silicon Labs use yet other splits. Numbers from different
splits, resolutions (often not stated) and devices are reference points, not a ranking. Wake Vision estimates the
VWW label error rate at **7.8 %**, which limits the meaning of differences of a few tenths of a percent at the top.

### Published models

| Source | Model | Input | Accuracy | Params / size | MACs | Memory (peak RAM) | Device, latency | Split | Source status |
|---|---|---|---:|---|---:|---|---|---|---|
| Chowdhery et al. 2019 (VWW paper) | MobileNetV1 0.25, MobileNetV2 0.35, MNasNet 0.35 (QAT int8) | 96–224 | "> 85 %" for all three; "85–90 %" under 250 KB | 208 KB / 290 KB / 400 KB (8-bit) | < 60 M (constraint) | ≤ 250 KB | MbV1 0.25 on STM32F746 (CMSIS-NN): ~1.3 s (conv layers) | COCO minival 8k (= ours) | text; per-model values only in Fig. 3 |
| Saha et al. 2020 (RNNPool), Table 2 | MobileNetV2-0.35x (VWW SOTA baseline) | not stated (sweep 96–224) | **90.20 %** | 296 K params | 53.2 M | ~250 KB | – | 8k val (= minival) | table, verbatim |
| same | MobileNetV2-0.35x + last-layer RNNPool | not stated | **91.14 %** | 300 K | 53.4 M | – | – | same | table |
| same | MobileNetV2-RNNPool (RNNPoolLayer + last layer) | not stated | 89.65 % | 259 K | 37.9 M | 33.68 KB (text) | – | same | table + text |
| same | Average / max pooling replacing the first layers | not stated | 86.85 % / 86.92 % | 255 K | 31.9 M | – | – | same | table |
| Banbury et al. 2021 (MicroNets), Table 4 | MicroNet-VWW-1 | grayscale (160×160 for medium MCU) | 88.03 % | flash 833 KB | 68 M (135.9 Mops) | 285.3 KB | STM32F746ZG: 1.133 s | COCO 2014 train/val (82,783 / 40,504) | table, verbatim |
| same | MicroNet-VWW-3 | grayscale | 86.44 % | flash 458 KB | 22.6 M (45.2 Mops) | 133.7 KB | STM32F746ZG: 0.467 s | same | table |
| same | MicroNet-VWW-4 | grayscale | 82.49 % | flash 416 KB | 18.9 M (37.7 Mops) | 118.7 KB | STM32F746ZG: 0.310 s | same | table |
| same | MicroNet-VWW-2 | grayscale 50×50 | 78.1 % | flash 230 KB | 2.65 M (5.3 Mops) | 69.5 KB | STM32F446RE: 0.181 s; F746ZG: 0.079 s | same | table |
| same (cited) | TFLM person detection example | grayscale | 76 % | flash 294 KB | – | 82.3 KB | F746ZG: 0.108 s | same | table |
| same (cited) | ProxylessNAS (VWW challenge 2019 winner) / MSNet | not stated | 94.6 % / 95.13 % | flash 309 / 264 KB | – | 349.8 / 413.0 KB | STM32F767ZI: 7.5 / 8.5 s | not stated | table; evaluation set unclear |
| Banbury et al. 2021 (MLPerf Tiny) | MobileNetV1 0.25 reference | 96×96 | "about 86 %"; closed-division target **80 %** | 325 KB (TFLM) | – | – | NUCLEO-L4R5ZI (Fig. 5 only) | MLPerf preprocessed COCO 2014 test | text, verbatim |
| Lin et al. 2020 (MCUNet) | TinyNAS + TinyEngine vs MobileNetV2 / ProxylessNAS on TFLM | not stated | "higher accuracy" | – | – | 3.7× smaller peak | STM32F746: 2.4–3.4× faster | not stated | text; values only in Fig. 9 |
| Lin et al. 2021 (MCUNetV2) | patch-based inference | not stated (96–256 search space) | **> 90 %** | – | – | **< 32 kB SRAM** | low-end MCU (e.g. STM32F410) | not stated | text; values only in Fig. 7 |
| Silicon Labs MLTK (docs) | MobileNetV1 0.25 | 96×96 | float 85.4 % (AUC 0.931), int8 85.0 % (AUC 0.928) | `.tflite` 334 KB | 7.49 M | 156.5 KB runtime | EFR32xG24 78 MHz + MVP accelerator: 123 ms | "COCO14 train + val combined" | vendor docs |
| TI Tiny ML ModelZoo (docs) | MobileNetV1 0.25 | 96×96 | float 84.7 %, QAT 85.1 % (val); int8 84.1 % | ~214 K params | – | RW 81 KB | AM13E230 (Cortex-M33 + NPU): 48.7 ms | COCO 2017 val (5,000) | vendor docs, partly from a summary |
| STMicroelectronics (case study) | MobileNetV1 0.25 / MobileNetV2 0.35 | 96×96 / 128×128 | 85 % / 91 % | 214 KB weights (MbV1) | – | 40 KB activations (MbV1) | STM32H747 400 MHz: 36 ms / ~110 ms | "COCO subset" | search-result snippet only (page did not load) – verify |

Wake Vision (Banbury et al., arXiv 2405.00892, v6) also retrains several TinyML models on VWW and reports their VWW
test accuracy (Table 8; mean ± std over runs), e.g. MobileNetV2-0.25 88.3 %, MCUNet-320kB 86.0 %, MCUNet-5fps 82.6 %,
MCUNet-10fps 80.8 %, MicroNets vww3 77.6 % / vww4 76.5 % / vww2 70.6 %, ColabNAS (7–45 KB flash) 70.7–77.3 %. These
values came from a tool summary of the HTML page, not from a verbatim read: **verify against the PDF before citing**.

### Our models in this context (same test split as Chowdhery et al. and RNNPool)

| Model | Input | Test acc. (float) | Test acc. (INT8, ESP32-S3) | Deployed params | MACs | Arena | ESP32-S3 latency (ESP-NN) |
|---|---|---:|---:|---:|---:|---:|---:|
| EdgeDCNet9 original (03) | 96×96 | 0.7593 | – | 11,366 | ~0.9 M | – | – |
| 09 (BN, stem 8, channels 8…128) | 96×96 | 0.8170 | 0.8147 | 37,354 | 1.93 M | 85.1 KB | 23.4 ms |
| 12b (09 + Hinton KD, T 4, α 0.9) | 96×96 | 0.8295 | 0.8264 | 37,354 | 1.93 M | 85.1 KB | 23.4 ms |
| 20 (09 + TAKD via asistent cnn + KD) | 96×96 | 0.8278 | – | 37,354 | 1.93 M | – | – |
| 27 (09, block 2 stride 1, CE) | 96×96 | 0.8378 | – | 37,354 | 5.28 M | ~145 KB (est.) | – |
| **28 (27 + Hinton KD)** | 96×96 | **0.8563** | **0.8557** | 37,354 | 5.28 M | 103.3 KB | 42.8 ms |
| asistent cnn (16, teacher assistant) | 96×96 | 0.8564 | – | 304,594 | ~41 M | – | – |
| asistent ds (17, teacher assistant) | 96×96 | 0.8470 | – | 293,890 | ~21 M | – | – |
| asistent cnn + KD (18, distilled teacher assistant) | 96×96 | 0.8791 | – | 304,594 | ~41 M | – | – |
| Teacher MobileNetV2 1.0 | 160×160 | 0.9339 | 0.9309 | ~2.21 M | – | 942 KB (PSRAM) | 660.6 ms |
| MobileNetV2 1.0 (23, same recipe) | 96×96 | 0.9045 | – | ~2.21 M | – | – | – |

**Analysis.**

* **Our teacher is in line with the published state of the art for VWW:** 93.4 % at 160×160 with 2.2 M parameters,
  against 90–91 % for MobileNetV2-0.35x (~300 K parameters, RNNPool) and the 94.6–95.1 % reported for the 2019
  challenge entries (ProxylessNAS, MSNet; evaluation set not stated in MicroNets).
* **The student sits in a much smaller size class than the usual references.** The MLPerf Tiny / vendor reference
  MobileNetV1 0.25 @96 reaches ~84–86 % with ~210 K parameters and 7.5 M MACs; 12b reaches 82.95 % (82.64 % INT8 on
  the ESP32-S3) with **37 K parameters (~1/6) and 1.93 M MACs (~1/4)**. The closest published point in computation,
  MicroNet-VWW-2 (2.65 M MACs, grayscale 50×50), reports 78.1 %; the TFLM person-detection example 76 %.
* **The goal of 85 % for EdgeDCNet** (2026-12-12) means reaching the MobileNetV1-0.25 reference accuracy at a
  fraction of its size: +2.05 pp over 12b in float.
* The ~290 K-parameter "assistant" planned for teacher-assistant distillation is the size of MobileNetV2-0.35x,
  which the literature puts at ~90 % on this split (resolution not stated in RNNPool's table; likely above 96×96).
  At 96×96 a lower value (~86–88 %) is the realistic expectation.
