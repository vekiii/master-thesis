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
├── src/         shared Python code (tf_keras): input pipeline, augmentation, models, resumable training, metrics,
│                INT8 TFLite conversion/evaluation
├── scripts/     laptop-side scripts: evaluation cache, INT8 conversion, PC interpreter evaluation, MCU runner
├── firmware/    ESP-IDF project for the ESP32-S3: TFLM + ESP-NN benchmark firmware (see firmware/README.md)
├── results/     machine-readable results, one folder per trained model (training.json, int8_pc.json, ...)
└── results.md   human-readable results log (full test-set runs only)
```

### Laptop scripts (project venv, run from the project root)

Step-by-step commands for every part of the project: [guide.md](guide.md).
Literature and reading list: [references.md](references.md); published VWW numbers: [results.md](results.md), "Benchmark results".

| Script | Purpose |
|--------|---------|
| `scripts/prepare_eval_data.py 160 96 [--calib-only]` | once: local cache (`../cache/`) with the test split as uint8 arrays sorted by image_id and the fixed calibration set (1500 train images, 750 person / 750 no person; id list in `calibration/vww_calib_1500.csv`) |
| `scripts/convert_tflite.py <model.keras> ...` | `.tflite` next to the Keras model: fully INT8 PTQ (int8 input/output, fixed 1500-image calibration set) and unquantized FP32 |
| `scripts/strip_names.py <model.tflite> ...` | copy of a `.tflite` without the tensor names (`<model>_nonames.tflite`, about 20 KB smaller, identical outputs) |
| `scripts/pack_weights.py <model.tflite> [--cluster 16]` | packs the weights of clustered 1×1 convolutions (`<model>_packed.tflite`, for the `packed` firmware); `--cluster` groups them first without training, to measure flash / latency / arena |
| `scripts/eval_tflite.py <model.tflite> [--limit 50]` | Python TFLite interpreter (INT8 or FP32) on the test split → `results/<run>/<artifact>_pc.json` + per-image outputs and stage times |
| `scripts/mcu_run.py <model.tflite> [--limit 50]` | same test images on the ESP32-S3 → `results/<run>/<artifact>_mcu_<espnn\|ref\|packed>.json`: per-stage times, bench latency, RAM, output match with the PC |

Data and trained models live on Google Drive, not in the repository:

```
MyDrive/master_rad/
├── data/vww_160/   train/ val/ test/ TFRecord shards (160×160 JPEG), vww_metadata.csv.gz, dataset_summary.json
├── data/vww_96/    x_/y_/id_{train,val,test}.npy (96×96 raw uint8), vww_metadata.csv.gz, dataset_summary.json
├── models/         Keras models and .tflite files (models/teacher/ from notebook 02)
├── results/<run>/  training.json, training_history.csv, training_curves.png written by the notebooks
└── checkpoints/    resumable training state (can be deleted after a run has finished)
```

## Workflow

1. Training, distillation and compression run in Colab notebooks (free T4 GPU, Drive mounted).
2. Every model version is evaluated first on the laptop (INT8 `.tflite` in the Python TFLite
   interpreter, test split), then the same file runs on the ESP32-S3. The board gets exactly the int8
   input tensors the PC interpreter gets, and its outputs are compared image by image.
3. Each evaluation starts with a 50-image smoke test (not recorded), then the full test split.
   Full runs are logged in [results.md](results.md).

## Notebooks

| # | Notebook | Runtime | Purpose |
|---|----------|---------|---------|
| 01 | [01_prepare_vww.ipynb](notebooks/01_prepare_vww.ipynb) | CPU | Build VWW from COCO 2014 → 160×160 JPEG TFRecords on Drive |
| 01b | [01b_prepare_vww_96.ipynb](notebooks/01b_prepare_vww_96.ipynb) | CPU | Same images/splits, resized from the originals to 96×96 → raw uint8 `.npy` on Drive |
| 02 | [02_train_teacher.ipynb](notebooks/02_train_teacher.ipynb) | T4 GPU | Teacher: MobileNetV2 (ImageNet) fine-tuned on VWW 160×160 |
| 03 | [03_train_edgedcnet9_original.ipynb](notebooks/03_train_edgedcnet9_original.ipynb) | T4 GPU | Student baseline: original EdgeDCNet9 (sigmoid head, binary CE) trained from scratch on VWW 96×96 |
| 04 | [04_train_edgedcnet9_logits.ipynb](notebooks/04_train_edgedcnet9_logits.ipynb) | T4 GPU | Same as 03, one change: Dense(2) logits output + softmax CE |
| 05 | [05_train_edgedcnet9_bn.ipynb](notebooks/05_train_edgedcnet9_bn.ipynb) | T4 GPU | 04 + BatchNorm after every convolution (folded into the convs at conversion) |
| 06 | [06_train_edgedcnet9_bn_rlr.ipynb](notebooks/06_train_edgedcnet9_bn_rlr.ipynb) | T4 GPU | 05 + LR halved after 8 epochs without val-loss improvement (min 1e-5) |
| 07 | [07_train_edgedcnet9_bn_rlr_gap.ipynb](notebooks/07_train_edgedcnet9_bn_rlr_gap.ipynb) | T4 GPU | 06 + GlobalAveragePooling2D head instead of MaxPool2D(3×3) (worse; 06 stays the base) |
| 08 | [08_train_edgedcnet9_bn_rlr_stem8.ipynb](notebooks/08_train_edgedcnet9_bn_rlr_stem8.ipynb) | T4 GPU | 06 + stem with 8 filters (was 3) and ZeroPadding2D(1) before it |
| 09 | [09_train_edgedcnet9_bn_rlr_stem8_ch128.ipynb](notebooks/09_train_edgedcnet9_bn_rlr_stem8_ch128.ipynb) | T4 GPU | 08 + block channels doubled at every downsampling: 8,16,16,32,32,64,64,128,128 |
| 10 | [10_train_edgedcnet9_bn_rlr_stem8_ch128_res6.ipynb](notebooks/10_train_edgedcnet9_bn_rlr_stem8_ch128_res6.ipynb) | T4 GPU | 09 + block 8 stride 1 (last map 6×6 instead of 3×3) + GlobalMaxPooling2D head |
| 11 | [11_teacher_kd_targets.ipynb](notebooks/11_teacher_kd_targets.ipynb) | T4 GPU | KD preparation, run once: K = 32 augmentation views per training image, teacher logits for every view (`src/kd.py`) → `data/kd/` |
| 12 | [12_train_edgedcnet9_kd_hinton.ipynb](notebooks/12_train_edgedcnet9_kd_hinton.ipynb) | T4 GPU | 09 trained with Hinton KD (T = 4, α = 0.9 on the distillation term), teacher views from 11; selected on val CE |
| 12b | [12b_train_edgedcnet9_kd_hinton_valkd.ipynb](notebooks/12b_train_edgedcnet9_kd_hinton_valkd.ipynb) | T4 GPU | as 12, but early stopping / LR plateau on the val KD loss (teacher logits of the clean val images, computed once) |
| 13 | [13_train_edgedcnet9_kd_hinton_T2.ipynb](notebooks/13_train_edgedcnet9_kd_hinton_T2.ipynb) | T4 GPU | as 12b with T = 2 (α = 0.9, selected on the val KD loss) |
| 14 | [14_train_edgedcnet9_kd_hinton_T4_a05.ipynb](notebooks/14_train_edgedcnet9_kd_hinton_T4_a05.ipynb) | T4 GPU | as 12b with α = 0.5 (T = 4, selected on the val KD loss) |
| 15 | [15_train_edgedcnet9_bn_rlr_stem8_ch128_he.ipynb](notebooks/15_train_edgedcnet9_bn_rlr_stem8_ch128_he.ipynb) | T4 GPU | 09 + He initialization (`build_edgedcnet9(init='he')`; depthwise with the true fan_in 9), plain CE |
| 16 | [16_train_asistent_cnn.ipynb](notebooks/16_train_asistent_cnn.ipynb) | T4 GPU | *asistent cnn*: teacher assistant @96, pre-activation residual net with standard 3×3 convs, ~305 k parameters, trained from scratch (`models.build_asistent('cnn')`) |
| 17 | [17_train_asistent_ds.ipynb](notebooks/17_train_asistent_ds.ipynb) | T4 GPU | *asistent ds*: same with depthwise separable blocks (EdgeDCNet style), ~294 k parameters (`models.build_asistent('ds')`) |
| 18 | [18_train_asistent_cnn_kd_hinton.ipynb](notebooks/18_train_asistent_cnn_kd_hinton.ipynb) | T4 GPU | TAKD step 1: *asistent cnn* from scratch with Hinton KD from the MobileNetV2 teacher (T 4, α 0.9, val KD loss, the 32 views of notebook 11) |
| 19 | [19_asistent_kd_targets.ipynb](notebooks/19_asistent_kd_targets.ipynb) | T4 GPU | TAKD step 2: logits of the distilled CNN assistant (18) for the same 32 views per training image and for the clean val images (`kd.array_targets`), run once |
| 20 | [20_train_edgedcnet9_takd_asistent_cnn.ipynb](notebooks/20_train_edgedcnet9_takd_asistent_cnn.ipynb) | T4 GPU | TAKD step 3: EdgeDCNet9 09 from scratch with Hinton KD from the assistant (12b settings: T 4, α 0.9, val KD loss); only the soft labels differ from 12b |
| 21 | [21_teacher_attention_maps.ipynb](notebooks/21_teacher_attention_maps.ipynb) | T4 GPU | Teacher attention maps (attention transfer, Zagoruyko & Komodakis 2017) for the same 32 views and the clean val images: 3 layers resized to the student's 12×12, 6×6, 3×3 (`kd.compute_at_targets`); re-checks the logits of notebook 11; run once |
| 22 | [22_train_edgedcnet9_kd_hinton_at.ipynb](notebooks/22_train_edgedcnet9_kd_hinton_at.ipynb) | T4 GPU | 12b + attention transfer: the student (09, from scratch) also matches the teacher's attention maps, loss + β/2 · AT (β 50); only this term differs from 12b |
| 23 | [23_train_teacher_mobilenetv2_96.ipynb](notebooks/23_train_teacher_mobilenetv2_96.ipynb) | T4 GPU | MobileNetV2 (ImageNet) with the notebook 02 recipe at 96×96 (student's data): how much of the teacher–student gap is resolution; a possible second teacher |
| 24 | [24_qat_edgedcnet9_kd.ipynb](notebooks/24_qat_edgedcnet9_kd.ipynb) | T4 GPU | Quantization-aware training (tfmot, `src/quant.py`) of 12b with the 12b KD loss, from the 12b weights; writes the QAT weights and the INT8 `.tflite` (no calibration set) |
| 25 | [25_train_edgedcnet13_depth.ipynb](notebooks/25_train_edgedcnet13_depth.ipynb) | T4 GPU | 09 + 4 stride-1 blocks at 12×12, 6×6, 3×3 (EdgeDCNet13, 66 K params, 2.61 M MACs, same arena), CE from scratch |
| 26 | [26_train_edgedcnet9_convhead.ipynb](notebooks/26_train_edgedcnet9_convhead.ipynb) | T4 GPU | 09 with a per-position Conv2D(2, 1×1) head and a global max (`head='conv_gmp'`), CE from scratch |
| 27 | [27_train_edgedcnet9_b2s1.ipynb](notebooks/27_train_edgedcnet9_b2s1.ipynb) | T4 GPU | 09 with block 2 at stride 1 (early layers at 48×48, last map 6×6, GMP head; 5.28 M MACs), CE from scratch |
| 28 | [28_train_edgedcnet9_b2s1_kd_hinton.ipynb](notebooks/28_train_edgedcnet9_b2s1_kd_hinton.ipynb) | T4 GPU | Hinton KD (12b recipe: T 4, α 0.9, val KD loss) on the architecture of 27 (block 2 at stride 1), from scratch |
| 29 | [29_train_edgedcnet9_b2s1_kd_hinton_es40.ipynb](notebooks/29_train_edgedcnet9_b2s1_kd_hinton_es40.ipynb) | T4 GPU | Longer KD training of 28: continues its final checkpoint (epoch 148) with early-stopping patience 40 instead of 20 |
| 30 | [30_train_edgedcnet9_b2s1_kd_hinton_seed26.ipynb](notebooks/30_train_edgedcnet9_b2s1_kd_hinton_seed26.ipynb) | T4 GPU | Notebook 28 with a second training seed (26): run-to-run spread of the best recipe |
| 31 | [31_train_edgedcnet9_b2s1_kd_hinton_seed27.ipynb](notebooks/31_train_edgedcnet9_b2s1_kd_hinton_seed27.ipynb) | T4 GPU | Notebook 28 with a third training seed (27) |
| 32 | [32_train_edgedcnet9_b2s1_kd_hinton_seed28.ipynb](notebooks/32_train_edgedcnet9_b2s1_kd_hinton_seed28.ipynb) | T4 GPU | Notebook 28 with a fourth training seed (28) |
| 33 | [33_train_edgedcnet9_b2s1_kd_hinton_at.ipynb](notebooks/33_train_edgedcnet9_b2s1_kd_hinton_at.ipynb) | T4 GPU | Feature KD on 28: Hinton KD + attention transfer (β 50, teacher maps of notebook 21 pooled to the student) |
| 34 | [34_train_edgedcnet9_b2s1_views_at.ipynb](notebooks/34_train_edgedcnet9_b2s1_views_at.ipynb) | T4 GPU | Attention transfer without Hinton KD (CE on the 32 stored views + AT) |
| 35 | [35_train_edgedcnet9_b2s1_views_ce.ipynb](notebooks/35_train_edgedcnet9_b2s1_views_ce.ipynb) | T4 GPU | Control: CE on the 32 stored views (recipe 28 with α = 0), baseline of 34 and 38 |
| 36 | [36_train_edgedcnet9_b2s1_fitnets_hint.ipynb](notebooks/36_train_edgedcnet9_b2s1_fitnets_hint.ipynb) | T4 GPU | FitNets stage 1: hint training up to `b7` against MobileNetV2 96 `block_5_add` (teacher in flight) |
| 37 | [37_train_edgedcnet9_b2s1_fitnets_kd_hinton.ipynb](notebooks/37_train_edgedcnet9_b2s1_fitnets_kd_hinton.ipynb) | T4 GPU | FitNets stage 2 with Hinton KD (recipe 28 from the stage-1 weights) |
| 38 | [38_train_edgedcnet9_b2s1_fitnets_views_ce.ipynb](notebooks/38_train_edgedcnet9_b2s1_fitnets_views_ce.ipynb) | T4 GPU | FitNets stage 2 without KD (CE on the stored views from the stage-1 weights) |
| 39 | [39_train_edgedcnet9_b2s1_fitnets1x1_hint.ipynb](notebooks/39_train_edgedcnet9_b2s1_fitnets1x1_hint.ipynb) | T4 GPU | FitNets stage 1 as 36, with a 1×1 regressor instead of 3×3 |
| 40 | [40_train_edgedcnet9_b2s1_fitnets1x1_views_ce.ipynb](notebooks/40_train_edgedcnet9_b2s1_fitnets1x1_views_ce.ipynb) | T4 GPU | FitNets stage 2 without KD (as 38) from the 1×1-regressor stage 1 of 39 |
| 41 | [41_train_edgedcnet9_fitnets1x1_hint.ipynb](notebooks/41_train_edgedcnet9_fitnets1x1_hint.ipynb) | T4 GPU | FitNets stage 1 (1×1 regressor, guided layer `b5_pw_relu6`) on the 09 architecture (block 2 at stride 2) |
| 42 | [42_train_edgedcnet9_fitnets1x1_views_ce.ipynb](notebooks/42_train_edgedcnet9_fitnets1x1_views_ce.ipynb) | T4 GPU | FitNets stage 2 without KD on the 09 architecture from 41; compare with 09 and 12b |
| 43 | [43_qat_edgedcnet9_b2s1_fitnets1x1.ipynb](notebooks/43_qat_edgedcnet9_b2s1_fitnets1x1.ipynb) | T4 GPU | QAT (INT8) of 40 with its own loss (CE on the stored views), recipe of 24; writes the INT8 `.tflite` |
| 44 | [44_qat_edgedcnet9_b2s1_fitnets.ipynb](notebooks/44_qat_edgedcnet9_b2s1_fitnets.ipynb) | T4 GPU | QAT (INT8) of 38, the same recipe |
| 45 | [45_train_edgedcnet9_b2s1_fitnets1x1_hint_seed26.ipynb](notebooks/45_train_edgedcnet9_b2s1_fitnets1x1_hint_seed26.ipynb) | T4 GPU | 39 with seed 26 (FitNets stage 1, 1×1 regressor) |
| 46 | [46_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed26.ipynb](notebooks/46_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed26.ipynb) | T4 GPU | 40 with seed 26 (stage 2 from 45); seed spread of the best recipe |
| 47 | [47_qat_edgedcnet9_b2s1_fitnets1x1_deploy.ipynb](notebooks/47_qat_edgedcnet9_b2s1_fitnets1x1_deploy.ipynb) | T4 GPU | QAT (as 43) of the deployment variant of 40 (input Rescaling folded into the stem, MaxPool2D head); writes the INT8 `.tflite` |
| 48 | [48_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_ce.ipynb](notebooks/48_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_ce.ipynb) | T4 GPU | Depth pruning of 40: block b1 removed (`models.remove_blocks`), then CE fine-tuning on the stored views (Adam 1e-3, LR plateau, early stopping) |
| 49 | [49_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2.ipynb](notebooks/49_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2.ipynb) | T4 GPU | 48 with Hinton KD fine-tuning from MobileNetV2 160 (T 4, α 0.9, val KD loss) |
| 50 | [50_model40_kd_targets.ipynb](notebooks/50_model40_kd_targets.ipynb) | T4 GPU | Logits of the unpruned model 40 for the same 32 views (+ clean val), soft labels for notebook 51 |
| 51 | [51_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_40.ipynb](notebooks/51_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_40.ipynb) | T4 GPU | 48 with Hinton KD fine-tuning from the unpruned model 40 (T 4, α 0.9, val KD loss) |
| 52 | [52_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy.ipynb](notebooks/52_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy.ipynb) | T4 GPU | QAT (recipe of 47, KD loss of 49) of the pruned model 49 in the deployment form; writes the INT8 `.tflite` |
| 53 | [53_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2.ipynb](notebooks/53_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2.ipynb) | T4 GPU | Depth pruning step 2: block b3 removed from 49, Hinton KD fine-tuning from MobileNetV2 160 (recipe of 49) |
| 54 | [54_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy.ipynb](notebooks/54_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy.ipynb) | T4 GPU | QAT (recipe of 52) of the pruned model 53 (without b1 and b3) in the deployment form; writes the INT8 `.tflite` |
| 55 | [55_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2.ipynb](notebooks/55_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2.ipynb) | T4 GPU | Channel pruning step 1 of 49 (`src/pruning.py`): Taylor importance on BN, global choice of the layer widths with the measured ESP32-S3 latency as the budget (−10 %), two rounds, KD fine-tuning (recipe of 49) |
| 56 | [56_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_random_kd_mnv2.ipynb](notebooks/56_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_random_kd_mnv2.ipynb) | T4 GPU | Control of 55: the same layer widths and schedule, but the kept channels are drawn at random (does the Taylor criterion matter after fine-tuning?) |
| 57 | [57_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy.ipynb](notebooks/57_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy.ipynb) | T4 GPU | QAT (recipe of 52) of the channel-pruned model 55 in the deployment form; writes the INT8 `.tflite` |
| 58 | [58_train_edgedcnet9_b2s1_nob1_fitnets1x1_hint.ipynb](notebooks/58_train_edgedcnet9_b2s1_nob1_fitnets1x1_hint.ipynb) | T4 GPU | Control of the depth pruning: the network without block b1 trained from the start, FitNets stage 1 (recipe of 39) |
| 59 | [59_train_edgedcnet9_b2s1_nob1_fitnets1x1_views_ce.ipynb](notebooks/59_train_edgedcnet9_b2s1_nob1_fitnets1x1_views_ce.ipynb) | T4 GPU | Stage 2 (CE, recipe of 40) from the weights of 58; compare with the pruned model 48 |
| 60 | [60_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed26.ipynb](notebooks/60_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed26.ipynb) | T4 GPU | 49 with seed 26: model 46 (= 40 with seed 26) without block b1, KD fine-tuning from MobileNetV2 160 |
| 61 | [61_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed26.ipynb](notebooks/61_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed26.ipynb) | T4 GPU | 52 with seed 26: QAT of 60 in the deployment form; seed spread of the main model |
| 62 | [62_kd_finetune_edgedcnet9_b2s1_nob1_fitnets1x1_mnv2.ipynb](notebooks/62_kd_finetune_edgedcnet9_b2s1_nob1_fitnets1x1_mnv2.ipynb) | T4 GPU | Control for 49: the KD fine-tuning of 49 started from 59 (the network without b1 that was never pruned) |
| 63 | [63_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_mnv2.ipynb](notebooks/63_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_mnv2.ipynb) | T4 GPU | Unstructured magnitude pruning of model 49: 50 % of the 1×1 weights set to zero gradually, KD fine-tuning |
| 64 | [64_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_mnv2.ipynb](notebooks/64_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_mnv2.ipynb) | T4 GPU | Unstructured magnitude pruning of model 49: 75 % of the 1×1 weights set to zero gradually, KD fine-tuning |
| 65 | [65_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_deploy.ipynb](notebooks/65_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_deploy.ipynb) | T4 GPU | QAT of model 63 (50 % zeros) in the deployment form that keeps the zeros → INT8 `.tflite` |
| 66 | [66_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_deploy.ipynb](notebooks/66_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_deploy.ipynb) | T4 GPU | QAT of model 64 (75 % zeros) in the deployment form that keeps the zeros → INT8 `.tflite` |
| 67 | [67_train_edgedcnet9_b2s1_fitnets1x1_hint_seed27.ipynb](notebooks/67_train_edgedcnet9_b2s1_fitnets1x1_hint_seed27.ipynb) | T4 GPU | 39 with seed 27 (FitNets stage 1, 1×1 regressor); first step of the main model’s chain |
| 68 | [68_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed27.ipynb](notebooks/68_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed27.ipynb) | T4 GPU | 40 with seed 27 (stage 2 from 67) |
| 69 | [69_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed27.ipynb](notebooks/69_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed27.ipynb) | T4 GPU | 49 with seed 27: model 68 without block b1, KD fine-tuning from MobileNetV2 160 |
| 70 | [70_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed27.ipynb](notebooks/70_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed27.ipynb) | T4 GPU | 52 with seed 27: QAT of 69 in the deployment form; third seed of the main model |
| 71 | [71_train_edgedcnet9_b2s1_fitnets1x1_hint_seed28.ipynb](notebooks/71_train_edgedcnet9_b2s1_fitnets1x1_hint_seed28.ipynb) | T4 GPU | 39 with seed 28 (FitNets stage 1, 1×1 regressor); first step of the main model’s chain |
| 72 | [72_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed28.ipynb](notebooks/72_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed28.ipynb) | T4 GPU | 40 with seed 28 (stage 2 from 71) |
| 73 | [73_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed28.ipynb](notebooks/73_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed28.ipynb) | T4 GPU | 49 with seed 28: model 72 without block b1, KD fine-tuning from MobileNetV2 160 |
| 74 | [74_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed28.ipynb](notebooks/74_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed28.ipynb) | T4 GPU | 52 with seed 28: QAT of 73 in the deployment form; fourth seed of the main model |
| 75 | [75_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed26.ipynb](notebooks/75_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed26.ipynb) | T4 GPU | 53 with seed 26: block b3 removed from model 60 (= 49 with seed 26), KD fine-tuning from MobileNetV2 160 |
| 76 | [76_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed26.ipynb](notebooks/76_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed26.ipynb) | T4 GPU | 54 with seed 26: QAT of 75 in the deployment form; seed spread of the fast model |
| 77 | [77_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed27.ipynb](notebooks/77_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed27.ipynb) | T4 GPU | 53 with seed 27: block b3 removed from model 69 (= 49 with seed 27), KD fine-tuning from MobileNetV2 160 |
| 78 | [78_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed27.ipynb](notebooks/78_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed27.ipynb) | T4 GPU | 54 with seed 27: QAT of 77 in the deployment form; seed spread of the fast model |
| 79 | [79_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed28.ipynb](notebooks/79_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed28.ipynb) | T4 GPU | 53 with seed 28: block b3 removed from model 73 (= 49 with seed 28), KD fine-tuning from MobileNetV2 160 |
| 80 | [80_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed28.ipynb](notebooks/80_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed28.ipynb) | T4 GPU | 54 with seed 28: QAT of 79 in the deployment form; seed spread of the fast model |
| 81 | [81_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed26.ipynb](notebooks/81_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed26.ipynb) | T4 GPU | 55 with seed 26: channel pruning of model 60 (= 49 with seed 26) to the layer widths of 55, channels chosen by the Taylor scores of this model, KD fine-tuning |
| 82 | [82_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed26.ipynb](notebooks/82_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed26.ipynb) | T4 GPU | 57 with seed 26: QAT of 81 in the deployment form; seed spread of the smallest model |
| 83 | [83_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed27.ipynb](notebooks/83_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed27.ipynb) | T4 GPU | 55 with seed 27: channel pruning of model 69 (= 49 with seed 27) to the layer widths of 55, channels chosen by the Taylor scores of this model, KD fine-tuning |
| 84 | [84_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed27.ipynb](notebooks/84_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed27.ipynb) | T4 GPU | 57 with seed 27: QAT of 83 in the deployment form; seed spread of the smallest model |
| 85 | [85_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed28.ipynb](notebooks/85_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed28.ipynb) | T4 GPU | 55 with seed 28: channel pruning of model 73 (= 49 with seed 28) to the layer widths of 55, channels chosen by the Taylor scores of this model, KD fine-tuning |
| 86 | [86_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed28.ipynb](notebooks/86_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed28.ipynb) | T4 GPU | 57 with seed 28: QAT of 85 in the deployment form; seed spread of the smallest model |
| 87 | [87_train_edgedcnet9_b2s1_views_ce_es40.ipynb](notebooks/87_train_edgedcnet9_b2s1_views_ce_es40.ipynb) | T4 GPU | 35 (CE on the stored views, the control of AT / KD / FitNets) continued with early-stopping patience 40 instead of 20: is part of those gains only a longer training? |
| 88 | [88_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups16_kd_mnv2.ipynb](notebooks/88_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups16_kd_mnv2.ipynb) | T4 GPU | Weight clustering of 49 (`src/clustering.py`): 16 different weight values per output channel in the 1×1 convolutions of b7–b9, KD fine-tuning with the recipe of 49 |
| 89 | [89_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups8_kd_mnv2.ipynb](notebooks/89_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups8_kd_mnv2.ipynb) | T4 GPU | 88 with 8 values per output channel |

To run a notebook: in Colab, *File → Upload notebook*, then *Runtime → Run all*. Notebooks from 02 on clone this
repository to import `src/`, so push before running them. Training notebooks resume from their last checkpoint on
Drive when they are run again.

## Dataset

Visual Wake Words [Chowdhery et al., 2019, arXiv:1906.05721], built from COCO 2014 with the standard
split used by the paper and the `pyvww` reference scripts (github.com/Mxbonn/visualwakewords):

* label `person` if any `person` annotation has COCO `area` > 0.5 % of the image area;
* test = COCO *minival* (8,059 image IDs, TF Object Detection list), train = remaining ~115k
  (*maxitrain*); 10 % of train (stratified, seed 42) is held out as validation.

The MLPerf Tiny preprocessed set (`vw_coco2014_96`) is not used because its 1000-image test set is
part of its training data (mlcommons/tiny issue #135).

## Credits

* EdgeDCNet models: M. Grujev, https://github.com/milangrujev-ivi/EdgeDCNetModels; paper: M. Grujev et al.,
  "An efficient real-time apple disease classification approach using a novel lightweight neural network on an
  Arduino edge device", SSRN preprint, https://ssrn.com/abstract=5430189
* COCO: Lin et al., 2014. Visual Wake Words: Chowdhery et al., 2019.
