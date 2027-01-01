# Guide: how to run every part of the project

This is the general how-to: where things live, how Colab, Google Drive, GitHub and the laptop work together,
how each notebook is run, and the commands for conversion, evaluation and the ESP32-S3.
Laptop commands run in **PowerShell from the project root** (`D:\New folder\master_rad\project`); quote paths
with spaces.

## 1. Where things live

| What | Where | How it gets there |
|------|-------|-------------------|
| Code (`src/`, `scripts/`, `notebooks/`, `firmware/`), results (`results/`, `results.md`), calibration id list | Git repository: local `D:\New folder\master_rad\project`, GitHub `vekiii/master-thesis` (public, branch `main`) | edited locally, **committed and pushed by hand** |
| Datasets, trained models, `.tflite` files, training results, checkpoints | Google Drive `MyDrive/master_rad/` (on the laptop: `G:\My Drive\master_rad\`, Google Drive for desktop, streaming) | written by the Colab notebooks and the laptop scripts |
| Colab notebooks with their outputs | Drive `MyDrive/Colab Notebooks/` (laptop: `G:\My Drive\Colab Notebooks\`) | Colab saves the opened notebook there automatically |
| Local evaluation cache (test arrays, calibration set) | `D:\New folder\master_rad\cache\` (outside the repository) | `scripts/prepare_eval_data.py` |
| Python environment | `D:\New folder\master_rad\.venv` (Python 3.12, TF 2.21, tf_keras 2.21, tfmot 0.8.1) | created once |
| ESP-IDF v5.5.6 | `D:\Espressif` | offline installer |

The project folder is **not** synced with Drive (Drive and `.git` do not mix). Code reaches Colab through GitHub;
data and models reach the laptop through Drive.

Drive layout (`MyDrive/master_rad/`):

```
data/vww_160/         train/ val/ test/ TFRecord shards (160×160 JPEG), vww_metadata.csv.gz   (notebook 01)
data/vww_96/          x_/y_/id_{train,val,test}.npy (96×96 raw uint8), vww_metadata.csv.gz    (notebook 01b)
models/teacher/       teacher .keras (+ .weights.h5), later its _int8 / _fp32 .tflite
models/student/       one .keras (+ .weights.h5) per student run, later its _int8 / _fp32 .tflite
results/<run>/        training.json, training_history.csv, training_curves.png, test_outputs_float32.csv
checkpoints/<run>/    resumable training state (may be deleted once the run has finished)
```

## 2. Colab and Drive workflow

1. **Push first** when `src/` (or anything a notebook imports) changed: notebooks from 02 on run
   `git clone` of the public repository in their first cells to import `src/`. Notebooks 01 and 01b do not
   need the repository.
2. Colab: *File → Upload notebook* → pick the notebook from the local `notebooks/` folder (the repository copy
   is the source of truth; do not edit notebooks in Colab).
3. *Runtime → Change runtime type*: **CPU** for 01 and 01b (no GPU quota wasted), **T4 GPU** for training.
4. *Runtime → Run all*. The first cells mount Drive (allow access), install `tf_keras`, clone the repository.
5. **Interrupted session** (time limit, disconnect, no GPU credits): open the notebook again and *Run all*.
   Training resumes from the last checkpoint on Drive (written every 2 epochs and at the end of each phase,
   including optimizer state, LR schedule and early-stopping state); a finished phase is not trained again.
   If *Run all* says TensorFlow is already imported: *Runtime → Restart session*, then *Run all*.
6. **When it has finished**, tell Claude. It reads the outputs from the notebook copy in
   `G:\My Drive\Colab Notebooks\` and the files in `G:\My Drive\master_rad\results\<run>\`, copies them to
   `results/<run>/`, writes `results.md` and the analysis.
7. Every training configuration is its own notebook with its own `RUN_NAME`, so runs never overwrite each other.
   To re-run a finished training from scratch, delete `checkpoints/<run>/` on Drive.

## 3. Notebooks

| # | Runtime | Needs | What it does / writes |
|---|---------|-------|-----------------------|
| 01 `01_prepare_vww` | CPU, ~30–60 min | nothing (downloads COCO 2014, ~20 GB, to the Colab VM) | VWW labels and splits, 160×160 JPEG TFRecords + `vww_metadata.csv.gz` → `data/vww_160/` (~1.5 GB). Run once. |
| 01b `01b_prepare_vww_96` | CPU, ~25–35 min | 01 (`vww_metadata.csv.gz`) | the same images resized from the COCO originals to 96×96, raw uint8 `.npy` → `data/vww_96/` (~3.4 GB). Run once. |
| 02 `02_train_teacher` | T4 GPU | 01, push | teacher MobileNetV2 α=1.0 @160, two phases (frozen backbone, then fine-tuning) → `models/teacher/`, `results/teacher_mobilenetv2_160_seed25/` |
| 03–10 `NN_train_edgedcnet9_*` | T4 GPU, ~40–60 min each | 01b, push | one student configuration each (see the README table); 96×96 arrays held in RAM → `models/student/<run>.keras`, `results/<run>/` |
| 11 `11_teacher_kd_targets` | T4 GPU, ~30–45 min | 01, 01b, 02, push | for distillation, run once: 32 augmentation views per training image (5 parameters each) and the teacher's logits for every view → `data/kd/teacher_mobilenetv2_160_seed25_k32_seed25/` (~95 MB; `parts/` can be deleted afterwards); resumes by shard after a disconnect |
| 12 `12_train_edgedcnet9_kd_hinton` | T4 GPU, ~45–60 min | 01b, 11, push | student 09 trained with Hinton KD (`KD_TEMPERATURE`, `KD_ALPHA` in the config cell; the run name follows them) → `models/student/<run>.keras`, `results/<run>/` |
| 12b `12b_train_edgedcnet9_kd_hinton_valkd` | T4 GPU, ~45–70 min | 01, 01b, 11, push | as 12, selected on the val KD loss (`KD_VAL_LOSS = 'kd'`, run name `..._vkd_...`); the first run also computes the teacher's val logits (`val_logits_clean.npy` in `data/kd/...`, ~2 min) |
| 13 `13_train_edgedcnet9_kd_hinton_T2` | T4 GPU, ~60–80 min | 01, 01b, 11, 12b (val teacher logits), push | as 12b with `KD_TEMPERATURE = 2.0` (run `..._kd_T2_a09_vkd_...`); other T / α: change the two config lines, the run name follows |
| 14 `14_train_edgedcnet9_kd_hinton_T4_a05` | T4 GPU, ~60–80 min | 01, 01b, 11, 12b (val teacher logits), push | as 12b with `KD_ALPHA = 0.5` (run `..._kd_T4_a05_vkd_...`) |
| 15 `15_train_edgedcnet9_bn_rlr_stem8_ch128_he` | T4 GPU, ~45–60 min | 01, 01b, push (`src/models.py` changed) | 09 + He init, `INIT = 'he'` (run `edgedcnet9_bn_rlr_stem8pad_ch128_he_96_seed25`) |
| 16 `16_train_asistent_cnn` | T4 GPU, ~1–2 h (estimate) | 01, 01b, push (`src/models.py` changed) | assistant with standard 3×3 convs (run `asistent_cnn_96_seed25`, model in `models/asistent/`) |
| 17 `17_train_asistent_ds` | T4 GPU, ~1–2 h (estimate) | 01, 01b, push | assistant with depthwise separable blocks (run `asistent_ds_96_seed25`); 16 and 17 are independent (can run on two accounts at once) |
| 18 `18_train_asistent_cnn_kd_hinton` | T4 GPU, ~1–2 h (estimate) | 11, 12b (teacher val logits), push | KD MobileNetV2 → CNN assistant, T 4, α 0.9, val KD loss (run `asistent_cnn_kd_T4_a09_vkd_96_seed25`, model in `models/asistent/`) |
| 19 `19_asistent_kd_targets` | T4 GPU, ~15 min (estimate), run once | 11, 18, push | assistant logits for the same 32 views + clean val → `data/kd/asistent_cnn_kd_T4_a09_vkd_96_seed25_k32_seed25/`; first re-checks the assistant's val/test results of 18; resumable (chunks of 8,192 images) |
| 20 `20_train_edgedcnet9_takd_asistent_cnn` | T4 GPU, ~1–1.5 h (estimate, like 12b) | 19, push | TAKD assistant → 09, T 4, α 0.9, val KD loss (run `edgedcnet9_bn_rlr_stem8pad_ch128_takd_cnn_T4_a09_vkd_96_seed25`, model in `models/student/`) |
| 21 `21_teacher_attention_maps` | T4 GPU, ~40–50 min (estimate, like 11), run once | 11, 12b, push | teacher attention maps for the same 32 views + clean val → `at_maps.npy`, `at_maps_clean.npy`, `val_at_maps_clean.npy`, `at_meta.json` next to the notebook 11 files (~1.3 GB); resumable per shard (`parts_at/`, deleted at the end); stops if the teacher logits differ from notebook 11 |
| 22 `22_train_edgedcnet9_kd_hinton_at` | T4 GPU, ~1–1.5 h (estimate) | 21, push | 12b + attention transfer, β 50 (run `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_at50_vkd_96_seed25`, model in `models/student/`); also reports the cosine similarity of the student's and the teacher's attention maps on val for this run and for 12b |
| 23 `23_train_teacher_mobilenetv2_96` | T4 GPU, ~1–2 h (estimate) | push | MobileNetV2 1.0 at 96×96, notebook 02 recipe (2 phases, patience 5, mixed precision) on the `vww_96` arrays (run `teacher_mobilenetv2_96_seed25`, model in `models/teacher/`); writes `test_outputs_float32.csv` and an image-by-image comparison with the 160×160 teacher |
| 24 `24_qat_edgedcnet9_kd` | T4 GPU, ~30–60 min (estimate) | 12b, 11, push | QAT of 12b (Adam 1e-4, LR plateau 4, ES 10, KD loss as 12b); run `edgedcnet9_bn_rlr_stem8pad_ch128_kd_T4_a09_vkd_qat_96_seed25`; writes `models/student/<run>.qat.weights.h5` and `<run>_int8.tflite` + `.json` (converted in the notebook; then `eval_tflite.py` and `mcu_run.py` on that file as usual; no `convert_tflite.py` step) |
| 25 `25_train_edgedcnet13_depth` | T4 GPU, ~1–1.5 h (estimate) | push | 09 + 4 stride-1 blocks, CE (run `edgedcnet13_bn_rlr_stem8pad_ch128_96_seed25`) |
| 26 `26_train_edgedcnet9_convhead` | T4 GPU, ~1 h (estimate) | push (`src/models.py`: `head='conv_gmp'`) | 09 with the per-position 1×1 conv head + global max, CE (run `edgedcnet9_bn_rlr_stem8pad_ch128_convhead_96_seed25`) |
| 27 `27_train_edgedcnet9_b2s1` | T4 GPU, ~1.5–2 h (estimate) | push | 09 with block 2 at stride 1, GMP head, CE (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_96_seed25`) |
| 28 `28_train_edgedcnet9_b2s1_kd_hinton` | T4 GPU, ~2–2.5 h (estimate, 27 took 53 s / epoch) | 11, 12b, push | KD on the 27 architecture (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed25`) |
| 29 `29_train_edgedcnet9_b2s1_kd_hinton_es40` | T4 GPU, ~20–60 min (continues 28 from epoch 148) | 28 finished (its checkpoint on Drive), push | 28 with patience 40 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_es40_96_seed25`) |
| 30 `30_train_edgedcnet9_b2s1_kd_hinton_seed26` | T4 GPU, ~2–2.5 h (as 28) | 11, 12b, push | 28 with seed 26 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed26`) |
| 31 `31_train_edgedcnet9_b2s1_kd_hinton_seed27` | T4 GPU, ~2–2.5 h (as 28) | 11, 12b, push | 28 with seed 27 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed27`) |
| 32 `32_train_edgedcnet9_b2s1_kd_hinton_seed28` | T4 GPU, ~2–2.5 h (as 28) | 11, 12b, push | 28 with seed 28 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_vkd_96_seed28`) |
| 33 `33_train_edgedcnet9_b2s1_kd_hinton_at` | T4 GPU, ~2–3 h | 11, 12b, 21, push | 28 + attention transfer β 50 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_kd_T4_a09_at50_vkd_96_seed25`) |
| 34 `34_train_edgedcnet9_b2s1_views_at` | T4 GPU, ~1.5–3 h | 11, 12b, 21, push | CE on the stored views + AT β 50, no Hinton (run `..._b2s1_views_at50_96_seed25`) |
| 35 `35_train_edgedcnet9_b2s1_views_ce` | T4 GPU, ~1.5–2.5 h | 11, 12b, push | control: CE on the stored views, α = 0 (run `..._b2s1_views_96_seed25`) |
| 36 `36_train_edgedcnet9_b2s1_fitnets_hint` | T4 GPU, ~1–2 h (estimate) | 11, 23, push | FitNets stage 1 (hint training) → `models/student/..._b2s1_fitnets_hint_96_seed25.weights.h5`; **run before 37 and 38** |
| 37 `37_train_edgedcnet9_b2s1_fitnets_kd_hinton` | T4 GPU, ~2–3 h | 36, 12b, push | FitNets stage 2 + Hinton KD (run `..._b2s1_fitnets_kd_T4_a09_vkd_96_seed25`) |
| 38 `38_train_edgedcnet9_b2s1_fitnets_views_ce` | T4 GPU, ~1.5–2.5 h | 36, 12b, push | FitNets stage 2 + CE on the stored views (run `..._b2s1_fitnets_views_96_seed25`) |
| 39 `39_train_edgedcnet9_b2s1_fitnets1x1_hint` | T4 GPU, ~1.5–2 h | 11, 23, push | FitNets stage 1 with a 1×1 regressor → `models/student/..._b2s1_fitnets1x1_hint_96_seed25.weights.h5`; **run before 40** |
| 40 `40_train_edgedcnet9_b2s1_fitnets1x1_views_ce` | T4 GPU, ~1–2 h | 39, 12b, push | FitNets stage 2 + CE on the stored views from 39 (run `..._b2s1_fitnets1x1_views_96_seed25`); compare with 38 |
| 41 `41_train_edgedcnet9_fitnets1x1_hint` | T4 GPU, ~1.5–2 h | 11, 23, push | FitNets stage 1 on the 09 architecture (1×1 regressor, guided `b5_pw_relu6`) → `models/student/edgedcnet9_bn_rlr_stem8pad_ch128_fitnets1x1_hint_96_seed25.weights.h5`; **run before 42**; independent of 39/40 |
| 42 `42_train_edgedcnet9_fitnets1x1_views_ce` | T4 GPU, ~1–2 h | 41, 12b, push | FitNets stage 2 + CE on the stored views on 09 (run `edgedcnet9_bn_rlr_stem8pad_ch128_fitnets1x1_views_96_seed25`); compare with 09 and 12b |
| 43 `43_qat_edgedcnet9_b2s1_fitnets1x1` | T4 GPU, ~0.5–1 h (estimate) | 40, 11, push | QAT of 40 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_qat_96_seed25`); writes `<run>.qat.weights.h5` and `<run>_int8.tflite` + `.json` (then `eval_tflite.py` and `mcu_run.py` on that file; no `convert_tflite.py` step) |
| 44 `44_qat_edgedcnet9_b2s1_fitnets` | T4 GPU, ~0.5–1 h (estimate) | 38, 11, push | QAT of 38 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets_views_qat_96_seed25`), as 43; independent of 43 |
| 45 `45_train_edgedcnet9_b2s1_fitnets1x1_hint_seed26` | T4 GPU, ~1.5–2 h | 11, 23, push | 39 with `SEED = 26` (run `..._b2s1_fitnets1x1_hint_96_seed26`); **run before 46** |
| 46 `46_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed26` | T4 GPU, ~1–1.5 h | 45, 12b, push | 40 with `SEED = 26` (run `..._b2s1_fitnets1x1_views_96_seed26`); compare with 40 |
| 47 `47_qat_edgedcnet9_b2s1_fitnets1x1_deploy` | T4 GPU, ~0.5 h | 40, 11, push (`src/models.deploy_variant`) | QAT of the deployment variant of 40 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_deploy_qat_96_seed25`); writes `<run>_int8.tflite` (then `eval_tflite.py`, `mcu_run.py`) |
| 48 `48_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_ce` | T4 GPU, ~1.5 h | 40, 11, push (`src/models.remove_blocks`) | Depth pruning: model 40 without block b1, CE fine-tuning on the 32 views (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_ce_96_seed25`); then `convert_tflite.py --deploy` |
| 49 `49_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2` | T4 GPU, ~1.5–2 h | 40, 11/12b, push | 48 with Hinton KD fine-tuning from MobileNetV2 160 (T 4, α 0.9, val KD loss; run `..._b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed25`) |
| 50 `50_model40_kd_targets` | T4 GPU, ~10 min | 40, 11, push | Logits of the unpruned model 40 for the same 32 views + clean val → `data/kd/edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_96_seed25_k32_seed25/` (run once, before 51) |
| 51 `51_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_40` | T4 GPU, ~1.5–2 h | 40, 50, push | 48 with Hinton KD fine-tuning from the unpruned model 40 (T 4, α 0.9, val KD loss; run `..._b2s1_fitnets1x1_views_dropb1_kd40_T4_a09_vkd_96_seed25`) |
| 52 `52_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy` | T4 GPU, ~0.5–1 h (estimate) | 49, 11/12b | QAT of the deployment form of 49 with its KD loss (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed25`); writes `<run>_int8.tflite` (then `eval_tflite.py`, `mcu_run.py`) |
| 53 `53_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2` | T4 GPU, ~1.5–2 h (estimate) | 49, 11/12b | Depth pruning step 2: b3 removed from 49, KD fine-tuning (run `..._b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_96_seed25`) |
| 54 `54_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy` | T4 GPU, ~20–30 min (estimate) | 53, 11/12b | QAT of the deployment form of 53 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_deploy_qat_96_seed25`); writes `<run>_int8.tflite` (then `eval_tflite.py`, `mcu_run.py`) |
| 55 `55_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2` | T4 GPU, ~1.5–2 h (estimate) | 49, 11/12b, push (`src/pruning.py`) | Channel pruning step 1: −2.4 ms predicted, two rounds, KD fine-tuning (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_96_seed25`); then `convert_tflite.py --deploy` or a QAT notebook |
| 56 `56_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_random_kd_mnv2` | T4 GPU, ~1.5 h | 49, 11/12b (nothing new to push after 55) | Random-channel control of 55, same widths and schedule (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chrandom10_kd_T4_a09_vkd_96_seed25`) |
| 57 `57_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy` | T4 GPU, ~20 min (estimate) | 55, 11/12b (nothing new to push after 55) | QAT of the deployment form of 55 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_deploy_qat_96_seed25`); writes `<run>_int8.tflite` (then `eval_tflite.py`, `mcu_run.py`) |
| 58 `58_train_edgedcnet9_b2s1_nob1_fitnets1x1_hint` | T4 GPU, ~1.5–2 h (estimate) | 11, 23 (nothing new to push) | FitNets stage 1 (recipe of 39) of the network without b1 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_nob1_fitnets1x1_hint_96_seed25`); **run before 59** |
| 59 `59_train_edgedcnet9_b2s1_nob1_fitnets1x1_views_ce` | T4 GPU, ~1–1.5 h (estimate) | 58, 11/12b (nothing new to push) | Stage 2, CE on the stored views (recipe of 40; run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_nob1_fitnets1x1_views_96_seed25`); compare with 48 |
| 60 `60_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed26` | T4 GPU, ~1.5 h (estimate) | 46, 11/12b (nothing new to push) | 49 with `SEED = 26` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed26`); **run before 61** |
| 61 `61_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed26` | T4 GPU, ~20 min (estimate) | 60, 11/12b (nothing new to push) | 52 with `SEED = 26` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed26`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 62 `62_kd_finetune_edgedcnet9_b2s1_nob1_fitnets1x1_mnv2` | T4 GPU, ~1.5 h (measured: 77 min training) | 59, 11/12b (nothing new to push) | KD fine-tuning of 59 with the recipe of 49 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_nob1_fitnets1x1_views_kdft_T4_a09_vkd_96_seed25`); compare with 49 and 60 on val |
| 63 `63_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_mnv2` | T4 GPU, ~1.5 h (estimate) | 49, 11/12b, **push** (`src/pruning.py`, `src/training.py`) | Unstructured pruning of 49 to 50 % (run `…_dropb1_kd_T4_a09_vkd_sparse50_96_seed25`); independent of 64; compare with 49 and 60 on val |
| 64 `64_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_mnv2` | T4 GPU, ~1.5 h (estimate) | 49, 11/12b, **push** (`src/pruning.py`, `src/training.py`) | Unstructured pruning of 49 to 75 % (run `…_dropb1_kd_T4_a09_vkd_sparse75_96_seed25`); independent of 63; compare with 49 and 60 on val |
| 65 `65_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse50_kd_deploy` | T4 GPU, ~20–30 min (estimate) | 63, 11/12b, **push** (`src/pruning.py`) | QAT of 63 that keeps the zeros (run `…_sparse50_deploy_qat_96_seed25`); writes `<run>_int8.tflite` and its gzip size; independent of 66 |
| 66 `66_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_sparse75_kd_deploy` | T4 GPU, ~20–30 min (estimate) | 64, 11/12b, **push** (`src/pruning.py`) | QAT of 64 that keeps the zeros (run `…_sparse75_deploy_qat_96_seed25`); writes `<run>_int8.tflite` and its gzip size; independent of 65 |
| 67 `67_train_edgedcnet9_b2s1_fitnets1x1_hint_seed27` | T4 GPU, ~1.8 h | 11, 23 (nothing new to push) | 39 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_hint_96_seed27`); **chain: 67 → 68 → 69 → 70, one after the other** |
| 68 `68_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed27` | T4 GPU, ~1–1.5 h | 67, 12b (nothing new to push) | 40 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_96_seed27`) |
| 69 `69_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed27` | T4 GPU, ~1–1.5 h | 68, 11/12b (nothing new to push) | 49 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed27`) |
| 70 `70_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed27` | T4 GPU, ~20–40 min | 69, 11/12b (nothing new to push) | 52 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed27`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 71 `71_train_edgedcnet9_b2s1_fitnets1x1_hint_seed28` | T4 GPU, ~1.8 h | 11, 23 (nothing new to push) | 39 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_hint_96_seed28`); **chain: 71 → 72 → 73 → 74, one after the other** |
| 72 `72_train_edgedcnet9_b2s1_fitnets1x1_views_ce_seed28` | T4 GPU, ~1–1.5 h | 71, 12b (nothing new to push) | 40 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_96_seed28`) |
| 73 `73_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_mnv2_seed28` | T4 GPU, ~1–1.5 h | 72, 11/12b (nothing new to push) | 49 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_96_seed28`) |
| 74 `74_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_kd_deploy_seed28` | T4 GPU, ~20–40 min | 73, 11/12b (nothing new to push) | 52 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_deploy_qat_96_seed28`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 75 `75_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed26` | T4 GPU, ~1–1.5 h | 60, 11/12b (nothing new to push) | 53 with `SEED = 26` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_96_seed26`); **run before 76**; the pairs 75 → 76, 77 → 78, 79 → 80 are independent |
| 76 `76_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed26` | T4 GPU, ~20–40 min | 75, 11/12b (nothing new to push) | 54 with `SEED = 26` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_deploy_qat_96_seed26`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 77 `77_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed27` | T4 GPU, ~1–1.5 h | 69, 11/12b (nothing new to push) | 53 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_96_seed27`); **run before 78**; the pairs 75 → 76, 77 → 78, 79 → 80 are independent |
| 78 `78_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed27` | T4 GPU, ~20–40 min | 77, 11/12b (nothing new to push) | 54 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_deploy_qat_96_seed27`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 79 `79_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_mnv2_seed28` | T4 GPU, ~1–1.5 h | 73, 11/12b (nothing new to push) | 53 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_96_seed28`); **run before 80**; the pairs 75 → 76, 77 → 78, 79 → 80 are independent |
| 80 `80_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1b3_kd_deploy_seed28` | T4 GPU, ~20–40 min | 79, 11/12b (nothing new to push) | 54 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1b3_iter_kd_T4_a09_vkd_deploy_qat_96_seed28`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 81 `81_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed26` | T4 GPU, ~1–1.5 h | 60, 11/12b (nothing new to push) | 55 with `SEED = 26` and fixed layer widths (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_96_seed26`); **run before 82**; the pairs 81 → 82, 83 → 84, 85 → 86 are independent |
| 82 `82_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed26` | T4 GPU, ~15–40 min | 81, 11/12b (nothing new to push) | 57 with `SEED = 26` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_deploy_qat_96_seed26`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 83 `83_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed27` | T4 GPU, ~1–1.5 h | 69, 11/12b (nothing new to push) | 55 with `SEED = 27` and fixed layer widths (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_96_seed27`); **run before 84**; the pairs 81 → 82, 83 → 84, 85 → 86 are independent |
| 84 `84_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed27` | T4 GPU, ~15–40 min | 83, 11/12b (nothing new to push) | 57 with `SEED = 27` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_deploy_qat_96_seed27`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 85 `85_prune_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_mnv2_seed28` | T4 GPU, ~1–1.5 h | 73, 11/12b (nothing new to push) | 55 with `SEED = 28` and fixed layer widths (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_96_seed28`); **run before 86**; the pairs 81 → 82, 83 → 84, 85 → 86 are independent |
| 86 `86_qat_edgedcnet9_b2s1_fitnets1x1_drop_b1_channels10_kd_deploy_seed28` | T4 GPU, ~15–40 min | 85, 11/12b (nothing new to push) | 57 with `SEED = 28` (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_chtaylor10_kd_T4_a09_vkd_deploy_qat_96_seed28`); writes `<run>_int8.tflite` (then `eval_tflite.py`) |
| 87 `87_train_edgedcnet9_b2s1_views_ce_es40` | T4 GPU, ~30–75 min | finished 35 (its checkpoint folder), 11/12b (nothing new to push) | 35 with patience 40, continued from its last checkpoint (epoch 82) as 29 did for 28 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_views_es40_96_seed25`); 35 itself is not changed |
| 88 `88_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups16_kd_mnv2` | T4 GPU, ~1–1.5 h (estimate) | 49, 11/12b, **push** (`src/clustering.py`) | Weight clustering of 49, 16 groups per channel in b7–b9 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_clust16_96_seed25`); independent of 89; compare with 49 and 60 on val |
| 89 `89_cluster_edgedcnet9_b2s1_fitnets1x1_drop_b1_groups8_kd_mnv2` | T4 GPU, ~1–1.5 h (estimate) | 49, 11/12b, **push** (`src/clustering.py`) | Weight clustering of 49, 8 groups per channel in b7–b9 (run `edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_dropb1_kd_T4_a09_vkd_clust8_96_seed25`); independent of 88; compare with 49 and 60 on val |

Every notebook starts with a markdown cell that states its runtime, prerequisites and outputs, and a
configuration cell (`RUN_NAME`, seed, LR, …) that is the only place where settings are changed.

## 4. Laptop: once per terminal

```powershell
$py = "D:\New folder\master_rad\.venv\Scripts\python.exe"
$students = "G:/My Drive/master_rad/models/student"
$teacher  = "G:/My Drive/master_rad/models/teacher/teacher_mobilenetv2_160_seed25.keras"
```

These variables exist only in the terminal where they were set. Alternative: activate the venv once
(`& "D:\New folder\master_rad\.venv\Scripts\Activate.ps1"`) and use plain `python` instead of `& $py`.

## 5. Local evaluation cache (once)

```powershell
& $py scripts/prepare_eval_data.py 160 96                 # test split + calibration set, both resolutions
& $py scripts/prepare_eval_data.py 160 96 --calib-only    # only rebuild the calibration set
```

Writes `D:\New folder\master_rad\cache\vww_96\` and `vww_160\` (x/y/id_test.npy, x/y/id_calib.npy).
Calibration set: 1500 train images, 750 with a person and 750 without, the same for every model and both
resolutions. Its id list is drawn on the first run and stored in `calibration/vww_calib_1500.csv` (commit it).
The first run reads all 64 160×160 train shards and `x_train.npy` (~2.9 GB) from Drive, so it is slow; it prints
one progress line per shard / per 100 images.

## 6. Conversion to .tflite (INT8 + FP32)

```powershell
& $py scripts/convert_tflite.py "$students/edgedcnet9_bn_rlr_stem8pad_ch128_96_seed25.keras"
& $py scripts/convert_tflite.py "$students/<run1>.keras" "$students/<run2>.keras" $teacher
& $py scripts/convert_tflite.py "$students/<run>.keras" --formats int8      # only one format
& $py scripts/convert_tflite.py "$students/<run>.keras" --formats int8 --deploy   # deployment variant -> <run>_int8_deploy.tflite
```

Writes `<model>_int8.tflite` and `<model>_fp32.tflite` (+ `.json` each) next to the Keras model on Drive.
Check the printed `calib_check` (Keras vs .tflite on the calibration images) for a warning.
`--deploy` (2026-12-22): converts `src/models.deploy_variant(model)` – the input Rescaling(1/255) folded into the
stem kernel and the global pooling head replaced by a pooling over the whole map, the same function without the
slow input MUL (~9.6 ms) and REDUCE_MAX (~3.8 ms) on the ESP32-S3. The script first checks the deployment variant
against the original on the calibration images and stops if the logits differ by more than 1e-3. Results of these
files go to `results/<run>/int8_deploy_*` (eval_tflite.py / mcu_run.py as usual).

### 6b. Copy without the tensor names (smaller file, same network)

```powershell
& $py scripts/strip_names.py "$students/<run>_int8.tflite"      # -> <run>_int8_nonames.tflite (+ .json), original untouched
```

Removes the tensor names, which the interpreters do not need (about 20 KB per file). Writes nothing unless every other field is
unchanged and the outputs are identical on the calibration images. Results go to `results/<run>/int8_nonames_*`. For
`mcu_run.py --profile` use the original file (layer names come from the tensor names).

## 7. Evaluation on the laptop (Python TFLite interpreter)

```powershell
& $py scripts/eval_tflite.py "$students/<run>_int8.tflite" --limit 50    # smoke test: nothing is saved
& $py scripts/eval_tflite.py "$students/<run>_int8.tflite"               # full test split -> results/<run>/int8_pc.json
& $py scripts/eval_tflite.py "$students/<run>_fp32.tflite"               # -> results/<run>/fp32_pc.json
```

Full runs also write `<artifact>_pc_outputs.csv` (per image) and the image-by-image comparison with the float
model (`vs_float32` in the JSON): against the Keras model's `test_outputs_float32.csv` (notebooks 07+), otherwise
(teacher, 03–06) an INT8 model is compared with `fp32_pc_outputs.csv`, so **evaluate the FP32 file first** there.
Default kernels: TFLite reference kernels (closest to TFLM); `--optimized-kernels` for the optimized ones.

## 8. ESP32-S3

### 8a. Build the firmware (only after changes in `firmware/`)

In the "ESP-IDF 5.5 PowerShell" (or in a normal PowerShell after
`. "D:\Espressif\Initialize-Idf.ps1" -IdfId esp-idf-196c8e044634f2ee4a638cc04a937dc1`):

```powershell
cd firmware
idf.py -B build     -D SDKCONFIG=build/sdkconfig build                                                          # ESP-NN
idf.py -B build_ref -D SDKCONFIG=build_ref/sdkconfig -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.ref" build   # TFLM reference kernels
idf.py -B build_packed -D SDKCONFIG=build_packed/sdkconfig -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.packed" build   # ESP-NN + packed weights
cd ..
```

### 8b. Run models on the board (board on the "COM" USB-C port, COM3)

```powershell
& $py scripts/mcu_run.py --flash-firmware espnn                         # or: ref, packed (write that firmware build)
& $py scripts/mcu_run.py "$students/<run>_int8.tflite" --limit 50       # smoke test: nothing is saved
& $py scripts/mcu_run.py "$students/<run>_int8.tflite"                  # full test -> results/<run>/int8_mcu_espnn.json
& $py scripts/mcu_run.py "$students/<run>_int8.tflite" --bench-only     # latency and RAM only
& $py scripts/mcu_run.py "$students/<run>_int8.tflite" --profile 20     # per-operator times (firmware vww_bench 4+)
& $py scripts/mcu_run.py "$students/<run>_int8.tflite" --arena psram    # force the arena into PSRAM (auto|internal|psram)
```

Run the PC evaluation (section 7) first: the board outputs are compared with `<artifact>_pc_outputs.csv`.
The model is written to the board only when it differs from the one already there.
FP32 models run too (firmware "vww_bench 3"): `& $py scripts/mcu_run.py "$students/<run>_fp32.tflite"` (use the `ref`
build; on the ESP-NN build the float ops use the same reference kernels). Evaluate the `_fp32` file on the PC first.
The teacher's FP32 model is ~8.9 MB (flash partition 12 MB) and runs with the arena in PSRAM; it is slow, so start with
`--bench-only`.
To restore the professor's original firmware: `esptool write-flash 0 "D:\New folder\master_rad\esp32_backup\camera_test_full_flash_16MB.bin"`.

### 8c. Latency table for structured pruning (untrained width variants)

```powershell
& $py scripts/latency_sweep.py build            # 42 variants -> INT8 .tflite in <cache>/latency_sweep/ (~5–10 min)
& $py scripts/latency_sweep.py bench            # each variant on the board: latency (50 Invokes) + arena (~15 min)
& $py scripts/latency_sweep.py report           # table: saved ms per layer width, ms per kMAC, additivity check
& $py scripts/latency_sweep.py profile          # per-operator times of base, ref_09, base_samepad (vww_bench 4+)
& $py scripts/latency_sweep.py build --deploy   # the same variants in deployment form (Rescaling folded, MaxPool head)
& $py scripts/latency_sweep.py bench --deploy   # -> results/latency_sweep/latency_espnn_deploy.csv
& $py scripts/latency_sweep.py report --deploy
& $py scripts/latency_sweep.py profile --deploy
```

Latency and arena depend only on the network's shape, so the variants are untrained (random weights, BN statistics
from calibration images). Variants: `base` (architecture of 27/28/38/40), one unit (stem, b1..b9) narrowed at a time
(`b3_w12` = block 3 with 12 output channels), `all_x0.75`, `all_x0.5`, `ref_09`. `bench` skips variants already
measured (resume after an interruption; `--redo` to measure again, `--only a,b` for a subset) and writes
`results/latency_sweep/latency_<espnn|ref>.csv` after every variant. Sanity checks: `base` ≈ 42.8 ms and `ref_09` ≈
23.4 ms (the trained models of the same shapes). Run with the ESP-NN firmware on the board.
Second round (`all_half8`, `late_half8`, `no_b1/3/5/7/9`, `base_samepad`, `ref_09_samepad`): `build` makes only the
variants not built yet; `bench` measures only the ones not measured yet. `profile` needs the firmware "vww_bench 4"
(`& $py scripts/mcu_run.py --flash-firmware espnn` after the build of 2026-12-22).

### 8d. Clustered models with packed weights

```powershell
# a) cost only, no training: group the weights of the last three 1x1 convolutions (b7-b9) and pack them
& $py scripts/pack_weights.py "$students/<run>_int8.tflite" --cluster 16    # -> ..._int8_cl16.tflite and ..._int8_cl16_packed.tflite
# b) a model trained with clustering
& $py scripts/pack_weights.py "$students/<run>_int8.tflite"                 # -> ..._int8_packed.tflite

& $py scripts/mcu_run.py --flash-firmware packed
& $py scripts/mcu_run.py "$students/<run>_int8_cl16_packed.tflite" --limit 50     # outputs compared with the unpacked file
& $py scripts/mcu_run.py "$students/<run>_int8_cl16_packed.tflite" --bench-only   # -> results/<run>/int8_cl16_packed_mcu_packed_bench.json
& $py scripts/mcu_run.py "$students/<run>_int8_cl16_packed.tflite" --profile 20
```

The `packed` firmware expands the packed weights into the arena at every Invoke and then runs the ESP-NN
kernel, so the outputs equal those of the unpacked file. It also runs ordinary models (`..._mcu_packed*`), which gives the control
measurement. The accuracy of files made with `--cluster` is meaningless (no training); do not record it.

## 9. Order for a new model

1. Push if needed, train in Colab (sections 2–3), tell Claude when it has finished.
2. `convert_tflite.py` (section 6).
3. `eval_tflite.py --limit 50`, then the full run, for `_int8` and `_fp32` (section 7).
4. `mcu_run.py --limit 50`, then the full run, with the `espnn` and the `ref` firmware (section 8b).
5. Commit the new files in `results/<run>/` and `results.md`, and push.
