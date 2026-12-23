# vww_bench – TFLM benchmark firmware for the ESP32-S3

Runs an INT8 or FP32 `.tflite` with TensorFlow Lite Micro (`espressif/esp-tflite-micro`, ESP-NN kernels) and
measures it (firmware "vww_bench 5"; 4 adds `PROFILE n`, per-operator times; 5 adds the whole-application memory to `INFO`). The board always receives raw uint8 pixels; for an INT8 model it quantizes them
with a 256-entry table, for an FP32 model it converts them to float32 (the models scale inside). ESP-NN accelerates
int8 only, so FP32 models run on the TFLM reference float kernels in both builds.
The laptop drives it over the USB-UART bridge (board port "COM", CH343, 2 Mbaud) with `scripts/mcu_run.py`.

* **Model storage:** not compiled in. The model is written to the `model` flash partition (offset `0x400000`,
  up to 12 MB) behind a 64-byte header (magic, size, CRC-32, name) and memory-mapped from flash at run time,
  so one firmware build serves every model.
* **Tensor arena:** internal SRAM if the model fits, otherwise PSRAM (`INIT auto|internal|psram` forces one).
  `arena_used_bytes` is reported by the interpreter after `AllocateTensors`.
* **Latency:** `esp_timer` around `Invoke()` only (no input transfer); `BENCH n` = one warm-up Invoke, then
  the mean / min / max / std of `n` consecutive Invokes.
* **Per-operator profile (vww_bench 4):** `PROFILE n` rebuilds the interpreter on the same arena with a profiler
  (TFLM opens one event per operator), runs one warm-up and n Invokes and returns the mean time of every operator in
  graph order; then the interpreter is rebuilt without the profiler, so `BENCH` and `RUN` are unaffected
  (`scripts/mcu_run.py <model> --profile 20`, `scripts/latency_sweep.py profile`).
* **Whole-application memory (vww_bench 5):** `INFO` adds `heap_internal_total`, `heap_internal_min_free` (lowest
  free internal heap since boot, i.e. peak use incl. the arena), `heap_psram_total`, `heap_psram_min_free`,
  `arena_internal_reserve` (24 KB kept free) and `main_stack_free_min`. Static RAM and the flash image are build-time
  numbers: `idf.py size --format json2` (saved in `results/firmware/size_espnn.json`, `size_ref.json`).
* **Two builds:** `build/` with ESP-NN optimized kernels, `build_ref/` with the TFLM portable reference
  kernels (`CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n`). Everything else is identical: 240 MHz, QIO flash 80 MHz,
  octal PSRAM 80 MHz, 32 KB I-cache, 64 KB D-cache (64 B lines), `-O2`, no task watchdog, logs at WARN.

## Build (ESP-IDF v5.5.6, "ESP-IDF 5.5 PowerShell")

```
cd firmware
idf.py -B build     -D SDKCONFIG=build/sdkconfig build
idf.py -B build_ref -D SDKCONFIG=build_ref/sdkconfig -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.ref" build
```

## Use (project venv, from the project root)

```
python scripts/mcu_run.py --flash-firmware espnn            # or: ref
python scripts/mcu_run.py <model.tflite> --limit 50         # smoke test
python scripts/mcu_run.py <model.tflite>                    # full test split -> results/
python scripts/mcu_run.py <model.tflite> --bench-only       # latency / RAM only
```

The serial protocol is described at the top of `main/main.cc`.
