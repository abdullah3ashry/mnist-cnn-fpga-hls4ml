# Project Progress — CIE 452: MNIST CNN to FPGA (`hls4ml`)

> **Auto-maintained by workspace rule (`AGENTS.md`).** Read this file at the start of any new session and update it automatically after milestones, experiments, or before commits.

## Resume Here
- **Current Stage:** Tasks 1 & 2 are **complete** and verified; ready to begin **Task 3 (`hls4ml` conversion + Vitis HLS 2026.1 synthesis)** interactively with the user.
- **Next Immediate Action:** Walk through Task 3 step by step (build `hls4ml` configuration for `xc7z020clg400-1`, convert the Keras model to Vitis HLS C++, validate C-sim vs Python reference, synthesize to RTL, and run a second configuration sweep comparing `ReuseFactor` / precision).
- **Pending User Input:** Decide baseline `ReuseFactor`, clock period (e.g., `10 ns` / `100 MHz`), and which parameter(s) to vary in the Task 3 comparison run.

---

## Repository & Environment Reference
- **GitHub Repo:** `https://github.com/abdullah3ashry/mnist-cnn-fpga-hls4ml`
- **Workspace:** `D:\Advanced Computer Architechture\FPGA HLS Assignment`
- **Python Environment:** `.venv\Scripts\python.exe` (Python `3.12.16`)
  - `tensorflow==2.22.1`, `keras==3.16.0`, `hls4ml==1.4.0`, `numpy==2.2.6`, `matplotlib==3.11.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`
- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (8151 MiB; native Windows TF 2.22 runs on CPU)
- **AMD / Xilinx Toolchain:** `C:\AMDDesignTools\2026.1`
  - Vivado: `C:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat`
  - Vitis HLS: `C:\AMDDesignTools\2026.1\Vitis\bin\vitis-run.bat` (`vitis-run --mode hls`) & `C:\AMDDesignTools\2026.1\Vitis\.settings64-Vitis_for_HLS.bat`
  - Bundled MinGW: `C:\AMDDesignTools\2026.1\Vitis\tps\mingw\10.0.0`
- **Target FPGA:** `xc7z020clg400-1` (Zynq-7020 — `53,200` LUTs, `106,400` FFs, `220` DSP48E1 slices, `280` BRAM18K blocks)

---

## Master Checklist

### Setup & Repository
- [x] Inspect assignment specification (`CIE452_Assignment_FPGA_HLS_hls4ml.pdf`) and local toolchain
- [x] Create Python 3.12 `.venv` and pin compatible packages (`requirements.txt`)
- [x] Cache MNIST locally in `data/mnist.npz` (gitignored) for reproducible offline/sandbox runs
- [x] Initialize Git repository (`main`) with `.gitignore` and `README.md`
- [x] Set up `PROGRESS.md` and `AGENTS.md` auto-update workspace rule
- [ ] Publish repository `mnist-cnn-fpga-hls4ml` to GitHub

### Task 1 — Train a CNN in Python (`task1_train_cnn.py`)
- [x] Build compact 6,430-parameter CNN (`Conv2D(8)->Pool->Conv2D(12)->Pool->Conv2D(16)->Dense(24)->Dense(10)`, all layers `< 4,096` weights, explicit `Activation` layers)
- [x] Train on MNIST (`54,000` train / `6,000` val / `10,000` test, normalized `[0.0, 1.0]`, 20 epochs, Adam + `ReduceLROnPlateau`)
- [x] Evaluate best checkpoint (epoch 20): Train `99.36%` (`0.0384`), Val `98.43%` (`0.0733`), Test `98.80%` (`0.0516`)
- [x] Save models & artifacts: `models/mnist_cnn_fp32.keras`, `models/mnist_cnn_fp32.h5`, `results/task1_metrics.json`, `results/task1_training_curves.png`, `results/task1_confusion_matrix.png`

### Task 2 — Quantize the Model (`task2_quantize_cnn.py`)
- [x] Profile weights/biases (`|w| <= 0.765`) and calibration activations (ReLU `<= 24.92`, logits `[-30.60, +22.99]`) on 1,000 stratified train samples
- [x] Implement bit-accurate Xilinx `ap_fixed<W, I>` inference & run precision sweep (`FP32`, 16-, 12-, 10-, 8-, 6-, 4-bit + TFLite INT8)
- [x] Select primary 8-bit config (`W/B: ap_fixed<8,2>`, `In: ap_fixed<8,2>`, `ReLU: ap_fixed<8,5>`, `Logits: ap_fixed<8,6>`, `Accum: ap_fixed<24,10>`) -> **`98.73%`** test accuracy (`0.07 pp` drop, `99.70%` top-1 agreement, `4.00×` weight memory reduction `25.12 KB -> 6.28 KB`)
- [x] Verify non-invasive `hls4ml 1.4.0` parsing (`config_from_keras_model(..., granularity="name", backend="Vitis")`) across all 14 layers
- [x] Save quantization artifacts: `models/mnist_cnn_fixed8_weights.keras`, `models/mnist_cnn_int8.tflite`, `results/quantization_config.json`, `results/task2_metrics.json`, `results/task2_comparison_table.md`, `results/task2_quantization_tradeoff.png`

### Task 3 — Model Conversion Using `hls4ml` *(Up Next)*
- [ ] Load trained Keras model and inspect model summary inside Task 3 script
- [ ] Configure `hls4ml` (`backend='Vitis'`, `part='xc7z020clg400-1'`, `io_type='io_stream'`, `Strategy='Resource'`, clock period, per-layer `ap_fixed` precision from `results/quantization_config.json`, and baseline `ReuseFactor`)
- [ ] Convert model to Vitis HLS C++ project and inspect generated `firmware/` C++ sources & `build_prj.tcl`
- [ ] Compile & validate `hls4ml` model outputs against Python reference on MNIST test samples (C-simulation / `hls_model.predict()`)
- [ ] Run Vitis HLS 2026.1 synthesis (`csynth`) and generate RTL (Verilog/VHDL)
- [ ] Record baseline HLS synthesis estimates (latency cycles & us, II, estimated clock/Fmax, LUT, FF, DSP48E1, BRAM18K)
- [ ] **Design-space exploration (Config 2):** Change at least one parameter (e.g., `ReuseFactor` and/or fixed-point precision), regenerate, resynthesize, and compare latency, throughput, resources, and accuracy

### Final Deliverables & Technical Report
- [ ] Write final technical report with architecture, Task 1–3 comparison tables, trade-off graphs, HLS synthesis estimates (explicitly labeled as estimates, not physical board measurements), and limitations
- [ ] Final cleanup, artifact verification, and GitHub push

---

## Verified Metrics Snapshot (Tasks 1 & 2)

| Model / Precision | Weights | Activations | Test Accuracy | Raw Weight Size | Top-1 Agreement vs FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| FP32 Reference | `float32` | `float32` | `98.80%` | `25.12 KB` | `100.00%` |
| `ap_fixed<16, 6>` | `ap_fixed<16, 6>` | `ap_fixed<16, 6>` | `98.79%` | `12.56 KB` | `99.99%` |
| `ap_fixed<12, 5>` | `ap_fixed<12, 5>` | `ap_fixed<12, 5>` | `98.79%` | `9.42 KB` | `99.88%` |
| `ap_fixed<10, 4>` | `ap_fixed<10, 4>` | `ap_fixed<10, 4>` | `98.09%` | `7.85 KB` | `98.63%` |
| **Primary Fixed-8** | **`ap_fixed<8, 2>`** | **`ap_fixed<8, 5>`** *(logits `<8,6>`)* | **`98.73%`** | **`6.28 KB`** (`4.00×`) | **`99.70%`** |
| `ap_fixed<6, 3/4>` | `ap_fixed<6, 3>` | `ap_fixed<6, 4>` | `96.20%` | `4.71 KB` | `96.40%` |
| `ap_fixed<4, 2/3>` | `ap_fixed<4, 2>` | `ap_fixed<4, 3>` | `67.89%` | `3.14 KB` | `68.09%` |
| TFLite Full-INT8 | `int8` | `int8` | `98.79%` | `13.47 KB` (`.tflite`) | `99.93%` |

---

## Windows / Vitis HLS 2026.1 Notes (For Task 3)
- AMD 2026.1 uses `vitis-run --mode hls` (`C:\AMDDesignTools\2026.1\Vitis\bin\vitis-run.bat`) rather than the older `vitis_hls` binary name.
- `hls_model.compile()` on native Windows requires a working `g++`/MinGW toolchain (bundled at `C:\AMDDesignTools\2026.1\Vitis\tps\mingw\10.0.0`) or running C-simulation directly via Vitis HLS. We will verify and document the exact command that works cleanly on this machine during Task 3.

---

## Session Log

| Date | Summary of Work |
| :--- | :--- |
| `2026-12-31` | Audited environment (`.venv` Python 3.12.16, TF 2.22.1, Keras 3.16.0, `hls4ml 1.4.0`, Vitis/Vivado 2026.1); completed Task 1 (`98.80%` test acc, 6,430 params) and Task 2 (`98.73%` at 8-bit fixed-point, `4×` compression, `hls4ml` dry-run verified); added `PROGRESS.md` and `AGENTS.md`. |
