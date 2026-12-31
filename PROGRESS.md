# Project Progress — CIE 452: MNIST CNN to FPGA (`hls4ml`)

> **Auto-maintained by workspace rule (`AGENTS.md`).** Read this file at the start of any new session and update it automatically after milestones, experiments, or before commits.

## Resume Here
- **Current Stage:** **Assignment Complete (Tasks 1, 2, 3 + Final Technical Report PDF & Markdown)**.
- **Final Recommended FPGA Configuration:** `optimal_balanced_fixed8_clk15` (`conv1=9, conv2=36, conv3=216, fc1=432, fc_out=120`, Fixed-8, `15.0 ns` clock, `Resource` + `LineBuffer`, `io_stream`).
  - **HLS C++ / Vitis `csim`:** `98.80%` acc (1k imgs) / `98.00%` acc & `100.00%` FP32 agreement (100 imgs)
  - **HLS Synthesis Estimates (`xc7z020clg400-1`):** `13,550` cyc (`174.0 us`), `II = 13,330` (`5,843 FPS` at est. `12.84 ns` / `77.89 MHz`), `+2.16 ns` timing slack, `86.38%` LUT (`45,954`), `17.94%` FF (`19,083`), `0.45%` DSP (`1`), `22.50%` BRAM (`63`), `79` Verilog `.v` files (`results/task3/rtl_optimal/`).
- **Next Immediate Action:** None required — ready for submission (`CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf`, `REPORT.md`, and full GitHub repo).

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
- [x] Publish repository `mnist-cnn-fpga-hls4ml` to GitHub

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

### Task 3 — Model Conversion Using `hls4ml` (`task3_hls4ml_dse.py`, `task3_plot_dse.py`)
- [x] Load trained Keras model and inspect model summary inside Task 3 script
- [x] Configure `hls4ml` (`backend='Vitis'`, `part='xc7z020clg400-1'`, `io_type='io_stream'`, `Strategy='Resource'`, clock period, per-layer `ap_fixed` precision from `results/quantization_config.json`, and `ReuseFactor`)
- [x] Convert model to Vitis HLS C++ project and inspect generated `firmware/` C++ sources (`myproject.cpp`, `parameters.h`, `defines.h`) & `build_prj.tcl`
- [x] Compile & validate `hls4ml` C++ outputs against Python FP32 reference on 1,000 MNIST test images (MinGW DLL: `98.80%` acc, `99.90%` agreement, `0.00055` MAE) and 100 images via Vitis `csim_design` (`98.00%` acc, `100.00%` FP32 agreement, `max_diff_vs_dll <= 5.07e-07`)
- [x] Run Vitis HLS 2026.1 synthesis (`csynth`) and generate Verilog RTL (`76–79` `.v` files per run, archived in `results/task3/rtl_baseline/` and `results/task3/rtl_balanced/`)
- [x] Record baseline & full 14-point **HLS synthesis estimates** (`results/task3/dse_results.json`, `results/task3/dse_results.csv`, `results/task3/reports/`)
- [x] **Design-space exploration:** Swept `ReuseFactor` (`24, 36, 72, 108, 144`), precision (`Fixed-6, 8, 10, 12, 16`), target clock (`5, 7.5, 10, 15 ns`), `ConvImplementation` (`LineBuffer` vs `Encoded`), and per-layer dataflow-balanced RF (`conv1=3, conv2=24, conv3=108, fc1=288, fc_out=48`), generating 5 decision graphs (`results/task3/fig1..fig5_*.png`) and `results/task3/task3_decision_guide.md`

### Final Deliverables & Technical Report
- [x] Synthesize final optimal balanced configuration (`optimal_balanced_fixed8_clk15`) and archive clean Verilog RTL (`results/task3/rtl_optimal/`)
- [x] Write final technical report (`REPORT.md` + `CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf` via `generate_report_pdf.py`) with architecture, Task 1–3 comparison tables, trade-off graphs, HLS synthesis estimates (explicitly labeled as estimates, not physical board measurements), and limitations
- [x] Final cleanup, artifact verification, and GitHub push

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

### Task 3 HLS Synthesis Estimates Snapshot (`xc7z020clg400-1`, `io_stream`, Vitis HLS 2026.1)
*(All latency, II, clock, throughput, and utilization numbers below are **HLS synthesis estimates**, not physical board measurements.)*

| Experiment | RF | Prec | Est/Tgt Clk (ns) | C++ Acc (1k) | Worst Lat (cyc / us) | II (cyc) | Est. FPS | LUT (%) | FF (%) | DSP (%) | BRAM (%) | Fits |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rf72_fixed8_clk10` *(baseline)* | 72 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,730 / 824.3 | 62,722 | 1,213 | 52,110 (97.95%) | 22,377 (21.03%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf108_fixed8_clk10` | 108 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,774 / 824.9 | 62,722 | 1,213 | 49,207 (92.49%) | 22,232 (20.89%) | 1 (0.45%) | 70 (25.00%) | Yes |
| `rf144_fixed8_clk10` *(min area)* | 144 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,802 / 825.2 | 62,722 | 1,213 | 46,198 (86.84%) | 21,872 (20.56%) | 1 (0.45%) | 64 (22.86%) | Yes |
| `rf72_fixed8_clk15` *(timing met)* | 72 | Fixed-8 | 13.20 / 15.0 | 98.80% | 63,511 / 838.2 | 63,506 | 1,193 | 51,375 (96.57%) | 19,405 (18.24%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed8_clk7_5` | 72 | Fixed-8 | 13.20 / 7.5 | 98.80% | 64,300 / 848.6 | 64,290 | 1,179 | 52,107 (97.95%) | 24,748 (23.26%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed6_clk10` | 72 | Fixed-6 | 13.14 / 10.0 | 95.20% | 62,729 / 824.3 | 62,722 | 1,213 | 50,030 (94.04%) | 18,984 (17.84%) | 1 (0.45%) | 40 (14.29%) | Yes |
| `rf24_fixed8_clk10` | 24 | Fixed-8 | 21.25 / 10.0 | 98.80% | 21,193 / 450.4 | 21,170 | 2,223 | 73,212 (137.62%) | 23,315 (21.91%) | 1 (0.45%) | 109 (38.93%) | No |
| `rf36_fixed8_clk10` | 36 | Fixed-8 | 15.02 / 10.0 | 98.80% | 35,296 / 530.3 | 35,282 | 1,886 | 62,243 (117.00%) | 22,327 (20.98%) | 1 (0.45%) | 93 (33.21%) | No |
| `rf72_fixed16_clk10` | 72 | Fixed-16 | 13.14 / 10.0 | 98.90% | 62,732 / 824.3 | 62,722 | 1,213 | 60,238 (113.23%) | 35,966 (33.80%) | 99 (45.00%) | 138 (49.29%) | No |
| `balanced_rf_fixed8_clk10` | per-layer | Fixed-8 | 11.91 / 10.0 | 98.80% | 9,530 / 113.5 | 9,410 | 8,924 | 53,390 (100.36%) | 22,175 (20.84%) | 1 (0.45%) | 73 (26.07%) | No *(+0.36%)* |
| **`optimal_balanced_fixed8_clk15`** *(winner)* | per-layer | Fixed-8 | **12.84 / 15.0** | **98.80%** | **13,550 / 174.0** | **13,330** | **5,843** | **45,954 (86.38%)** | **19,083 (17.94%)** | **1 (0.45%)** | **63 (22.50%)** | **Yes** |

---

## Windows / Vitis HLS 2026.1 Findings (Task 3)
- **Path Spaces & Staging:** Vitis HLS 2026.1 fails on paths containing spaces (`D:\Advanced Computer Architechture\FPGA HLS Assignment` has 8.3 short names disabled); staging Vitis builds in `C:\Users\user\AppData\Local\Temp\hls4ml_dse\<exp_name>` and syncing reports/RTL back works cleanly.
- **C++ Validation:** Bundled MinGW (`C:\AMDDesignTools\2026.1\Vitis\tps\mingw\10.0.0\win64.o\nt\bin\g++.exe`) compiles `myproject.cpp` + `myproject_bridge.cpp` to a standalone `.dll` (`-static-libgcc -static-libstdc++`), matching Vitis `csim_design` (`myproject_prj/solution1/csim/build/tb_data/csim_results.log`) to `<= 5.07e-07` across 100 images.
- **`hls4ml 1.4.0` Schema & Stream Widths:** `config_from_keras_model` uses lowercase precision keys (`result`, `weight`, `bias`, `accum`) and per-layer `ReuseFactor`s. Setting `conv1/2/3` and `fc1` output `result` to `fixed<8,5,RND,SAT>` instead of `fixed<24,10>` reduced BRAMs from `140` (`50%`) to `75–109` and lowered critical path delay. `Encoded` convolution is unsupported in the `Vitis` backend and automatically falls back to `LineBuffer`.
- **Dataflow Bottleneck:** At uniform `RF >= 72`, `conv1` (`19,601`–`62,722` cycles) limits pipeline II even as `fc1` RF increases (`72->144` lowers LUTs `97.95%->86.84%` at constant `1,213` FPS). Per-layer RF (`conv1=3, conv2=24, conv3=108, fc1=288, fc_out=48`) speeds up inference `7.3×` (`113.5 us`, `8,924 FPS`) at `100.36%` LUT.

---

## Session Log

| Date | Summary of Work |
| :--- | :--- |
| `2026-12-31` | Audited environment (`.venv` Python 3.12.16, TF 2.22.1, Keras 3.16.0, `hls4ml 1.4.0`, Vitis/Vivado 2026.1); completed Task 1 (`98.80%` test acc, 6,430 params) and Task 2 (`98.73%` at 8-bit fixed-point, `4×` compression, `hls4ml` dry-run verified); added `PROGRESS.md` and `AGENTS.md`. |
| `2026-12-31` | Completed Task 3 (`task3_hls4ml_dse.py`, `task3_plot_dse.py`): ran 14-point Vitis HLS 2026.1 DSE sweep on `xc7z020clg400-1` (ReuseFactor, precision, clock, ConvImpl, balanced per-layer RF), verified MinGW C++ DLL (`98.80%` on 1k imgs) + Vitis `csim` (`100%` FP32 match on 100 imgs), archived RTL & 5 decision figures + `task3_decision_guide.md`. |
| `2027-01-01` | Synthesized final optimal configuration `optimal_balanced_fixed8_clk15` (`174.0 us`, `5,843 FPS`, `86.38%` LUT, `+2.16 ns` slack, `98.80%` C++ acc, `79` Verilog files); regenerated DSE figures; wrote `REPORT.md` and generated 6-page `CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf`. |
