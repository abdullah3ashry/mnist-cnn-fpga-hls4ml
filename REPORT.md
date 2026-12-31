# CIE 452 — Technical Report: MNIST CNN Training, Fixed-Point Quantization, and FPGA RTL Generation Using `hls4ml`

**Institution:** Zewail City of Science and Technology  
**Course:** Advanced Computer Architecture `[CIE 452]` — Fall 2026  
**Author:** Abdullah Abdelsamea Mohamed  
**Target FPGA:** Xilinx Zynq-7020 (`xc7z020clg400-1`: `53,200` LUTs, `106,400` FFs, `220` DSP48E1, `280` BRAM18K)  
**Toolchains:** Python `3.12.16`, TensorFlow `2.22.1` / Keras `3.16.0`, `hls4ml 1.4.0`, AMD Vitis HLS `2026.1`, bundled MinGW `g++ 10.0.0`  
**Repository:** `https://github.com/abdullah3ashry/mnist-cnn-fpga-hls4ml`

> **Important Distinction:** RTL generation and Vitis HLS synthesis do **not** by themselves demonstrate physical FPGA deployment. Because no physical FPGA board was programmed or measured in this work, **all latency, initiation interval (II), clock period / Fmax, throughput, and LUT/FF/DSP/BRAM utilization figures reported herein are Vitis HLS 2026.1 synthesis estimates**, not measured physical board performance.

---

## Executive Summary

This report documents the end-to-end deployment pipeline of a compact Convolutional Neural Network (CNN) from Python floating-point training through hardware fixed-point quantization to synthesizable Verilog RTL for `xc7z020clg400-1` using `hls4ml` and AMD Vitis HLS `2026.1`.

1. **Task 1 (CNN Training):** A `6,430`-parameter (`25.12 KB` FP32) streaming-friendly CNN was trained on MNIST (`54,000` train / `6,000` validation / `10,000` test), achieving **`98.80%` test accuracy** (`0.0516` test loss). Every parameterized layer was constrained below `4,096` weights so on-chip implementation on Zynq-7020 remains practical.
2. **Task 2 (Fixed-Point Quantization):** Calibration dynamic-range profiling on `1,000` stratified training images guided an 8-bit Xilinx `ap_fixed` configuration (`W/B: ap_fixed<8,2>`, `Input: ap_fixed<8,2>`, `ReLU: ap_fixed<8,5>`, `Logits: ap_fixed<8,6>`), achieving **`98.73%` test accuracy** (`0.07 pp` drop across all `10,000` test images, `99.70%` Top-1 agreement with FP32) and a **`4.00×` raw weight memory reduction** (`25.12 KB → 6.28 KB`).
3. **Task 3 (`hls4ml` + 15-Point Vitis HLS Design-Space Exploration):** Converting the model via `hls4ml` (`io_type='io_stream'`, `Strategy='Resource'`, `ConvImplementation='LineBuffer'`) and sweeping `ReuseFactor` (`24–144`), precision (`6–16` bits), target clock (`5–15 ns`), convolution implementation, and per-layer dataflow-balanced reuse revealed that uniform `ReuseFactor` bottlenecks at `conv1` (`1,213 FPS` even as `fc1` is scaled down). Balancing `ReuseFactor` per layer (`conv1=9, conv2=36, conv3=216, fc1=432, fc_out=120`) with a `15.0 ns` (`66.7 MHz`) clock yielded **`optimal_balanced_fixed8_clk15`**:
   - **HLS C++ Accuracy (1,000 test images):** **`98.80%`** (`99.90%` FP32 agreement; Vitis `csim` on 100 images: `98.00%` / `100.00%` FP32 agreement, `max_diff <= 3.73e-07`)
   - **HLS Synthesis Estimates:** **`13,550` cycles (`174.0 µs` at `12.84 ns` est. clock)**, `II = 13,330` cycles (**`5,843 FPS`** at est. clock / **`5,001 FPS`** at target `15.0 ns`), **`+2.16 ns` positive timing slack** (`77.89 MHz` Fmax), **`86.38%` LUT (`45,954`)**, **`17.94%` FF (`19,083`)**, **`0.45%` DSP (`1`)**, **`22.50%` BRAM18K (`63`)**, and `79` generated Verilog `.v` RTL files. Compared to the feasible uniform `RF=72` baseline (`824.3 µs`, `1,213 FPS`, `97.95%` LUT, `-3.14 ns` slack), the final recommended design is **`4.74×` faster in latency**, **`4.82×` higher in throughput**, uses **`11.57 pp` fewer LUTs**, and **closes timing cleanly**.

---

## 1. Task 1 — CNN Training in Python (`task1_train_cnn.py`)

### 1.1 Dataset & Preprocessing
- **Dataset:** MNIST handwritten digits (`10` classes `0–9`, `28×28` grayscale).
- **Preprocessing:** Pixel intensities cast from `uint8 [0, 255]` to `float32` and scaled by `1/255.0` to `[0.0, 1.0]`, reshaped to `(28, 28, 1)`.
- **Splits:** Stratified 90/10 split of the official `60,000` training images (`scikit-learn` `train_test_split`, `random_state=42`) yielding **`54,000` train** and **`6,000` validation** images. The official **`10,000` test** set was held out untouched.

### 1.2 CNN Architecture (`6,430` Trainable Parameters)
The network avoids `Dropout` and `BatchNormalization` layers in the inference graph and separates every `Activation` into a standalone layer so `hls4ml` can assign explicit fixed-point types per tensor:

| # | Layer Name | Layer Type | Output Shape | Parameters (`Weights + Biases`) |
| :-: | :--- | :--- | :--- | ---: |
| 1 | `input_image` | `InputLayer` | `(28, 28, 1)` | 0 |
| 2 | `conv1` | `Conv2D(8, 3×3, valid, L2=1e-4)` | `(26, 26, 8)` | 80 (`72 + 8`) |
| 3 | `relu1` | `Activation('relu')` | `(26, 26, 8)` | 0 |
| 4 | `pool1` | `MaxPooling2D(2×2, stride=2)` | `(13, 13, 8)` | 0 |
| 5 | `conv2` | `Conv2D(12, 3×3, valid, L2=1e-4)` | `(11, 11, 12)` | 876 (`864 + 12`) |
| 6 | `relu2` | `Activation('relu')` | `(11, 11, 12)` | 0 |
| 7 | `pool2` | `MaxPooling2D(2×2, stride=2)` | `(5, 5, 12)` | 0 |
| 8 | `conv3` | `Conv2D(16, 3×3, valid, L2=1e-4)` | `(3, 3, 16)` | 1,744 (`1,728 + 16`) |
| 9 | `relu3` | `Activation('relu')` | `(3, 3, 16)` | 0 |
| 10 | `flatten` | `Flatten` | `(144,)` | 0 |
| 11 | `fc1` | `Dense(24, L2=1e-4)` | `(24,)` | 3,480 (`3,456 + 24`) |
| 12 | `relu4` | `Activation('relu')` | `(24,)` | 0 |
| 13 | `fc_out` | `Dense(10, L2=1e-4)` | `(10,)` | 250 (`240 + 10`) |
| 14 | `softmax` | `Activation('softmax')` | `(10,)` | 0 |
| **Total** | | | | **6,430 (`25.12 KB` FP32)** |

### 1.3 Training Configuration & Evaluation Results
- **Optimizer & Schedule:** `Adam` (`initial_lr = 1e-3`), `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)` (LR reduced to `5e-4` at epoch 19).
- **Loss & Regularization:** `SparseCategoricalCrossentropy` + L2 weight decay (`1e-4`), batch size `128`, `20` epochs, deterministic seed `42`, best checkpoint selected by `val_accuracy` (epoch `20/20`).
- **Measured Performance:**
  - **Training:** `99.36%` accuracy | `0.0384` loss
  - **Validation:** `98.43%` accuracy | `0.0733` loss
  - **Test (`N = 10,000`):** **`98.80%` accuracy** | **`0.0516` loss**
- **Saved Artifacts:** `models/mnist_cnn_fp32.keras`, `models/mnist_cnn_fp32.h5`, `results/task1_metrics.json`, `results/task1_training_curves.png`, `results/task1_confusion_matrix.png`.

![Task 1 Training Curves](results/task1_training_curves.png)
![Task 1 Confusion Matrix](results/task1_confusion_matrix.png)

---

## 2. Task 2 — Fixed-Point Quantization & Trade-Off Analysis (`task2_quantize_cnn.py`)

### 2.1 Dynamic Range Profiling & Precision Selection
Using a `1,000`-image stratified calibration subset drawn exclusively from the training split (`random_state=42`):
- **Weights & Biases:** All kernels and biases across all `5` parameterized layers lie strictly in `[-0.7654, +0.6634]`. Thus **`ap_fixed<8, 2>`** (signed range `[-2.0, +1.984375]`, step `2^-6 = 0.015625`) fits 100% of parameters with **zero saturation** and low quantization error (`RMSE <= 0.0046` across all layers).
- **Activations:** Hidden ReLU activations reach `2.48` (`relu1`), `6.38` (`relu2`), `12.24` (`relu3`), and `24.92` (`relu4`, 99.9th percentile `19.60`). Pre-softmax `fc_out` logits span `[-30.60, +22.99]`. Validation sweep selected **`ap_fixed<8, 5>`** (`[-16.0, +15.875]`, step `0.125`) for hidden ReLU activations and **`ap_fixed<8, 6>`** (`[-32.0, +31.75]`, step `0.25`) for logits, with **`ap_fixed<8, 2>`** input and **`ap_fixed<24, 10>`** internal accumulator.

### 2.2 Floating-Point vs. Primary 8-Bit Fixed-Point Comparison (`N = 10,000`)

| Measure | Floating-point model | Quantized model |
| :--- | :--- | :--- |
| **Weight/activation precision** | `float32` weights & activations | Weights: `ap_fixed<8, 2>`; Input: `ap_fixed<8, 2>`; ReLU acts: `ap_fixed<8, 5>`; Logits: `ap_fixed<8, 6>` |
| **Test accuracy** | `98.80%` | `98.73%` (`-0.07 pp` drop) |
| **Model/weight size** | `25.12 KB` raw weights (`25,720 B`) | `6.28 KB` raw weights (`6,430 B`, **`4.00×` reduction**) |
| **Output difference** | Reference (`FP32`) | Prob MAE = `0.00069`, Max `|Δp|` = `0.46355`, Top-1 agreement = `99.70%` |

*(Secondary framework-native reference via TensorFlow Lite Full-Integer INT8: `98.79%` test accuracy, `13.47 KB` `.tflite` total file size, `0.00052` probability MAE, `99.93%` Top-1 agreement.)*

### 2.3 Bit-Width Sweep & Representative Sample Outputs

| Configuration | Weight Format | Activation Format | Test Acc | Δ vs FP32 | Raw Weight Size | Top-1 Agreement |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `FP32` | `float32` | `float32` | `98.80%` | `0.00 pp` | `25.12 KB` | `100.00%` |
| `ap_fixed<16, 6>` | `ap_fixed<16, 6>` | `ap_fixed<16, 6>` | `98.79%` | `-0.01 pp` | `12.56 KB` | `99.99%` |
| `ap_fixed<12, 5>` | `ap_fixed<12, 5>` | `ap_fixed<12, 5>` | `98.79%` | `-0.01 pp` | `9.42 KB` | `99.88%` |
| `ap_fixed<10, 4>` | `ap_fixed<10, 4>` | `ap_fixed<10, 4>` | `98.09%` | `-0.71 pp` | `7.85 KB` | `98.63%` |
| **Primary Fixed-8** | **`ap_fixed<8, 2>`** | **`ap_fixed<8, 5>`** *(logits `<8,6>`)* | **`98.73%`** | **`-0.07 pp`** | **`6.28 KB`** | **`99.70%`** |
| `ap_fixed<6, 3/4>` | `ap_fixed<6, 3>` | `ap_fixed<6, 4>` | `96.20%` | `-2.60 pp` | `4.71 KB` | `96.40%` |
| `ap_fixed<4, 2/3>` | `ap_fixed<4, 2>` | `ap_fixed<4, 3>` | `67.89%` | `-30.91 pp` | `3.14 KB` | `68.09%` |

Representative test samples (first occurrence of digits `0–9` plus boundary disagreement sample `#646`):

| Test Index | True Digit | FP32 Pred (Prob) | Fixed-8 Pred (Prob) | True-Class Prob (`FP32 → Fixed-8`) | L1 Prob Diff |
| ---: | :-: | :--- | :--- | :--- | ---: |
| `3` | `0` | `0 (1.0000)` | `0 (1.0000)` | `1.0000 → 1.0000` | `0.00002` |
| `2` | `1` | `1 (0.9999)` | `1 (0.9999)` | `0.9999 → 0.9999` | `0.00004` |
| `1` | `2` | `2 (1.0000)` | `2 (1.0000)` | `1.0000 → 1.0000` | `0.00001` |
| `18` | `3` | `3 (0.5786)` | `3 (0.6189)` | `0.5786 → 0.6189` | `0.08299` |
| `4` | `4` | `4 (1.0000)` | `4 (1.0000)` | `1.0000 → 1.0000` | `0.00002` |
| `8` | `5` | `5 (0.9948)` | `5 (0.9928)` | `0.9948 → 0.9928` | `0.00423` |
| `11` | `6` | `6 (1.0000)` | `6 (1.0000)` | `1.0000 → 1.0000` | `0.00000` |
| `0` | `7` | `7 (1.0000)` | `7 (1.0000)` | `1.0000 → 1.0000` | `0.00000` |
| `61` | `8` | `8 (0.9985)` | `8 (0.9981)` | `0.9985 → 0.9981` | `0.00073` |
| `7` | `9` | `9 (0.9999)` | `9 (0.9999)` | `0.9999 → 0.9999` | `0.00006` |
| `646` *(borderline)* | `2` | `2 (0.4999)` | `4 (0.7994)` | `0.4999 → 0.1784` | `0.66190` |

### 2.4 Accuracy-vs-Hardware-Cost Trade-Off
Reducing precision from `float32` to 8-bit `ap_fixed` delivers a **`4.00×` weight memory compression** (`25.12 KB → 6.28 KB`), keeping all weights on-chip without external DDR accesses while sacrificing only **`0.07 pp`** of test accuracy. Notice that `ap_fixed<10,4>` (`98.09%`) performed slightly worse than `Fixed-8` (`98.73%`) because `ap_fixed<10,4>` constrained hidden activations to `[-8, +7.98]` (clipping `relu3`/`relu4` values up to `24.92`), confirming that **matching integer bits to profiled dynamic ranges matters as much as total bit-width**. Below 8 bits (`Fixed-6` at `96.20%`, `Fixed-4` at `67.89%`), post-training quantization hits a sharp accuracy cliff due to coarse quantization steps (`2^-2` to `2^-1`).

![Task 2 Quantization Trade-Off](results/task2_quantization_tradeoff.png)

---

## 3. Task 3 — `hls4ml` Conversion, Validation & Vitis HLS 2026.1 DSE (`task3_hls4ml_dse.py`, `task3_plot_dse.py`)

### 3.1 `hls4ml` Configuration & Generated Code Inspection
- **Target & Backend:** `backend='Vitis'`, `part='xc7z020clg400-1'`, `io_type='io_stream'` (AXI-Stream `hls::stream` FIFOs with `#pragma HLS INTERFACE axis`), `Strategy='Resource'`, `ConvImplementation='LineBuffer'`.
- **Precision Mapping:** Explicit lowercase per-layer types with `AP_RND, AP_SAT` (`fixed<W,I,RND,SAT>`), `accum='fixed<18,8,RND,SAT>'` on MAC layers, `result` matching `Fixed-8` activation widths (`fixed<8,5,RND,SAT>`) to avoid wide inter-layer FIFO BRAM bloat, and `softmax` (`Implementation='stable'`, `fixed<16,6>`).
- **Generated C++ Structure (`myproject.cpp` 97 lines, `parameters.h` 362 lines, `defines.h` 63 lines):** Uses `#pragma HLS DATAFLOW` pipelining across `conv_2d_cl`, `relu`, `pooling2d_cl`, `dense`, and `softmax` stages connected by sized `hls::stream` FIFOs (`depth = 676, 169, 121, 25, 9, 1`).

### 3.2 Two-Level C++ Validation Evidence
1. **MinGW `g++ 10.0.0` Shared DLL (`1,000` stratified MNIST test images):** Compiled `firmware/myproject.cpp` + `myproject_bridge.cpp` directly into a callable Windows DLL. For `Fixed-8` (both uniform and balanced RFs), HLS C++ achieved **`98.80%` accuracy**, **`99.90%` Top-1 agreement** with Python FP32, and `0.00055` probability MAE.
2. **Official Vitis HLS `csim_design` (`100` stratified MNIST test images):** Executed inside Vitis HLS 2026.1 (`tb_data/tb_input_features.dat`). Across all `Fixed-8`, `Fixed-10`, `Fixed-12`, and `Fixed-16` runs, Vitis `csim` achieved **`98.00%` accuracy / `100.00%` agreement with FP32** and matched the MinGW DLL to `<= 4.32e-07` (`Fixed-6`: `94.00%` acc, `max_diff = 5.07e-07`).

### 3.3 Complete 15-Point HLS Synthesis Estimates (`xc7z020clg400-1`)

| Experiment | Group | RF | Prec | Clk (Est / Tgt ns) | C++ Acc (1k) | Worst Lat (cyc / µs) | II (cyc) | Est. FPS | LUT (%) | FF (%) | DSP (%) | BRAM (%) | Fits |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rf72_fixed8_clk10` | Baseline | 72 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,730 / 824.3 | 62,722 | 1,213 | 52,110 (97.95%) | 22,377 (21.03%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf24_fixed8_clk10` | ReuseFactor | 24 | Fixed-8 | 21.25 / 10.0 | 98.80% | 21,193 / 450.4 | 21,170 | 2,223 | 73,212 (137.62%) | 23,315 (21.91%) | 1 (0.45%) | 109 (38.93%) | **NO** |
| `rf36_fixed8_clk10` | ReuseFactor | 36 | Fixed-8 | 15.02 / 10.0 | 98.80% | 35,296 / 530.3 | 35,282 | 1,886 | 62,243 (117.00%) | 22,327 (20.98%) | 1 (0.45%) | 93 (33.21%) | **NO** |
| `rf108_fixed8_clk10` | ReuseFactor | 108 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,774 / 824.9 | 62,722 | 1,213 | 49,207 (92.49%) | 22,232 (20.89%) | 1 (0.45%) | 70 (25.00%) | Yes |
| `rf144_fixed8_clk10` | ReuseFactor | 144 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,802 / 825.2 | 62,722 | 1,213 | 46,198 (86.84%) | 21,872 (20.56%) | 1 (0.45%) | 64 (22.86%) | Yes |
| `rf72_fixed6_clk10` | Precision | 72 | Fixed-6 | 13.14 / 10.0 | 95.20% | 62,729 / 824.3 | 62,722 | 1,213 | 50,030 (94.04%) | 18,984 (17.84%) | 1 (0.45%) | 40 (14.29%) | Yes |
| `rf72_fixed10_clk10` | Precision | 72 | Fixed-10 | 13.14 / 10.0 | 99.00% | 62,730 / 824.3 | 62,722 | 1,213 | 61,385 (115.39%) | 26,431 (24.84%) | 1 (0.45%) | 88 (31.43%) | **NO** |
| `rf72_fixed12_clk10` | Precision | 72 | Fixed-12 | 13.20 / 10.0 | 98.90% | 62,732 / 827.9 | 62,722 | 1,208 | 59,788 (112.38%) | 30,559 (28.72%) | 99 (45.00%) | 102 (36.43%) | **NO** |
| `rf72_fixed16_clk10` | Precision | 72 | Fixed-16 | 13.14 / 10.0 | 98.90% | 62,732 / 824.3 | 62,722 | 1,213 | 60,238 (113.23%) | 35,966 (33.80%) | 99 (45.00%) | 138 (49.29%) | **NO** |
| `rf72_fixed8_clk5` | Clock | 72 | Fixed-8 | 13.14 / 5.0 | 98.80% | 69,790 / 917.0 | 69,778 | 1,091 | 55,783 (104.86%) | 38,964 (36.62%) | 1 (0.45%) | 74 (26.43%) | **NO** |
| `rf72_fixed8_clk7_5` | Clock | 72 | Fixed-8 | 13.20 / 7.5 | 98.80% | 64,300 / 848.6 | 64,290 | 1,179 | 52,107 (97.95%) | 24,748 (23.26%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed8_clk15` | Clock | 72 | Fixed-8 | **13.20 / 15.0** | 98.80% | 63,511 / 838.2 | 63,506 | 1,193 | 51,375 (96.57%) | 19,405 (18.24%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed8_clk10_res_enc` | ConvImpl | 72 | Fixed-8 | 13.14 / 10.0 | 98.80% | 62,730 / 824.3 | 62,722 | 1,213 | 52,110 (97.95%) | 22,377 (21.03%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `balanced_rf_fixed8_clk10` | Balanced RF | per-layer | Fixed-8 | 11.91 / 10.0 | 98.80% | 9,530 / 113.5 | 9,410 | 8,924 | 53,390 (100.36%) | 22,175 (20.84%) | 1 (0.45%) | 73 (26.07%) | **NO** |
| **`optimal_balanced_fixed8_clk15` ★** | **Winner** | **per-layer** | **Fixed-8** | **12.84 / 15.0** | **98.80%** | **13,550 / 174.0** | **13,330** | **5,843** | **45,954 (86.38%)** | **19,083 (17.94%)** | **1 (0.45%)** | **63 (22.50%)** | **Yes** |

### 3.4 Decision-Variable Findings & Final Recommended Design (`optimal_balanced_fixed8_clk15`)
- **Sweep A (`ReuseFactor`):** Uniform `RF <= 36` exceeds `xc7z020` LUT capacity (`117%–138%`), while `RF = 72, 108, 144` fit (`97.95% → 86.84%` LUTs) with identical `II = 62,722` cycles (`1,213 FPS`) because `conv1` (`28×28` spatial pixels × `RF=72`) bottlenecks the dataflow pipeline.
- **Sweep B (Precision):** Fixed-8 preserves `98.80%` C++ accuracy and fits in LUTs (`<= 97.95%`), whereas Fixed-10/12/16 exceed `112%` LUTs and Fixed-6 drops to `95.20%`. At 12–16 bits, Vitis HLS automatically binds multipliers to `99` `DSP48E1` slices (`45%`), whereas at `<= 10` bits Vitis implements narrow multipliers in LUT fabric (`DSP = 1`).
- **Sweep C (Target Clock):** Over-constraining to `5.0 ns` fails timing (`-8.14 ns` slack) and inflates FFs (`38,964`) and LUTs (`104.86%`). Relaxing to `15.0 ns` (`66.7 MHz`) achieves positive timing slack (`+1.80 ns` on uniform `RF=72`, `+2.16 ns` on `optimal_balanced_fixed8_clk15`).
- **Sweep D (`ConvImplementation` & Per-Layer Dataflow Balancing):** `Encoded` convolution is unsupported in the `Vitis` backend and automatically falls back to `LineBuffer`. Meanwhile, matching each layer's `ReuseFactor` to its pixel throughput (`conv1=9`, `conv2=36`, `conv3=216`, `fc1=432`, `fc_out=120`) in `optimal_balanced_fixed8_clk15` breaks the `conv1` bottleneck while heavily time-multiplexing `fc1` and `conv3`, making it the **sole feasible Pareto-optimal winner** (`86.38%` LUT, `17.94%` FF, `22.50%` BRAM, `+2.16 ns` slack, `174.0 µs` latency, `5,843 FPS`, `98.80%` accuracy).

![Task 3 ReuseFactor Sweep](results/task3/fig1_reuse_factor_sweep.png)
![Task 3 Precision Sweep](results/task3/fig2_precision_sweep.png)
![Task 3 Clock Sweep](results/task3/fig3_clock_period_sweep.png)
![Task 3 Strategy and Balanced RF](results/task3/fig4_strategy_conv_comparison.png)
![Task 3 Pareto Decision Map](results/task3/fig5_pareto_decision_map.png)

---

## 4. Limitations & Future Work
1. **HLS Synthesis Estimates vs. Physical Board Measurements:** All hardware metrics come from Vitis HLS `csynth_design`. Vivado out-of-context / full place-and-route (`impl`), AXI-DMA / Zynq PS wrapper integration, and on-board execution on PYNQ-Z2 / Zynq-7020 are required for measured clock frequency, power, and end-to-end throughput.
2. **LUT-Bound Narrow Multipliers (`DSP = 1`):** For `<= 10`-bit `ap_fixed` weights, Vitis HLS `2026.1` maps multipliers to LUTs rather than the `220` available `DSP48E1` slices (`219` DSPs unused). Adding `#pragma HLS BIND_OP variable=... op=mul impl=dsp` or packing dual 8-bit MACs into a single 25×18 `DSP48E1` could cut LUT utilization well below `50%`.
3. **Post-Training Quantization (PTQ) Cliff Below 8 Bits:** PTQ degrades sharply at 6 bits (`95.20%`) and 4 bits (`67.89%`). Quantization-Aware Training (QAT via QKeras / HGQ2) would enable 4-bit or 6-bit weights/activations with minimal accuracy loss.
4. **Windows Toolchain & Path Constraints:** Vitis HLS `2026.1` on Windows (`vitis-run --mode hls`) failed on workspace paths containing spaces, requiring staging in a spaceless temporary directory (`C:\Users\user\AppData\Local\Temp\hls4ml_dse`), and `Encoded` convolution is unsupported in the `Vitis` backend.
5. **Assignment Scope Note:** Although the assignment brief mentions comparing against a manual Vivado HLS implementation in its objective, only Tasks 1–3 (`hls4ml` flow) were specified and executed.

---

## 5. Submission Deliverables Index
- **Training & Evaluation (Task 1):** `task1_train_cnn.py`, `models/mnist_cnn_fp32.keras`, `models/mnist_cnn_fp32.h5`, `results/task1_metrics.json`, `results/task1_training_curves.png`, `results/task1_confusion_matrix.png`, `README.md`.
- **Quantization & Comparison (Task 2):** `task2_quantize_cnn.py`, `models/mnist_cnn_fixed8_weights.keras`, `models/mnist_cnn_int8.tflite`, `results/quantization_config.json`, `results/task2_metrics.json`, `results/task2_comparison_table.md`, `results/task2_quantization_tradeoff.png`.
- **`hls4ml` Conversion, Validation, Synthesis & DSE (Task 3):** `task3_hls4ml_dse.py`, `task3_plot_dse.py`, `hls4ml_prj/optimal_balanced_fixed8_clk15/`, `hls4ml_prj/rf72_fixed8_clk10/`, `results/task3/dse_results.json`, `results/task3/dse_results.csv`, `results/task3/task3_decision_guide.md`, `results/task3/reports/`, `results/task3/rtl_optimal/`, `results/task3/rtl_baseline/`, `results/task3/fig1..fig5_*.png`.
- **Technical Report:** `REPORT.md`, `CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf`, `generate_report_pdf.py`.
