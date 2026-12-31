# MNIST CNN Training, Quantization, and FPGA HLS (`hls4ml`)

**Course:** CIE 452 — Advanced Computer Architecture (Fall 2026)  
**Target FPGA:** `xc7z020clg400-1` (Zynq-7020)  
**Toolchains:** TensorFlow `2.22.1` / Keras `3.16.0`, `hls4ml 1.4.0`, AMD Vivado / Vitis HLS `2026.1`

---

## Project Status

- **Task 1 (CNN Training in Python):** Complete
- **Task 2 (Fixed-Point Quantization & Evaluation):** Complete
- **Task 3 (`hls4ml` Conversion, Simulation, & Vitis HLS Synthesis):** Complete (15-point multi-variable DSE + optimal balanced configuration)
- **Technical Report:** Complete ([CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf](CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf) & [REPORT.md](REPORT.md))

---

## Environment Setup & Reproduction

```powershell
# 1. Create Python 3.12 virtual environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Run Task 1 — Train and evaluate FP32 CNN
.venv\Scripts\python.exe task1_train_cnn.py

# 3. Run Task 2 — Profile ranges, quantize (ap_fixed & TFLite INT8), and check hls4ml parsing
.venv\Scripts\python.exe task2_quantize_cnn.py

# 4. Run Task 3 — hls4ml conversion, C++ validation, Vitis HLS 2026.1 synthesis sweep, & decision plots
.venv\Scripts\python.exe task3_hls4ml_dse.py --all
.venv\Scripts\python.exe task3_plot_dse.py
```

### Dataset & Preprocessing
- **Dataset:** MNIST (handwritten digits `0–9`, `28×28×1` grayscale).
- **Normalization:** Cast `uint8` pixel intensities `[0, 255]` to `float32` and divide by `255.0` to `[0.0, 1.0]`.
- **Splits:** Stratified 90/10 split of the official 60,000 training images (`random_state=42`) into **54,000 train** and **6,000 validation** images; the official **10,000 test** set is kept untouched. Task 2 uses a 1,000-image stratified calibration subset drawn from the training split.

---

## Task 1 — FP32 CNN Architecture & Results

**Total Parameters:** `6,430` (`25.12 KB` in `float32`; every layer has `< 4,096` weights for clean `xc7z020clg400-1` `io_stream` synthesis).

| Layer | Type | Output Shape | Parameters (Weights + Biases) |
| :--- | :--- | :--- | ---: |
| `input_image` | `InputLayer` | `(28, 28, 1)` | 0 |
| `conv1` | `Conv2D(8, 3×3, valid)` | `(26, 26, 8)` | 80 (`72 + 8`) |
| `relu1` | `Activation('relu')` | `(26, 26, 8)` | 0 |
| `pool1` | `MaxPooling2D(2×2)` | `(13, 13, 8)` | 0 |
| `conv2` | `Conv2D(12, 3×3, valid)` | `(11, 11, 12)` | 876 (`864 + 12`) |
| `relu2` | `Activation('relu')` | `(11, 11, 12)` | 0 |
| `pool2` | `MaxPooling2D(2×2)` | `(5, 5, 12)` | 0 |
| `conv3` | `Conv2D(16, 3×3, valid)` | `(3, 3, 16)` | 1,744 (`1,728 + 16`) |
| `relu3` | `Activation('relu')` | `(3, 3, 16)` | 0 |
| `flatten` | `Flatten` | `(144,)` | 0 |
| `fc1` | `Dense(24)` | `(24,)` | 3,480 (`3,456 + 24`) |
| `relu4` | `Activation('relu')` | `(24,)` | 0 |
| `fc_out` | `Dense(10)` | `(10,)` | 250 (`240 + 10`) |
| `softmax` | `Activation('softmax')` | `(10,)` | 0 |

- **Training Config:** Adam (`lr=1e-3`, `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)`), `SparseCategoricalCrossentropy`, L2 decay `1e-4`, batch size `128`, `20` epochs (best validation checkpoint at epoch 20).
- **Train:** `99.36%` accuracy / `0.0384` loss
- **Validation:** `98.43%` accuracy / `0.0733` loss
- **Test:** `98.80%` accuracy / `0.0516` loss

---

## Task 2 — Hardware Fixed-Point Quantization Summary

Using dynamic ranges measured on the 1,000-image calibration subset (`|w| <= 0.765`, hidden ReLU `<= 24.92`, logits `in [-30.60, +22.99]`), the selected primary 8-bit `ap_fixed` configuration achieves near-lossless accuracy with a **4.00×** parameter footprint reduction:

| Measure | Floating-point model | Quantized model |
| :--- | :--- | :--- |
| Weight/activation precision | `float32` weights & activations | Weights: `ap_fixed<8, 2>`; Input: `ap_fixed<8, 2>`; ReLU acts: `ap_fixed<8, 5>`; Logits: `ap_fixed<8, 6>` |
| Test accuracy | `98.80%` | `98.73%` (drop: `0.07 pp`) |
| Model/weight size | `25.12 KB` raw weights (`25,720 B`) | `6.28 KB` raw weights (`6,430 B`, **4.00× reduction**) |
| Output difference | Reference (`FP32`) | Prob MAE = `0.00069`, Max `|Δp|` = `0.46355`, Top-1 agreement = `99.70%` |

*(Secondary TensorFlow Lite full-integer INT8 reference: `98.79%` test accuracy, `13.47 KB` `.tflite` file, `99.93%` top-1 agreement with FP32.)*

---

## Task 3 — `hls4ml` Conversion & Vitis HLS 2026.1 DSE Highlights

*(All latency, II, clock, throughput, and utilization numbers are **Vitis HLS 2026.1 synthesis estimates** for `xc7z020clg400-1`, not measured physical board performance.)*

- **Baseline (`rf72_fixed8_clk10`):** `98.80%` HLS C++ accuracy (1,000 imgs), `98.00%` / `100%` FP32 agreement in Vitis `csim` (100 imgs), `62,730` cycles (`824.3 us`), `1,213 FPS`, `52,110` LUT (`97.95%`), `22,377` FF (`21.03%`), `1` DSP (`0.45%`), `75` BRAM18K (`26.79%`), `76` Verilog `.v` RTL files.
- **Minimum Area (`rf144_fixed8_clk10`):** `86.84%` LUT (`46,198`), `22.86%` BRAM (`64`), `98.80%` C++ accuracy, `825.2 us` latency.
- **Timing Closed (`rf72_fixed8_clk15`):** `+1.80 ns` slack (`13.20 / 15.0 ns`), `96.57%` LUT, `98.80%` C++ accuracy.
- **Final Recommended Winner (`optimal_balanced_fixed8_clk15`):** Per-layer balanced RF (`conv1=9, conv2=36, conv3=216, fc1=432, fc_out=120`), Fixed-8, `15.0 ns` clock — `98.80%` C++ acc (1k imgs), `13,550` cycles (`174.0 us`, **4.74× faster**), `5,843 FPS` (**4.82× throughput**), `+2.16 ns` positive timing slack (`77.89 MHz`), `45,954` LUT (`86.38%`), `19,083` FF (`17.94%`), `1` DSP (`0.45%`), `63` BRAM18K (`22.50%`), `79` Verilog `.v` RTL files.
- See [REPORT.md](REPORT.md), [CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf](CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf), [results/task3/task3_decision_guide.md](results/task3/task3_decision_guide.md), and `results/task3/fig1..fig5_*.png`.

---

## Repository Structure

```text
├── CIE452_Assignment_FPGA_HLS_hls4ml.pdf   # Assignment specification
├── CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf  # Final 6-page technical report (PDF)
├── REPORT.md                               # Final technical report (Markdown)
├── generate_report_pdf.py                  # Reproducible PDF report generator
├── AGENTS.md                               # Workspace rule (auto-maintains PROGRESS.md)
├── PROGRESS.md                             # Session handoff tracker & verified metrics
├── README.md                               # Project overview & reproduction guide
├── requirements.txt                        # Pinned Python dependencies
├── task1_train_cnn.py                      # Task 1: CNN training & evaluation
├── task2_quantize_cnn.py                   # Task 2: Fixed-point quantization & hls4ml check
├── task3_hls4ml_dse.py                     # Task 3: hls4ml conversion, validation & Vitis DSE
├── task3_plot_dse.py                       # Task 3: DSE decision graphs & guide generator
├── models/
│   ├── mnist_cnn_fp32.keras                # Best FP32 checkpoint (Keras 3 format)
│   ├── mnist_cnn_fp32.h5                   # Best FP32 checkpoint (HDF5 copy)
│   ├── mnist_cnn_fixed8_weights.keras      # FP32 graph with ap_fixed<8,2>-snapped weights
│   └── mnist_cnn_int8.tflite               # TFLite full-integer INT8 reference model
├── hls4ml_prj/                             # Generated hls4ml C++ projects & synthesis outputs
└── results/
    ├── task1_metrics.json                  # Task 1 architecture, config, history, & metrics
    ├── task1_training_curves.png           # Train/val accuracy and loss curves
    ├── task1_confusion_matrix.png          # FP32 test confusion matrix (N = 10,000)
    ├── quantization_config.json            # Per-layer ap_fixed map for Task 3 hls4ml
    ├── task2_metrics.json                  # Calibration ranges, sweep, & sample comparisons
    ├── task2_comparison_table.md           # Formatted Task 2 comparison & trade-off report
    ├── task2_quantization_tradeoff.png     # 4-panel quantization analysis plots
    └── task3/
        ├── dse_results.json / .csv         # Full 14-point HLS synthesis & validation dataset
        ├── task3_decision_guide.md         # Master comparison table & variable selection guide
        ├── fig1..fig5_*.png                # Decision plots (RF, Precision, Clock, Strategy, Pareto)
        ├── reports/                        # Per-run csynth.rpt/.xml, csim logs, hls_config.json
        ├── rtl_baseline/                   # Clean Verilog RTL for rf72_fixed8_clk10 (76 .v files)
        ├── rtl_balanced/                   # Clean Verilog RTL for balanced_rf_fixed8_clk10
        └── rtl_optimal/                    # Clean Verilog RTL for optimal_balanced_fixed8_clk15 (79 .v files)
```
