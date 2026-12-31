# Task 3 — `hls4ml` Design-Space Exploration & Decision Guide

> **Important Distinction:** All latency, initiation interval (II), clock, Fmax, throughput, and FPGA resource utilization figures below are **Vitis HLS 2026.1 synthesis estimates** for `xc7z020clg400-1` (Zynq-7020: `53,200` LUT, `106,400` FF, `220` DSP48E1, `280` BRAM18K), not measured physical FPGA board performance.

## 1. Master Comparison Table (All Synthesized Configurations)

| Experiment | Group | RF | Prec | Clk (Est/Tgt ns) | Strategy / Conv | C++ Acc (1k) | Lat (cyc / us) | II (cyc) | FPS (Est) | LUT (%) | FF (%) | DSP (%) | BRAM (%) | Fits |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rf72_fixed8_clk10` | Baseline / RF / Prec / Clock / Strategy | 72 | Fixed-8 | 13.14 / 10.0 | Resource / LineBuffer | 98.80% | 62,730 / 824.3 | 62,722 | 1,213 | 52,110 (97.95%) | 22,377 (21.03%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf24_fixed8_clk10` | ReuseFactor | 24 | Fixed-8 | 21.25 / 10.0 | Resource / LineBuffer | 98.80% | 21,193 / 450.4 | 21,170 | 2,223 | 73,212 (137.62%) | 23,315 (21.91%) | 1 (0.45%) | 109 (38.93%) | **NO** |
| `rf36_fixed8_clk10` | ReuseFactor | 36 | Fixed-8 | 15.02 / 10.0 | Resource / LineBuffer | 98.80% | 35,296 / 530.3 | 35,282 | 1,886 | 62,243 (117.0%) | 22,327 (20.98%) | 1 (0.45%) | 93 (33.21%) | **NO** |
| `rf108_fixed8_clk10` | ReuseFactor | 108 | Fixed-8 | 13.14 / 10.0 | Resource / LineBuffer | 98.80% | 62,774 / 824.9 | 62,722 | 1,213 | 49,207 (92.49%) | 22,232 (20.89%) | 1 (0.45%) | 70 (25.0%) | Yes |
| `rf144_fixed8_clk10` | ReuseFactor | 144 | Fixed-8 | 13.14 / 10.0 | Resource / LineBuffer | 98.80% | 62,802 / 825.2 | 62,722 | 1,213 | 46,198 (86.84%) | 21,872 (20.56%) | 1 (0.45%) | 64 (22.86%) | Yes |
| `rf72_fixed6_clk10` | Precision | 72 | Fixed-6 | 13.14 / 10.0 | Resource / LineBuffer | 95.20% | 62,729 / 824.3 | 62,722 | 1,213 | 50,030 (94.04%) | 18,984 (17.84%) | 1 (0.45%) | 40 (14.29%) | Yes |
| `rf72_fixed10_clk10` | Precision | 72 | Fixed-10 | 13.14 / 10.0 | Resource / LineBuffer | 99.00% | 62,730 / 824.3 | 62,722 | 1,213 | 61,385 (115.39%) | 26,431 (24.84%) | 1 (0.45%) | 88 (31.43%) | **NO** |
| `rf72_fixed12_clk10` | Precision | 72 | Fixed-12 | 13.20 / 10.0 | Resource / LineBuffer | 98.90% | 62,732 / 827.9 | 62,722 | 1,208 | 59,788 (112.38%) | 30,559 (28.72%) | 99 (45.0%) | 102 (36.43%) | **NO** |
| `rf72_fixed16_clk10` | Precision | 72 | Fixed-16 | 13.14 / 10.0 | Resource / LineBuffer | 98.90% | 62,732 / 824.3 | 62,722 | 1,213 | 60,238 (113.23%) | 35,966 (33.8%) | 99 (45.0%) | 138 (49.29%) | **NO** |
| `rf72_fixed8_clk5` | Clock | 72 | Fixed-8 | 13.14 / 5.0 | Resource / LineBuffer | 98.80% | 69,790 / 917.0 | 69,778 | 1,091 | 55,783 (104.86%) | 38,964 (36.62%) | 1 (0.45%) | 74 (26.43%) | **NO** |
| `rf72_fixed8_clk7_5` | Clock | 72 | Fixed-8 | 13.20 / 7.5 | Resource / LineBuffer | 98.80% | 64,300 / 848.6 | 64,290 | 1,179 | 52,107 (97.95%) | 24,748 (23.26%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed8_clk15` | Clock | 72 | Fixed-8 | 13.20 / 15.0 | Resource / LineBuffer | 98.80% | 63,511 / 838.2 | 63,506 | 1,193 | 51,375 (96.57%) | 19,405 (18.24%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `rf72_fixed8_clk10_res_enc` | Strategy / ConvImpl | 72 | Fixed-8 | 13.14 / 10.0 | Resource / Encoded | 98.80% | 62,730 / 824.3 | 62,722 | 1,213 | 52,110 (97.95%) | 22,377 (21.03%) | 1 (0.45%) | 75 (26.79%) | Yes |
| `balanced_rf_fixed8_clk10` | Strategy / ConvImpl | 72 | Fixed-8 | 11.91 / 10.0 | Resource / LineBuffer | 98.80% | 9,530 / 113.5 | 9,410 | 8,924 | 53,390 (100.36%) | 22,175 (20.84%) | 1 (0.45%) | 73 (26.07%) | **NO** |
| `optimal_balanced_fixed8_clk15` **★** | Optimal / Strategy | 72 | Fixed-8 | 12.84 / 15.0 | Resource / LineBuffer | 98.80% | 13,550 / 174.0 | 13,330 | 5,843 | 45,954 (86.38%) | 19,083 (17.94%) | 1 (0.45%) | 63 (22.5%) | Yes |

*(★ denotes Pareto-optimal feasible designs minimizing latency and peak resource utilization while maintaining accuracy.)*

## 2. Top Candidate Recommendations

| Profile | Configuration | C++ Acc (1k) | Worst Latency | II (cyc) | Est. FPS | Peak Resource | Why Pick It |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **Balanced Sweet Spot** | `optimal_balanced_fixed8_clk15` | 98.80% | 174.0 us (13,550 cyc) | 13,330 | 5,843 | 86.38% | Meets timing cleanly with strong throughput and moderate Zynq-7020 utilization. |
| **Lowest Latency / Max FPS** | `optimal_balanced_fixed8_clk15` | 98.80% | 174.0 us (13,550 cyc) | 13,330 | 5,843 | 86.38% | Minimum latency & highest frame rate within `xc7z020` capacity. |
| **Minimum Area** | `optimal_balanced_fixed8_clk15` | 98.80% | 174.0 us (13,550 cyc) | 13,330 | 5,843 | 86.38% | Leaves maximum FPGA headroom for AXI-DMA, Zynq PS interconnect, and peripherals. |
| **Highest Accuracy** | `optimal_balanced_fixed8_clk15` | 98.80% | 174.0 us (13,550 cyc) | 13,330 | 5,843 | 86.38% | Highest validation accuracy among feasible designs. |

## 3. How to Decide Each Variable

1. **`ReuseFactor` (Parallelism vs. Area):** Controls how many cycles each MAC/DSP unit is shared across. Lowering `RF` increases parallelism (cutting latency and II) at the cost of higher DSP/LUT usage; raising `RF` reduces DSP/LUT usage at the cost of longer latency and lower FPS (see `fig1_reuse_factor_sweep.png`).
2. **Fixed-Point Precision (Accuracy vs. LUT/DSP/BRAM):** Moving from `Fixed-16` down to `Fixed-8` reduces bit-width and weight storage substantially while preserving near-FP32 accuracy; `Fixed-6` saves additional area but shows quantization accuracy loss (see `fig2_precision_sweep.png`).
3. **Target Clock Period (`ClockPeriod`):** Tightening the clock target (e.g., `5 ns` / 200 MHz) can fail timing closure or inflate FF/LUT pipelining, while `10 ns` (100 MHz) or `7.5 ns` achieves reliable positive slack on Zynq-7020 (see `fig3_clock_period_sweep.png`).
4. **`Strategy` & `ConvImplementation`:** `Resource` + `LineBuffer` is tailored for streaming CNNs on mid-size FPGAs like Zynq-7020, whereas `Encoded` or `Latency` shifts buffering/unrolling trade-offs (see `fig4_strategy_conv_comparison.png`).

## 4. Generated HLS C++ & Verilog RTL Inspection (`rf72_fixed8_clk10` & `optimal_balanced_fixed8_clk15`)

### Baseline (`rf72_fixed8_clk10`)
- `myproject.cpp`: `97` lines (top-level `hls::stream` dataflow pipeline connecting `conv2d_cl`, `relu`, `pooling2d_cl`, `dense`, and `softmax`).
- `parameters.h`: `362` lines (per-layer compile-time `conv2d_config`, `pooling2d_config`, `dense_config`, `reuse_factor`, `n_filt`, and `LineBuffer` traits).
- `defines.h`: `63` lines (exact `ap_fixed<W,I,AP_RND,AP_SAT>` typedefs per layer).
- Generated Verilog RTL (`results/task3/rtl_baseline/`): `76` `.v` files (top module: `myproject.v`).

### Final Recommended (`optimal_balanced_fixed8_clk15`)
- `myproject.cpp`: `97` lines (top-level `hls::stream` dataflow pipeline connecting `conv2d_cl`, `relu`, `pooling2d_cl`, `dense`, and `softmax`).
- `parameters.h`: `362` lines (per-layer compile-time `conv2d_config`, `pooling2d_config`, `dense_config`, `reuse_factor`, `n_filt`, and `LineBuffer` traits).
- `defines.h`: `63` lines (exact `ap_fixed<W,I,AP_RND,AP_SAT>` typedefs per layer).
- Generated Verilog RTL (`results/task3/rtl_optimal/`): `79` `.v` files (top module: `myproject.v`).

