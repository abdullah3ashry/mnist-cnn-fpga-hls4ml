# Task 2 — Quantization Comparison & Analysis

## 1. Floating-Point vs. Primary 8-Bit Fixed-Point Comparison

| Measure | Floating-point model | Quantized model |
| :--- | :--- | :--- |
| Weight/activation precision | `float32` weights & activations | Weights: `ap_fixed<8, 2>`; Input: `ap_fixed<8, 2>`; ReLU acts: `ap_fixed<8, 5>`; Logits: `ap_fixed<8, 6>` |
| Test accuracy | 98.80% | 98.73% (Δ = +0.07 pp) |
| Model/weight size | 25.12 KB raw weights (25,720 B) | 6.28 KB raw weights (6,430 B, **4.00× reduction**) |
| Output difference | Reference (FP32) | Prob MAE = 0.00069, Max |Δp| = 0.46355, Top-1 agreement = 99.70% |

## 2. Precision Sweep (Full 10,000-Image MNIST Test Set)

| Configuration | Weights | Activations | Test Accuracy | Δ vs FP32 | Raw Weight Size | Top-1 Agreement |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| FP32 | `float32` | `float32` | 98.80% | +0.00 pp | 25.12 KB | 100.00% |
| ap_fixed<16,6> | `ap_fixed<16, 6>` | `ap_fixed<16, 6>` | 98.79% | +0.01 pp | 12.56 KB | 99.99% |
| ap_fixed<12,5> | `ap_fixed<12, 5>` | `ap_fixed<12, 5>` | 98.79% | +0.01 pp | 9.42 KB | 99.88% |
| ap_fixed<10,4> | `ap_fixed<10, 4>` | `ap_fixed<10, 4>` | 98.09% | +0.71 pp | 7.85 KB | 98.63% |
| Fixed-8 (W<8,2> A<8,5>) | `ap_fixed<8, 2>` | `ap_fixed<8, 5>` | 98.73% | +0.07 pp | 6.28 KB | 99.70% |
| ap_fixed<6,3/4> | `ap_fixed<6, 3>` | `ap_fixed<6, 4>` | 96.20% | +2.60 pp | 4.71 KB | 96.40% |
| ap_fixed<4,2/3> | `ap_fixed<4, 2>` | `ap_fixed<4, 3>` | 67.89% | +30.91 pp | 3.14 KB | 68.09% |
| TFLite Full-INT8 (ref) | `int8` | `int8` | 98.79% | +0.01 pp | 13.47 KB (`.tflite` total) | 99.93% |

## 3. Representative Test Sample Outputs

| Test Index | True Digit | FP32 Pred (Prob) | Quantized Pred (Prob) | True-Class Prob (FP32 → Fixed-8) | L1 Prob Diff |
| ---: | ---: | :--- | :--- | :--- | ---: |
| 3 | 0 | 0 (1.0000) | 0 (1.0000) | 1.0000 → 1.0000 | 0.00002 |
| 2 | 1 | 1 (0.9999) | 1 (0.9999) | 0.9999 → 0.9999 | 0.00004 |
| 1 | 2 | 2 (1.0000) | 2 (1.0000) | 1.0000 → 1.0000 | 0.00001 |
| 18 | 3 | 3 (0.5786) | 3 (0.6189) | 0.5786 → 0.6189 | 0.08299 |
| 4 | 4 | 4 (1.0000) | 4 (1.0000) | 1.0000 → 1.0000 | 0.00002 |
| 8 | 5 | 5 (0.9948) | 5 (0.9928) | 0.9948 → 0.9928 | 0.00423 |
| 11 | 6 | 6 (1.0000) | 6 (1.0000) | 1.0000 → 1.0000 | 0.00000 |
| 0 | 7 | 7 (1.0000) | 7 (1.0000) | 1.0000 → 1.0000 | 0.00000 |
| 61 | 8 | 8 (0.9985) | 8 (0.9981) | 0.9985 → 0.9981 | 0.00073 |
| 7 | 9 | 9 (0.9999) | 9 (0.9999) | 0.9999 → 0.9999 | 0.00006 |
| 646 | 2 | 2 (0.4999) | 4 (0.7994) | 0.4999 → 0.1784 | 0.66190 |

## 4. Accuracy-vs-Hardware-Cost Trade-Off

- **Why 8-bit fixed-point is the sweet spot for `xc7z020clg400-1`:** Reducing bit-width from 32-bit floating-point to 8-bit `ap_fixed` shrinks parameter memory by **4×** (25.12 KB → 6.28 KB), allowing all 6,430 weights to reside easily in on-chip LUTRAM/FFs or just a few 18 Kb BRAM blocks without external DDR traffic.
- **DSP & LUT savings:** A single Xilinx `DSP48E1` slice (25×18 multiplier) natively implements low-precision fixed-point MACs with far lower LUT overhead and shorter critical path than IEEE-754 FP32 adders/multipliers, enabling higher clock frequencies and lower reuse factors.
- **Graceful degradation vs. quantization cliff:** Bit-widths from 16-bit down to 8-bit retain near-FP32 accuracy because weights and ReLU activations remain well inside their integer dynamic range while keeping sufficient fractional resolution. Pushing below 6-bit (e.g., 4-bit PTQ) leaves too few fractional levels, causing steep accuracy degradation unless quantization-aware training (QAT) is applied.
