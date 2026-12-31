"""Generate CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf from verified Task 1-3 results."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
TASK3_DIR = RESULTS_DIR / "task3"
OUT_PDF = BASE_DIR / "CIE452_Technical_Report_MNIST_FPGA_hls4ml.pdf"

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#1F6E8C")
LIGHT_BG = colors.HexColor("#F2F6FA")
WARN_BG = colors.HexColor("#FFF6E5")
WARN_BORDER = colors.HexColor("#D97706")
GRID_GRAY = colors.HexColor("#CBD5E1")
WINNER_BG = colors.HexColor("#E8F5E9")


def scaled_image(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def styled_table(data: list[list], col_widths: list[float], highlight_rows: set[int] | None = None, font_size: float = 8.0) -> Table:
    s_hdr = ParagraphStyle("TblHdr", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size + 2.0, textColor=colors.white)
    s_cell = ParagraphStyle("TblCell", fontName="Helvetica", fontSize=font_size, leading=font_size + 2.0, textColor=colors.black)
    s_cell_b = ParagraphStyle("TblCellB", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size + 2.0, textColor=colors.black)

    wrapped_data: list[list] = []
    for r_idx, row in enumerate(data):
        row_style = s_hdr if r_idx == 0 else (s_cell_b if highlight_rows and r_idx in highlight_rows else s_cell)
        wrapped_row = []
        for cell in row:
            if isinstance(cell, str):
                safe = cell.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                wrapped_row.append(Paragraph(safe, row_style))
            else:
                wrapped_row.append(cell)
        wrapped_data.append(wrapped_row)

    tbl = Table(wrapped_data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID_GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if highlight_rows:
        for r in highlight_rows:
            cmds.append(("BACKGROUND", (0, r), (-1, r), WINNER_BG))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.6 * inch, 0.42 * inch, "CIE 452 — CNN-to-FPGA Design Using hls4ml & Vitis HLS 2026.1 (xc7z020clg400-1)")
    canvas.drawRightString(letter[0] - 0.6 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    t1 = json.loads((RESULTS_DIR / "task1_metrics.json").read_text(encoding="utf-8"))
    t2 = json.loads((RESULTS_DIR / "task2_metrics.json").read_text(encoding="utf-8"))
    t3 = json.loads((TASK3_DIR / "dse_results.json").read_text(encoding="utf-8"))
    t3_by_name = {r["exp_name"]: r for r in t3}

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title="CIE 452 Technical Report: MNIST CNN to FPGA via hls4ml",
        author="Abdullah Abdelsamea Mohamed",
    )
    avail_w = letter[0] - 1.2 * inch

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, alignment=TA_LEFT, spaceAfter=4)
    s_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=10, leading=13.5, textColor=TEAL, spaceAfter=10)
    s_h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=5)
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13.5, textColor=TEAL, spaceBefore=8, spaceAfter=3)
    s_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.2, leading=13, alignment=TA_JUSTIFY, spaceAfter=5)
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=3)
    s_cap = ParagraphStyle("CapCustom", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.2, leading=10.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceBefore=2, spaceAfter=8)
    s_callout = ParagraphStyle("CalloutCustom", parent=styles["Normal"], fontSize=8.8, leading=12, textColor=colors.HexColor("#7C2D12"))

    story = []

    # Header
    story.append(Paragraph("Zewail City of Science and Technology | Advanced Computer Architecture [CIE 452] — Fall 2026", s_sub))
    story.append(Paragraph("CNN Training, Fixed-Point Quantization, and FPGA RTL Generation Using hls4ml and Vitis HLS 2026.1", s_title))
    story.append(Paragraph(
        "<b>Author:</b> Abdullah Abdelsamea Mohamed &nbsp;|&nbsp; "
        "<b>Target FPGA:</b> Xilinx Zynq-7020 (xc7z020clg400-1) &nbsp;|&nbsp; "
        "<b>Repository:</b> https://github.com/abdullah3ashry/mnist-cnn-fpga-hls4ml",
        s_body,
    ))

    # Important distinction callout
    callout_tbl = Table(
        [[Paragraph(
            "<b>Important Distinction (HLS Synthesis Estimates vs. Physical Board Deployment):</b> "
            "RTL generation and Vitis HLS synthesis do not by themselves demonstrate physical FPGA deployment. "
            "Because no physical FPGA hardware was programmed or measured in this project, <b>all latency, "
            "initiation interval (II), clock/Fmax, throughput, and LUT/FF/DSP/BRAM utilization figures in this "
            "report are Vitis HLS 2026.1 synthesis estimates</b>, not measured board performance.",
            s_callout,
        )]],
        colWidths=[avail_w],
    )
    callout_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 1.0, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(callout_tbl)
    story.append(Spacer(1, 8))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", s_h1))
    base_r = t3_by_name["rf72_fixed8_clk10"]
    opt_r = t3_by_name["optimal_balanced_fixed8_clk15"]
    story.append(Paragraph(
        f"This project implements an end-to-end MNIST digit-classification CNN pipeline targeting the Zynq-7020 FPGA "
        f"(<b>xc7z020clg400-1</b>: 53,200 LUTs, 106,400 FFs, 220 DSP48E1 slices, 280 BRAM18K blocks). "
        f"Starting from a compact 6,430-parameter FP32 CNN in Task 1 (<b>{t1['evaluation']['test']['accuracy']*100:.2f}%</b> test accuracy), "
        f"Task 2 calibrates an 8-bit Xilinx <i>ap_fixed</i> representation achieving <b>{t2['primary_quantized_8bit']['test_accuracy']*100:.2f}%</b> "
        f"test accuracy (-0.07 pp) with a <b>4.00x</b> raw weight memory reduction (25.12 KB to 6.28 KB). "
        f"Task 3 converts the model using <b>hls4ml 1.4.0</b> (<i>io_stream</i>, <i>Resource</i> strategy, <i>LineBuffer</i> convolution) "
        f"and sweeps 15 configurations in AMD Vitis HLS 2026.1 across ReuseFactor, fixed-point precision, clock period, and per-layer "
        f"dataflow balancing. The final selected architecture (<b>optimal_balanced_fixed8_clk15</b>) achieves <b>98.80%</b> HLS C++ validation "
        f"accuracy (1,000 test images), closes timing cleanly with <b>+{opt_r['timing_slack_ns']:.2f} ns</b> slack at 15.0 ns target clock "
        f"(estimated {opt_r['estimated_fmax_mhz']:.2f} MHz), reduces worst-case latency <b>4.74x</b> over the uniform RF=72 baseline "
        f"({base_r['latency_worst_us_est_clk']:.1f} us to <b>{opt_r['latency_worst_us_est_clk']:.1f} us</b>), increases estimated throughput "
        f"<b>4.82x</b> (<b>{opt_r['throughput_fps_est_clk']:,.0f} FPS</b>), and lowers LUT utilization to <b>{opt_r['lut_pct']}%</b>.",
        s_body,
    ))

    exec_data = [
        ["Stage / Config", "Precision", "Accuracy", "Latency (HLS Est.)", "Throughput (HLS Est.)", "Peak Utilization (HLS Est.)", "Timing Met"],
        ["Task 1: FP32 CNN", "float32", "98.80% (10k test)", "Software baseline", "Software baseline", "25.12 KB weights", "N/A"],
        ["Task 2: Fixed-8 PTQ", "ap_fixed<8,2>/<8,5>/<8,6>", "98.73% (10k test)", "Software bit-accurate", "Software bit-accurate", "6.28 KB weights (4.00x)", "N/A"],
        ["Task 3 Baseline (rf72_clk10)", "Fixed-8 (RF=72)", "98.80% (1k C++)", f"{base_r['worst_latency_cycles']:,} cyc / {base_r['latency_worst_us_est_clk']:.1f} us", f"{base_r['throughput_fps_est_clk']:,.0f} FPS", f"LUT {base_r['lut_pct']}%, BRAM {base_r['bram_pct']}%", "No (-3.14 ns)"],
        ["Task 3 Winner (optimal_balanced)", "Fixed-8 (Per-Layer RF)", "98.80% (1k C++)", f"{opt_r['worst_latency_cycles']:,} cyc / {opt_r['latency_worst_us_est_clk']:.1f} us", f"{opt_r['throughput_fps_est_clk']:,.0f} FPS", f"LUT {opt_r['lut_pct']}%, BRAM {opt_r['bram_pct']}%", f"Yes (+{opt_r['timing_slack_ns']:.2f} ns)"],
    ]
    story.append(styled_table(exec_data, [1.45*inch, 1.15*inch, 0.90*inch, 1.08*inch, 0.85*inch, 1.12*inch, 0.75*inch], highlight_rows={4}, font_size=7.2))
    story.append(Spacer(1, 6))

    # Section 2: Task 1
    story.append(Paragraph("2. Task 1 — CNN Training in Python", s_h1))
    story.append(Paragraph(
        "<b>Dataset & Preprocessing:</b> MNIST grayscale images (28x28x1, uint8 [0, 255]) were cast to float32 and normalized to [0.0, 1.0]. "
        "The official 60,000-image training set was stratified (seed 42) into <b>54,000 training</b> and <b>6,000 validation</b> images, "
        "leaving the official <b>10,000 test</b> images untouched. To ensure practical streaming synthesis on Zynq-7020, every parameterized "
        "layer has fewer than 4,096 weights, Dropout/BatchNorm are omitted, and all activations are explicit standalone layers.",
        s_body,
    ))

    arch_rows = [["Layer", "Type", "Output Shape", "Params (W + B)"]]
    for lyr in t1["architecture"]["layers"]:
        shp = "(" + ", ".join(str(d) for d in lyr["output_shape"] if d is not None) + ")"
        wb = f"{lyr['param_count']:,}" + (f" ({lyr['weight_count']}+{lyr['bias_count']})" if lyr["param_count"] > 0 else "")
        arch_rows.append([lyr["name"], lyr["type"], shp, wb])
    arch_rows.append(["Total", "mnist_fpga_cnn", "10 classes", f"{t1['architecture']['total_params']:,} (25.12 KB FP32)"])

    story.append(styled_table(arch_rows, [1.4*inch, 1.6*inch, 1.8*inch, 2.5*inch], highlight_rows={len(arch_rows)-1}, font_size=7.5))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"<b>Training Configuration & Metrics:</b> Trained for 20 epochs (batch size 128) using Adam (initial lr = 1e-3, "
        f"ReduceLROnPlateau factor=0.5, patience=3), SparseCategoricalCrossentropy loss, and L2 weight decay (1e-4). "
        f"Best validation checkpoint (Epoch 20): <b>Train = {t1['evaluation']['train']['accuracy']*100:.2f}%</b> (loss {t1['evaluation']['train']['loss']:.4f}), "
        f"<b>Validation = {t1['evaluation']['validation']['accuracy']*100:.2f}%</b> (loss {t1['evaluation']['validation']['loss']:.4f}), "
        f"<b>Test = {t1['evaluation']['test']['accuracy']*100:.2f}%</b> (loss {t1['evaluation']['test']['loss']:.4f}).",
        s_body,
    ))

    t1_imgs = Table(
        [[scaled_image(RESULTS_DIR / "task1_training_curves.png", 3.65*inch, 2.3*inch),
          scaled_image(RESULTS_DIR / "task1_confusion_matrix.png", 3.35*inch, 2.3*inch)]],
        colWidths=[3.75*inch, 3.55*inch],
    )
    t1_imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t1_imgs)
    story.append(Paragraph("Figure 1: Task 1 training/validation curves (left) and 10,000-image FP32 test confusion matrix (right).", s_cap))

    # Section 3: Task 2
    story.append(PageBreak())
    story.append(Paragraph("3. Task 2 — Fixed-Point Quantization & Accuracy-Cost Trade-Off", s_h1))
    story.append(Paragraph(
        "Using 1,000 stratified calibration images from the training split, all weights and biases lay within [-0.7654, +0.6634], "
        "fitting cleanly inside signed <b>ap_fixed&lt;8, 2&gt;</b> (range [-2.0, +1.984], zero saturation). Hidden ReLU activations peaked at 24.92 "
        "(99.9th percentile 19.60) and pre-softmax logits spanned [-30.60, +22.99], guiding <b>ap_fixed&lt;8, 5&gt;</b> for hidden activations and "
        "<b>ap_fixed&lt;8, 6&gt;</b> for output logits with <b>ap_fixed&lt;24, 10&gt;</b> wide accumulation.",
        s_body,
    ))

    fp = t2["fp32_baseline"]
    pq = t2["primary_quantized_8bit"]
    t2_req_data = [
        ["Measure", "Floating-Point Model (FP32)", "Quantized Model (Primary Fixed-8)"],
        ["Weight/activation precision", "float32 weights & activations", "W/B: ap_fixed<8,2>; In: ap_fixed<8,2>; ReLU: ap_fixed<8,5>; Logits: ap_fixed<8,6>"],
        ["Test accuracy (N = 10,000)", f"{fp['test_accuracy']*100:.2f}%", f"{pq['test_accuracy']*100:.2f}% (-0.07 pp)"],
        ["Model/weight size", f"{fp['weight_memory_kb']:.2f} KB raw ({fp['weight_memory_bytes']:,} B)", f"{pq['weight_memory_kb']:.2f} KB raw ({pq['weight_memory_bytes']:,} B, 4.00x reduction)"],
        ["Output difference", "Reference (FP32)", f"Prob MAE = {pq['prob_mae_vs_fp32']:.5f}, Max |dp| = {pq['prob_max_abs_err_vs_fp32']:.5f}, Top-1 Agree = {pq['top1_agreement_with_fp32']*100:.2f}%"],
    ]
    story.append(styled_table(t2_req_data, [1.55*inch, 2.25*inch, 3.5*inch], font_size=7.8))
    story.append(Spacer(1, 6))

    sweep_rows = [["Precision Configuration", "Weights", "Activations", "Test Acc (10k)", "Delta vs FP32", "Weight Size", "Top-1 Agree"]]
    for r in t2["precision_sweep"]:
        sweep_rows.append([
            r["label"], r["weight_format"], r["activation_format"],
            f"{r['test_accuracy']*100:.2f}%", f"{-r['accuracy_drop_pct_pts']:+.2f} pp" if r["accuracy_drop_pct_pts"] != 0 else "0.00 pp",
            f"{r['weight_memory_kb']:.2f} KB", f"{r['top1_agreement_with_fp32']*100:.2f}%",
        ])
    tf_ref = t2["tflite_int8_reference"]
    if tf_ref.get("status") == "success":
        sweep_rows.append(["TFLite Full-INT8 (ref)", "int8", "int8", f"{tf_ref['test_accuracy']*100:.2f}%", f"{(tf_ref['test_accuracy']-fp['test_accuracy'])*100:+.2f} pp", f"{tf_ref['tflite_file_kb']:.2f} KB (.tflite)", f"{tf_ref['top1_agreement_with_fp32']*100:.2f}%"])
    story.append(styled_table(sweep_rows, [1.55*inch, 1.05*inch, 1.05*inch, 0.85*inch, 0.85*inch, 1.05*inch, 0.90*inch], highlight_rows={5}, font_size=7.3))
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Trade-Off Summary:</b> 8-bit fixed-point preserves near-identical accuracy (-0.07 pp) while cutting parameter storage 4.00x "
        "(allowing all 6,430 parameters to stay on-chip in LUTRAM/BRAM). Notably, ap_fixed<10,4> (98.09%) trails Fixed-8 (98.73%) because "
        "4 integer bits saturate ReLU activations above 7.98, demonstrating that integer-bit allocation must match profiled dynamic range. "
        "Below 8 bits (6-bit 96.20%, 4-bit 67.89%), post-training quantization hits a severe quantization cliff.",
        s_body,
    ))
    story.append(scaled_image(RESULTS_DIR / "task2_quantization_tradeoff.png", avail_w, 3.6*inch))
    story.append(Paragraph("Figure 2: Bit-width accuracy sweep, weight memory compression, per-layer quantization RMSE, and 10-digit sample comparison.", s_cap))

    # Section 4: Task 3
    story.append(PageBreak())
    story.append(Paragraph("4. Task 3 — hls4ml Conversion, C++ Validation & Vitis HLS 2026.1 DSE", s_h1))
    story.append(Paragraph(
        "The Keras model was converted using <b>hls4ml 1.4.0</b> with <i>backend='Vitis'</i>, <i>part='xc7z020clg400-1'</i>, "
        "<i>io_type='io_stream'</i>, <i>Strategy='Resource'</i>, and <i>ConvImplementation='LineBuffer'</i>. Setting internal MAC accumulators "
        "to <i>fixed&lt;18,8,RND,SAT&gt;</i> and convolution/dense stream outputs to <i>fixed&lt;8,5,RND,SAT&gt;</i> (instead of 24-bit streams) "
        "cut inter-layer FIFO BRAM usage nearly in half (140 down to 63–75 BRAM18K). All precision configurations were validated against FP32 "
        "using both compiled MinGW C++ DLLs (1,000 test images: <b>98.80%</b> Fixed-8 accuracy, <b>99.90%</b> agreement, 0.00055 MAE) and "
        "Vitis HLS <i>csim_design</i> (100 test images: <b>98.00%</b> accuracy, <b>100.00%</b> FP32 agreement, bit-accurate to &lt;= 5.07e-07).",
        s_body,
    ))

    dse_rows = [["Experiment", "RF", "Prec", "Est/Tgt Clk", "C++ Acc", "Lat (cyc / us)", "II (cyc)", "FPS", "LUT (%)", "FF (%)", "DSP", "BRAM (%)", "Fits"]]
    for r in t3:
        dse_rows.append([
            r["exp_name"],
            "per-layer" if r["exp_name"].startswith(("balanced_", "optimal_")) else str(r["reuse_factor"]),
            r["precision_name"],
            f"{r['estimated_clock_ns']:.2f}/{r['target_clock_ns']:g}",
            f"{r.get('hls_cpp_test_acc_1000', 0)*100:.1f}%",
            f"{r['worst_latency_cycles']:,}/{r['latency_worst_us_est_clk']:.0f}",
            f"{r['interval_max_cycles']:,}",
            f"{r['throughput_fps_est_clk']:,.0f}",
            f"{r['lut_pct']}%",
            f"{r['ff_pct']}%",
            str(r["dsp"]),
            f"{r['bram_pct']}%",
            "Yes" if r["fits_xc7z020"] else "NO",
        ])
    story.append(styled_table(
        dse_rows,
        [1.48*inch, 0.48*inch, 0.48*inch, 0.58*inch, 0.44*inch, 0.68*inch, 0.44*inch, 0.40*inch, 0.52*inch, 0.44*inch, 0.30*inch, 0.50*inch, 0.36*inch],
        highlight_rows={len(dse_rows)-1},
        font_size=6.3,
    ))
    story.append(Paragraph("Table 1: Complete 15-point Vitis HLS 2026.1 synthesis estimates on xc7z020clg400-1 (all metrics are HLS synthesis estimates).", s_cap))

    story.append(Paragraph("4.1 Decision-Variable Sweeps (ReuseFactor, Precision, Clock, Strategy)", s_h2))
    dse_grid1 = Table(
        [[scaled_image(TASK3_DIR / "fig1_reuse_factor_sweep.png", 3.6*inch, 2.45*inch),
          scaled_image(TASK3_DIR / "fig2_precision_sweep.png", 3.6*inch, 2.45*inch)]],
        colWidths=[3.65*inch, 3.65*inch],
    )
    story.append(dse_grid1)
    story.append(Paragraph("Figure 3: ReuseFactor sweep (left) and Fixed-Point precision sweep (right) on xc7z020clg400-1.", s_cap))

    story.append(scaled_image(TASK3_DIR / "fig3_clock_period_sweep.png", avail_w, 2.05*inch))
    story.append(Paragraph("Figure 4: Target clock period sweep (5.0, 7.5, 10.0, 15.0 ns) showing timing closure at 15.0 ns (+1.80 ns slack).", s_cap))

    story.append(Paragraph("4.2 Dataflow Balancing & Pareto Selection of optimal_balanced_fixed8_clk15", s_h2))
    story.append(Paragraph(
        "Under uniform ReuseFactor (RF=72, 108, 144), throughput stagnates at 1,213 FPS (II = 62,722 cycles) because <b>conv1</b> "
        "(26x26 spatial pixels) dominates pipeline initiation interval even while fc1 LUTs shrink from 97.95% to 86.84%. "
        "By assigning smaller ReuseFactors to early spatial convolutions and larger ReuseFactors to parameter-heavy late layers "
        "(<b>conv1=9, conv2=36, conv3=216, fc1=432, fc_out=120</b>) with a 15.0 ns clock, <b>optimal_balanced_fixed8_clk15</b> becomes the "
        "sole feasible Pareto-optimal winner across all criteria: <b>174.0 us</b> worst latency (<b>4.74x speedup</b>), <b>5,843 FPS</b> "
        "(<b>4.82x throughput</b>), <b>86.38% LUT</b> (lowest of all 15 runs), <b>17.94% FF</b>, <b>22.50% BRAM</b>, and <b>+2.16 ns</b> slack.",
        s_body,
    ))
    story.append(scaled_image(TASK3_DIR / "fig4_strategy_conv_comparison.png", avail_w, 2.20*inch))
    story.append(Paragraph("Figure 5: Uniform RF=72/144 vs. per-layer dataflow-balanced RF configurations.", s_cap))
    story.append(scaled_image(TASK3_DIR / "fig5_pareto_decision_map.png", avail_w, 3.65*inch))
    story.append(Paragraph("Figure 6: Global Pareto frontier, throughput-accuracy trade-off, multi-criteria decision matrix, and 1,000-image C++ validation.", s_cap))

    # Section 5: Limitations
    story.append(Paragraph("5. Discussion of Limitations & Future Work", s_h1))
    for bullet in [
        "<b>HLS Synthesis Estimates vs. Physical Board Deployment:</b> Latency, II, Fmax, and resource numbers are Vitis HLS synthesis estimates. Physical deployment requires Vivado place-and-route, AXI-DMA / Zynq PS integration, and hardware measurement.",
        "<b>LUT-Bound Narrow Multipliers:</b> For &lt;= 10-bit weights, Vitis HLS 2026.1 inferred LUT multipliers (DSP = 1) while leaving 219 of 220 DSP48E1 slices unused. Explicit DSP binding or dual-MAC DSP packing could substantially reduce LUT usage.",
        "<b>PTQ Degradation Below 8 Bits:</b> Post-training quantization drops to 95.20% at 6 bits and 67.89% at 4 bits; Quantization-Aware Training (QKeras / HGQ2) is needed for sub-8-bit deployment.",
        "<b>Windows Toolchain Constraints & Scope:</b> Vitis HLS 2026.1 required spaceless temporary build staging on Windows, and Encoded convolution is unsupported in the Vitis backend (falling back to LineBuffer). Only the hls4ml flow (Tasks 1-3) was in scope.",
    ]:
        story.append(Paragraph(f"&bull; {bullet}", s_bullet))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated PDF report: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pdf()
