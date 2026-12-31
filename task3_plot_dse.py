"""Task 3 Visualization & Decision Guide Generator.

Reads results/task3/dse_results.json and generates:
- fig1_reuse_factor_sweep.png
- fig2_precision_sweep.png
- fig3_clock_period_sweep.png
- fig4_strategy_conv_comparison.png
- fig5_pareto_decision_map.png
- task3_decision_guide.md
"""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_TASK3_DIR = BASE_DIR / "results" / "task3"
HLS_PRJ_ROOT = BASE_DIR / "hls4ml_prj"
FP32_TEST_ACC_1000_FALLBACK = 0.988


def load_dse_records() -> list[dict]:
    data = json.loads((RESULTS_TASK3_DIR / "dse_results.json").read_text(encoding="utf-8"))
    return [r for r in data if r.get("status") == "success"]


def compute_pareto_frontier(feasible: list[dict]) -> list[str]:
    """Identify Pareto-optimal feasible designs minimizing (latency_worst_us_est_clk, peak_resource_pct) and maximizing acc."""
    pareto_names: list[str] = []
    for cand in feasible:
        dominated = False
        c_lat = cand["latency_worst_us_est_clk"]
        c_res = cand["peak_resource_pct"]
        c_acc = cand.get("hls_cpp_test_acc_1000", 0.0)
        for other in feasible:
            if other["exp_name"] == cand["exp_name"]:
                continue
            o_lat = other["latency_worst_us_est_clk"]
            o_res = other["peak_resource_pct"]
            o_acc = other.get("hls_cpp_test_acc_1000", 0.0)
            if (o_lat <= c_lat and o_res <= c_res and o_acc >= c_acc - 1e-4) and (
                o_lat < c_lat or o_res < c_res or o_acc > c_acc + 1e-4
            ):
                dominated = True
                break
        if not dominated:
            pareto_names.append(cand["exp_name"])
    return pareto_names


def plot_reuse_factor_sweep(records: list[dict], out_path: Path) -> None:
    rf_rows = sorted(
        [
            r
            for r in records
            if r["precision_name"] == "Fixed-8"
            and abs(r["clock_ns"] - 10.0) < 1e-6
            and r["strategy"] == "Resource"
            and r["conv_impl"] == "LineBuffer"
            and not r["exp_name"].startswith(("balanced_", "optimal_"))
        ],
        key=lambda r: r["reuse_factor"],
    )
    if not rf_rows:
        return

    rfs = [r["reuse_factor"] for r in rf_rows]
    x = np.arange(len(rfs))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    ax_res, ax_lat, ax_fps, ax_eff = axes.ravel()

    # (a) Resource Utilization %
    ax_res.plot(x, [r["lut_pct"] for r in rf_rows], "o-", label="LUT %", linewidth=2)
    ax_res.plot(x, [r["ff_pct"] for r in rf_rows], "s-", label="FF %", linewidth=2)
    ax_res.plot(x, [r["dsp_pct"] for r in rf_rows], "^-", label="DSP48E1 %", linewidth=2)
    ax_res.plot(x, [r["bram_pct"] for r in rf_rows], "d-", label="BRAM18K %", linewidth=2)
    ax_res.axhline(100.0, color="#c0392b", linestyle="--", linewidth=1.3, label="xc7z020 Limit (100%)")
    ax_res.set_xticks(x)
    ax_res.set_xticklabels([str(rf) for rf in rfs])
    ax_res.set_xlabel("ReuseFactor")
    ax_res.set_ylabel("FPGA Utilization (% of xc7z020)")
    ax_res.set_title("(a) Resource Utilization vs. ReuseFactor (Fixed-8, 10 ns)")
    ax_res.grid(True, linestyle="--", alpha=0.4)
    ax_res.legend(fontsize=8.5, loc="best")

    # (b) Latency (us) & II (cycles)
    lat_us = [r["latency_worst_us_est_clk"] for r in rf_rows]
    ii_cyc = [r["interval_max_cycles"] for r in rf_rows]
    ax_lat.plot(x, lat_us, "o-", color="#1f77b4", linewidth=2, label="Worst Latency (us)")
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([str(rf) for rf in rfs])
    ax_lat.set_xlabel("ReuseFactor")
    ax_lat.set_ylabel("Worst-Case Latency (us, HLS est.)", color="#1f77b4")
    ax_lat.tick_params(axis="y", labelcolor="#1f77b4")
    ax_lat.grid(True, linestyle="--", alpha=0.4)

    ax_lat2 = ax_lat.twinx()
    ax_lat2.plot(x, ii_cyc, "s--", color="#d95f02", linewidth=2, label="Initiation Interval (cycles)")
    ax_lat2.set_ylabel("Initiation Interval II (cycles, HLS est.)", color="#d95f02")
    ax_lat2.tick_params(axis="y", labelcolor="#d95f02")
    ax_lat.set_title("(b) Latency & Initiation Interval vs. ReuseFactor")
    lines1, labels1 = ax_lat.get_legend_handles_labels()
    lines2, labels2 = ax_lat2.get_legend_handles_labels()
    ax_lat.legend(lines1 + lines2, labels1 + labels2, fontsize=8.5, loc="upper left")

    # (c) Throughput (FPS) & Estimated Fmax
    fps = [r["throughput_fps_est_clk"] for r in rf_rows]
    fmax = [r["estimated_fmax_mhz"] for r in rf_rows]
    bars = ax_fps.bar(x, fps, color="#2e86ab", alpha=0.85, edgecolor="#1b4f72", label="Throughput (FPS)")
    ax_fps.set_xticks(x)
    ax_fps.set_xticklabels([str(rf) for rf in rfs])
    ax_fps.set_xlabel("ReuseFactor")
    ax_fps.set_ylabel("Throughput (Frames/sec, HLS est.)", color="#1b4f72")
    ax_fps.set_title("(c) Estimated Throughput & Fmax vs. ReuseFactor")
    ax_fps.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, fps):
        ax_fps.text(bar.get_x() + bar.get_width() / 2, val * 1.02, f"{val:,.0f}", ha="center", va="bottom", fontsize=7.5)

    ax_fps2 = ax_fps.twinx()
    ax_fps2.plot(x, fmax, "o-", color="#8e44ad", linewidth=2, label="Est. Fmax (MHz)")
    ax_fps2.set_ylabel("Estimated Fmax (MHz)", color="#8e44ad")
    ax_fps2.tick_params(axis="y", labelcolor="#8e44ad")

    # (d) Resource Efficiency (FPS per DSP and FPS per kLUT)
    fps_per_dsp = [r["throughput_fps_est_clk"] / max(r["dsp"], 1) for r in rf_rows]
    fps_per_klut = [r["throughput_fps_est_clk"] / max(r["lut"] / 1000.0, 0.1) for r in rf_rows]
    w = 0.36
    ax_eff.bar(x - w / 2, fps_per_dsp, w, label="FPS / DSP48E1", color="#27ae60", edgecolor="#1e8449")
    ax_eff.bar(x + w / 2, fps_per_klut, w, label="FPS / kLUT", color="#e67e22", edgecolor="#a04000")
    ax_eff.set_xticks(x)
    ax_eff.set_xticklabels([str(rf) for rf in rfs])
    ax_eff.set_xlabel("ReuseFactor")
    ax_eff.set_ylabel("Throughput Efficiency")
    ax_eff.set_title("(d) Compute Area Efficiency vs. ReuseFactor")
    ax_eff.grid(axis="y", linestyle="--", alpha=0.4)
    ax_eff.legend(fontsize=8.5)

    fig.suptitle("Task 3 Sweep A: ReuseFactor Trade-Offs (xc7z020clg400-1, Fixed-8, HLS Estimates)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_precision_sweep(records: list[dict], out_path: Path) -> None:
    prec_rows = sorted(
        [
            r
            for r in records
            if r["reuse_factor"] == 72
            and abs(r["clock_ns"] - 10.0) < 1e-6
            and r["strategy"] == "Resource"
            and r["conv_impl"] == "LineBuffer"
            and not r["exp_name"].startswith(("balanced_", "optimal_"))
        ],
        key=lambda r: r["bit_width"],
    )
    if not prec_rows:
        return

    bits = [r["bit_width"] for r in prec_rows]
    labels = [r["precision_name"] for r in prec_rows]
    x = np.arange(len(prec_rows))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    ax_acc, ax_res, ax_perf, ax_trade = axes.ravel()

    # (a) Accuracy vs Bit-width
    cpp_acc = [r.get("hls_cpp_test_acc_1000", 0.0) * 100.0 for r in prec_rows]
    csim_acc = [r.get("vitis_csim_acc_100", np.nan) * 100.0 for r in prec_rows]
    ax_acc.plot(x, cpp_acc, "o-", linewidth=2.2, color="#1f77b4", label="HLS C++ DLL (1,000 imgs)")
    if any(not np.isnan(v) for v in csim_acc):
        ax_acc.plot(x, csim_acc, "s--", linewidth=1.8, color="#d95f02", label="Vitis csim (100 imgs)")
    ax_acc.axhline(98.80, color="#2ecc71", linestyle=":", linewidth=1.6, label="FP32 Baseline (98.80%)")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title("(a) Validation Accuracy vs. Fixed-Point Precision")
    ax_acc.set_ylim(max(85.0, min(cpp_acc) - 3.0), 100.5)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(fontsize=8.5, loc="lower right")
    for xi, val in zip(x, cpp_acc):
        ax_acc.text(xi, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8)

    # (b) Resource % vs Precision
    w = 0.2
    ax_res.bar(x - 1.5 * w, [r["lut_pct"] for r in prec_rows], w, label="LUT %")
    ax_res.bar(x - 0.5 * w, [r["ff_pct"] for r in prec_rows], w, label="FF %")
    ax_res.bar(x + 0.5 * w, [r["dsp_pct"] for r in prec_rows], w, label="DSP %")
    ax_res.bar(x + 1.5 * w, [r["bram_pct"] for r in prec_rows], w, label="BRAM %")
    ax_res.axhline(100.0, color="#c0392b", linestyle="--", linewidth=1.2, label="100% Limit")
    ax_res.set_xticks(x)
    ax_res.set_xticklabels(labels)
    ax_res.set_ylabel("Utilization (% of xc7z020)")
    ax_res.set_title("(b) Resource Utilization vs. Bit-Width (RF=72, 10 ns)")
    ax_res.grid(axis="y", linestyle="--", alpha=0.4)
    ax_res.legend(fontsize=8)

    # (c) Latency & Fmax vs Precision
    lat_us = [r["latency_worst_us_est_clk"] for r in prec_rows]
    fmax = [r["estimated_fmax_mhz"] for r in prec_rows]
    ax_perf.plot(x, lat_us, "o-", color="#2980b9", linewidth=2, label="Worst Latency (us)")
    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels(labels)
    ax_perf.set_ylabel("Worst Latency (us, HLS est.)", color="#2980b9")
    ax_perf.tick_params(axis="y", labelcolor="#2980b9")
    ax_perf.grid(True, linestyle="--", alpha=0.4)
    ax_perf2 = ax_perf.twinx()
    ax_perf2.plot(x, fmax, "^--", color="#8e44ad", linewidth=2, label="Est. Fmax (MHz)")
    ax_perf2.set_ylabel("Estimated Fmax (MHz)", color="#8e44ad")
    ax_perf2.tick_params(axis="y", labelcolor="#8e44ad")
    ax_perf.set_title("(c) Latency & Estimated Fmax vs. Bit-Width")

    # (d) Accuracy vs Peak Resource Utilization
    peak = [r["peak_resource_pct"] for r in prec_rows]
    ax_trade.scatter(peak, cpp_acc, s=140, c=bits, cmap="viridis", edgecolor="#111111", zorder=4)
    ax_trade.axvline(100.0, color="#c0392b", linestyle="--", linewidth=1.2, label="xc7z020 Capacity Limit")
    offsets_prec = {
        "Fixed-6": (8, 4),
        "Fixed-8": (-52, -22),
        "Fixed-10": (-12, 10),
        "Fixed-12": (-65, -22),
        "Fixed-16": (4, -18),
    }
    for r, pk, ac in zip(prec_rows, peak, cpp_acc):
        dx, dy = offsets_prec.get(r["precision_name"], (6, -4))
        ax_trade.annotate(
            f"{r['precision_name']}\n({pk:.1f}%, {ac:.2f}%)",
            (pk, ac),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
        )
    ax_trade.set_xlim(91.5, 121.5)
    ax_trade.set_ylim(94.4, 100.0)
    ax_trade.set_xlabel("Peak Resource Utilization (% of xc7z020)")
    ax_trade.set_ylabel("HLS C++ Accuracy (%, 1,000 imgs)")
    ax_trade.set_title("(d) Accuracy vs. Peak FPGA Resource Cost")
    ax_trade.grid(True, linestyle="--", alpha=0.4)
    ax_trade.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Task 3 Sweep B: Fixed-Point Precision Trade-Offs (RF=72, 10 ns, HLS Estimates)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_clock_sweep(records: list[dict], out_path: Path) -> None:
    clk_rows = sorted(
        [
            r
            for r in records
            if r["precision_name"] == "Fixed-8"
            and r["reuse_factor"] == 72
            and r["strategy"] == "Resource"
            and r["conv_impl"] == "LineBuffer"
            and not r["exp_name"].startswith(("balanced_", "optimal_"))
        ],
        key=lambda r: r["clock_ns"],
    )
    if not clk_rows:
        return

    tgt = [r["target_clock_ns"] for r in clk_rows]
    est = [r["estimated_clock_ns"] for r in clk_rows]
    slack = [r["timing_slack_ns"] for r in clk_rows]
    x = np.arange(len(clk_rows))

    fig, (ax_clk, ax_perf, ax_res) = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # (a) Target vs Estimated Clock
    w = 0.35
    ax_clk.bar(x - w / 2, tgt, w, label="Target Clock (ns)", color="#3498db")
    ax_clk.bar(x + w / 2, est, w, label="Estimated Clock (ns)", color="#e67e22")
    ax_clk.set_xticks(x)
    ax_clk.set_xticklabels([f"{c:g} ns" for c in tgt])
    ax_clk.set_ylim(0, max(max(tgt), max(est)) * 1.24)
    ax_clk.set_ylabel("Clock Period (ns)")
    ax_clk.set_title("(a) Timing Closure (Target vs. Estimated)")
    ax_clk.grid(axis="y", linestyle="--", alpha=0.4)
    ax_clk.legend(fontsize=8, loc="upper left")
    for xi, sl in zip(x, slack):
        status_txt = f"slack\n{sl:+.2f}ns"
        ax_clk.text(xi, max(tgt[xi], est[xi]) + 0.25, status_txt, ha="center", va="bottom", fontsize=7.5, color="#1e8449" if sl >= 0 else "#c0392b")

    # (b) Latency & Throughput
    lat_us = [r["latency_worst_us_est_clk"] for r in clk_rows]
    fps = [r["throughput_fps_est_clk"] for r in clk_rows]
    ax_perf.plot(x, lat_us, "o-", color="#1f77b4", linewidth=2, label="Latency (us)")
    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels([f"{c:g} ns" for c in tgt])
    ax_perf.set_ylabel("Worst Latency (us)", color="#1f77b4")
    ax_perf.tick_params(axis="y", labelcolor="#1f77b4")
    ax_perf.grid(True, linestyle="--", alpha=0.4)
    ax_p2 = ax_perf.twinx()
    ax_p2.plot(x, fps, "s--", color="#27ae60", linewidth=2, label="Throughput (FPS)")
    ax_p2.set_ylabel("Throughput (FPS)", color="#27ae60")
    ax_p2.tick_params(axis="y", labelcolor="#27ae60")
    ax_perf.set_title("(b) Latency & Throughput vs. Target Clock")

    # (c) Resource Utilization
    ax_res.plot(x, [r["lut_pct"] for r in clk_rows], "o-", label="LUT %")
    ax_res.plot(x, [r["ff_pct"] for r in clk_rows], "s-", label="FF %")
    ax_res.plot(x, [r["dsp_pct"] for r in clk_rows], "^-", label="DSP %")
    ax_res.plot(x, [r["bram_pct"] for r in clk_rows], "d-", label="BRAM %")
    ax_res.set_xticks(x)
    ax_res.set_xticklabels([f"{c:g} ns" for c in tgt])
    ax_res.set_ylabel("Utilization (% of xc7z020)")
    ax_res.set_title("(c) Resource Cost vs. Target Clock")
    ax_res.grid(True, linestyle="--", alpha=0.4)
    ax_res.legend(fontsize=8)

    fig.suptitle("Task 3 Sweep C: Target Clock Period Sweep (Fixed-8, RF=72, HLS Estimates)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_strategy_conv_comparison(records: list[dict], out_path: Path) -> None:
    target_names = [
        "rf72_fixed8_clk10",
        "rf144_fixed8_clk10",
        "balanced_rf_fixed8_clk10",
        "optimal_balanced_fixed8_clk15",
    ]
    rows = [r for name in target_names for r in records if r["exp_name"] == name]
    if not rows:
        return

    label_map = {
        "rf72_fixed8_clk10": "Uniform\nRF=72 (10ns)",
        "rf144_fixed8_clk10": "Uniform\nRF=144 (10ns)",
        "balanced_rf_fixed8_clk10": "Balanced RF\n(10ns)",
        "optimal_balanced_fixed8_clk15": "Optimal Balanced\n(15ns)",
    }
    labels = [label_map.get(r["exp_name"], r["exp_name"]) for r in rows]
    x = np.arange(len(rows))

    fig, (ax_res, ax_perf) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)

    w = 0.2
    ax_res.bar(x - 1.5 * w, [r["lut_pct"] for r in rows], w, label="LUT %")
    ax_res.bar(x - 0.5 * w, [r["ff_pct"] for r in rows], w, label="FF %")
    ax_res.bar(x + 0.5 * w, [r["dsp_pct"] for r in rows], w, label="DSP %")
    ax_res.bar(x + 1.5 * w, [r["bram_pct"] for r in rows], w, label="BRAM %")
    ax_res.axhline(100.0, color="#c0392b", linestyle="--", linewidth=1.2)
    ax_res.set_xticks(x)
    ax_res.set_xticklabels(labels, fontsize=8.5)
    ax_res.set_ylabel("Utilization (% of xc7z020)")
    ax_res.set_title("(a) Resource Utilization by Strategy & ConvImplementation")
    ax_res.grid(axis="y", linestyle="--", alpha=0.4)
    ax_res.legend(fontsize=8.5)

    lat_us = [r["latency_worst_us_est_clk"] for r in rows]
    fps = [r["throughput_fps_est_clk"] for r in rows]
    bars_l = ax_perf.bar(x - 0.18, lat_us, 0.36, color="#2b5c8f", label="Worst Latency (us)")
    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels(labels, fontsize=8.5)
    ax_perf.set_ylim(0, max(lat_us) * 1.24)
    ax_perf.set_ylabel("Worst Latency (us, HLS est.)", color="#2b5c8f")
    ax_perf.tick_params(axis="y", labelcolor="#2b5c8f")
    ax_perf.grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars_l, lat_us):
        ax_perf.text(b.get_x() + b.get_width() / 2, val + 12, f"{val:.0f}us", ha="center", va="bottom", fontsize=7.5, color="#2b5c8f")
    ax_p2 = ax_perf.twinx()
    bars_f = ax_p2.bar(x + 0.18, fps, 0.36, color="#d95f02", alpha=0.85, label="Throughput (FPS)")
    ax_p2.set_ylim(0, max(fps) * 1.24)
    ax_p2.set_ylabel("Throughput (FPS, HLS est.)", color="#d95f02")
    ax_p2.tick_params(axis="y", labelcolor="#d95f02")
    for b, val in zip(bars_f, fps):
        ax_p2.text(b.get_x() + b.get_width() / 2, val + 140, f"{val:,.0f}", ha="center", va="bottom", fontsize=7.5, color="#a04000")
    l1, lb1 = ax_perf.get_legend_handles_labels()
    l2, lb2 = ax_p2.get_legend_handles_labels()
    ax_perf.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper center", ncol=2)
    ax_perf.set_title("(b) Latency & Throughput by Strategy & ConvImplementation")

    fig.suptitle("Task 3 Sweep D: Uniform vs. Per-Layer Dataflow-Balanced RF (Fixed-8, HLS Estimates)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_decision_map(records: list[dict], pareto_names: list[str], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=160)
    ax_par, ax_acc, ax_heat, ax_val = axes.ravel()

    # (a) Latency vs Peak Resource Utilization Pareto Frontier
    feas = [r for r in records if r["fits_xc7z020"]]
    infeas = [r for r in records if not r["fits_xc7z020"]]
    par = [r for r in feas if r["exp_name"] in pareto_names]

    if feas:
        ax_par.scatter(
            [r["peak_resource_pct"] for r in feas],
            [r["latency_worst_us_est_clk"] for r in feas],
            s=85,
            color="#2b5c8f",
            alpha=0.8,
            label="Feasible (<=100% xc7z020)",
            zorder=3,
        )
    if infeas:
        ax_par.scatter(
            [r["peak_resource_pct"] for r in infeas],
            [r["latency_worst_us_est_clk"] for r in infeas],
            s=85,
            marker="x",
            color="#c0392b",
            label="Exceeds xc7z020 (>100%)",
            zorder=3,
        )
    if par:
        par_sorted = sorted(par, key=lambda r: r["peak_resource_pct"])
        ax_par.plot(
            [r["peak_resource_pct"] for r in par_sorted],
            [r["latency_worst_us_est_clk"] for r in par_sorted],
            "--",
            color="#d95f02",
            linewidth=1.5,
            zorder=4,
        )
        ax_par.scatter(
            [r["peak_resource_pct"] for r in par_sorted],
            [r["latency_worst_us_est_clk"] for r in par_sorted],
            s=190,
            marker="*",
            color="#f39c12",
            edgecolor="#111111",
            label="Pareto-Optimal (Feasible)",
            zorder=5,
        )
    ax_par.axvline(100.0, color="#c0392b", linestyle="--", linewidth=1.3)
    ax_par.axvspan(70, 100.0, color="#2ecc71", alpha=0.07)
    ax_par.set_xlim(72, 145)
    ax_par.set_ylim(50, 980)
    pareto_offsets = {
        "rf144_fixed8_clk10": (-12, -32),
        "rf108_fixed8_clk10": (-10, 16),
        "rf72_fixed8_clk10": (6, 26),
        "rf72_fixed6_clk10": (-42, -26),
        "rf72_fixed8_clk15": (-45, 22),
        "rf72_fixed8_clk5": (6, 8),
        "balanced_rf_fixed8_clk10": (8, 8),
        "optimal_balanced_fixed8_clk15": (-18, 22),
        "rf36_fixed8_clk10": (6, 8),
        "rf24_fixed8_clk10": (-50, 12),
        "rf72_fixed12_clk10": (6, -18),
        "rf72_fixed10_clk10": (6, 10),
    }
    for r in records:
        if r["exp_name"] not in pareto_offsets:
            continue
        dx, dy = pareto_offsets[r["exp_name"]]
        ax_par.annotate(
            r["exp_name"].replace("_fixed8", "").replace("_clk10", ""),
            (r["peak_resource_pct"], r["latency_worst_us_est_clk"]),
            fontsize=7,
            textcoords="offset points",
            xytext=(dx, dy),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
        )
    ax_par.set_xlabel("Peak Resource Utilization (% of xc7z020)")
    ax_par.set_ylabel("Worst-Case Latency (us, HLS est.)")
    ax_par.set_title("(a) Latency vs. Peak Utilization Pareto Frontier")
    ax_par.grid(True, linestyle="--", alpha=0.4)
    ax_par.legend(fontsize=8, loc="lower right")

    # (b) Throughput vs Accuracy bubble chart
    sc = ax_acc.scatter(
        [r["throughput_fps_est_clk"] for r in records],
        [r.get("hls_cpp_test_acc_1000", 0.0) * 100.0 for r in records],
        s=[max(40, r["peak_resource_pct"] * 2.5) for r in records],
        c=[r["bit_width"] for r in records],
        cmap="plasma",
        alpha=0.85,
        edgecolor="#111111",
    )
    cbar = fig.colorbar(sc, ax=ax_acc, pad=0.02)
    cbar.set_label("Bit-Width", fontsize=8)
    ax_acc.set_xlim(600, 9800)
    ax_acc.set_ylim(94.6, 99.6)
    acc_offsets = {
        "balanced_rf_fixed8_clk10": (-70, 22),
        "optimal_balanced_fixed8_clk15": (-55, -42),
        "rf24_fixed8_clk10": (24, 14),
        "rf36_fixed8_clk10": (-18, 16),
        "rf72_fixed6_clk10": (12, 4),
    }
    for r in records:
        if r["exp_name"] in acc_offsets:
            dx, dy = acc_offsets[r["exp_name"]]
            ax_acc.annotate(
                r["exp_name"],
                (r["throughput_fps_est_clk"], r.get("hls_cpp_test_acc_1000", 0.0) * 100.0),
                fontsize=7,
                textcoords="offset points",
                xytext=(dx, dy),
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
            )
    ax_acc.annotate(
        "RF72..144 cluster\n(~1,213 FPS, 98.8-99.0%)",
        (1213, 98.85),
        fontsize=7,
        textcoords="offset points",
        xytext=(10, -45),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
    )
    ax_acc.set_xlabel("Estimated Throughput (FPS, HLS est.)")
    ax_acc.set_ylabel("HLS C++ Test Accuracy (%, 1,000 imgs)")
    ax_acc.set_title("(b) Throughput vs. Accuracy (Bubble Size = Peak Resource %)")
    ax_acc.grid(True, linestyle="--", alpha=0.4)

    # (c) Normalized Decision Matrix Heatmap for feasible designs
    feas_sorted = sorted(feas, key=lambda r: (-r.get("hls_cpp_test_acc_1000", 0.0), r["latency_worst_us_est_clk"]))
    if feas_sorted:
        metrics_cols = ["Acc", "1/Lat", "FPS", "1/LUT", "1/FF", "1/DSP", "1/BRAM", "Timing"]
        mat = np.zeros((len(feas_sorted), len(metrics_cols)), dtype=np.float64)

        def _norm(vals: list[float], invert: bool = False) -> np.ndarray:
            arr = np.array(vals, dtype=np.float64)
            if invert:
                arr = -arr
            span = arr.max() - arr.min()
            return (arr - arr.min()) / span if span > 1e-9 else np.ones_like(arr)

        mat[:, 0] = _norm([r.get("hls_cpp_test_acc_1000", 0.0) for r in feas_sorted])
        mat[:, 1] = _norm([r["latency_worst_us_est_clk"] for r in feas_sorted], invert=True)
        mat[:, 2] = _norm([r["throughput_fps_est_clk"] for r in feas_sorted])
        mat[:, 3] = _norm([r["lut_pct"] for r in feas_sorted], invert=True)
        mat[:, 4] = _norm([r["ff_pct"] for r in feas_sorted], invert=True)
        mat[:, 5] = _norm([r["dsp_pct"] for r in feas_sorted], invert=True)
        mat[:, 6] = _norm([r["bram_pct"] for r in feas_sorted], invert=True)
        mat[:, 7] = _norm([r["timing_slack_ns"] for r in feas_sorted])

        im = ax_heat.imshow(mat, aspect="auto", cmap="YlGn", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax_heat, pad=0.02, label="Normalized Score (1 = Best)")
        ax_heat.set_xticks(np.arange(len(metrics_cols)))
        ax_heat.set_xticklabels(metrics_cols, fontsize=8)
        ax_heat.set_yticks(np.arange(len(feas_sorted)))
        ax_heat.set_yticklabels([r["exp_name"] for r in feas_sorted], fontsize=7.5)
        ax_heat.set_title("(c) Multi-Criteria Decision Matrix (Feasible Designs)")

    # (d) Validation scatter: FP32 vs Baseline Fixed-8 HLS C++ Probabilities
    val_npz = RESULTS_TASK3_DIR / "baseline_validation_1000.npz"
    if val_npz.is_file():
        d = np.load(val_npz)
        fp_p = d["fp32_probs"].ravel()
        hls_p = d["hls_cpp_probs"].ravel()
        ax_val.scatter(fp_p, hls_p, s=6, alpha=0.35, color="#2b5c8f")
        ax_val.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Ideal y = x")
        mae = float(np.mean(np.abs(fp_p - hls_p)))
        ax_val.text(0.05, 0.88, f"N = 1,000 imgs (10,000 probs)\nMAE = {mae:.5f}", fontsize=8.5, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        ax_val.set_xlabel("Python FP32 Softmax Probability")
        ax_val.set_ylabel("hls4ml C++ Fixed-8 Probability")
        ax_val.set_title("(d) Baseline C++ Validation vs. Python FP32")
        ax_val.grid(True, linestyle="--", alpha=0.4)
        ax_val.legend(fontsize=8, loc="lower right")

    fig.suptitle("Task 3 Decision Dashboard: Pareto Frontier, Multi-Criteria Matrix & Validation (HLS Estimates)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def inspect_baseline_hls_code() -> dict:
    """Gather factual line counts & top-level interface details from baseline & optimal generated C++ & RTL."""
    info: dict = {}
    for prefix, dir_name, rtl_name in (
        ("baseline", "rf72_fixed8_clk10", "rtl_baseline"),
        ("optimal", "optimal_balanced_fixed8_clk15", "rtl_optimal"),
    ):
        base_dir = HLS_PRJ_ROOT / dir_name
        sub: dict = {}
        for label, p in (
            ("myproject_cpp", base_dir / "firmware" / "myproject.cpp"),
            ("parameters_h", base_dir / "firmware" / "parameters.h"),
            ("defines_h", base_dir / "firmware" / "defines.h"),
        ):
            if p.is_file():
                sub[label] = {"lines": len(p.read_text(encoding="utf-8", errors="replace").splitlines()), "path": str(p)}
        rtl_dir = RESULTS_TASK3_DIR / rtl_name
        if rtl_dir.is_dir():
            sub["verilog_files"] = sorted(f.name for f in rtl_dir.glob("*.v"))
        info[prefix] = sub
    return info


def write_decision_guide(records: list[dict], pareto_names: list[str], code_info: dict) -> None:
    feas = [r for r in records if r["fits_xc7z020"]]
    # Pick candidate recommendations from feasible set
    best_acc = max(feas, key=lambda r: (r.get("hls_cpp_test_acc_1000", 0.0), -r["latency_worst_us_est_clk"]))
    fastest = min(feas, key=lambda r: (r["latency_worst_us_est_clk"], r["peak_resource_pct"]))
    smallest = min(feas, key=lambda r: (r["peak_resource_pct"], r["latency_worst_us_est_clk"]))
    # Balanced: feasible, timing_met, Fixed-8 or better accuracy (>= 98.4%), minimizing normalized (latency + peak_res)
    high_acc_feas = [r for r in feas if r.get("hls_cpp_test_acc_1000", 0.0) >= 0.984 and r["timing_met"]]
    if not high_acc_feas:
        high_acc_feas = feas
    max_lat = max(r["latency_worst_us_est_clk"] for r in high_acc_feas)
    max_res = max(r["peak_resource_pct"] for r in high_acc_feas)
    balanced = min(
        high_acc_feas,
        key=lambda r: 0.5 * (r["latency_worst_us_est_clk"] / max_lat) + 0.5 * (r["peak_resource_pct"] / max_res),
    )

    lines = [
        "# Task 3 — `hls4ml` Design-Space Exploration & Decision Guide",
        "",
        "> **Important Distinction:** All latency, initiation interval (II), clock, Fmax, throughput, and FPGA resource utilization figures below are **Vitis HLS 2026.1 synthesis estimates** for `xc7z020clg400-1` (Zynq-7020: `53,200` LUT, `106,400` FF, `220` DSP48E1, `280` BRAM18K), not measured physical FPGA board performance.",
        "",
        "## 1. Master Comparison Table (All Synthesized Configurations)",
        "",
        "| Experiment | Group | RF | Prec | Clk (Est/Tgt ns) | Strategy / Conv | C++ Acc (1k) | Lat (cyc / us) | II (cyc) | FPS (Est) | LUT (%) | FF (%) | DSP (%) | BRAM (%) | Fits |",
        "| :--- | :--- | ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in records:
        par_tag = " **★**" if r["exp_name"] in pareto_names else ""
        fits_str = "Yes" if r["fits_xc7z020"] else "**NO**"
        lines.append(
            f"| `{r['exp_name']}`{par_tag} | {r['sweep_group']} | {r['reuse_factor']} | {r['precision_name']} | "
            f"{r['estimated_clock_ns']:.2f} / {r['target_clock_ns']:.1f} | {r['strategy']} / {r['conv_impl']} | "
            f"{r.get('hls_cpp_test_acc_1000', 0.0)*100:.2f}% | "
            f"{r['worst_latency_cycles']:,} / {r['latency_worst_us_est_clk']:.1f} | "
            f"{r['interval_max_cycles']:,} | {r['throughput_fps_est_clk']:,.0f} | "
            f"{r['lut']:,} ({r['lut_pct']}%) | {r['ff']:,} ({r['ff_pct']}%) | "
            f"{r['dsp']} ({r['dsp_pct']}%) | {r['bram_18k']} ({r['bram_pct']}%) | {fits_str} |"
        )

    lines += [
        "",
        "*(★ denotes Pareto-optimal feasible designs minimizing latency and peak resource utilization while maintaining accuracy.)*",
        "",
        "## 2. Top Candidate Recommendations",
        "",
        "| Profile | Configuration | C++ Acc (1k) | Worst Latency | II (cyc) | Est. FPS | Peak Resource | Why Pick It |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
        f"| **Balanced Sweet Spot** | `{balanced['exp_name']}` | {balanced.get('hls_cpp_test_acc_1000', 0)*100:.2f}% | {balanced['latency_worst_us_est_clk']:.1f} us ({balanced['worst_latency_cycles']:,} cyc) | {balanced['interval_max_cycles']:,} | {balanced['throughput_fps_est_clk']:,.0f} | {balanced['peak_resource_pct']}% | Meets timing cleanly with strong throughput and moderate Zynq-7020 utilization. |",
        f"| **Lowest Latency / Max FPS** | `{fastest['exp_name']}` | {fastest.get('hls_cpp_test_acc_1000', 0)*100:.2f}% | {fastest['latency_worst_us_est_clk']:.1f} us ({fastest['worst_latency_cycles']:,} cyc) | {fastest['interval_max_cycles']:,} | {fastest['throughput_fps_est_clk']:,.0f} | {fastest['peak_resource_pct']}% | Minimum latency & highest frame rate within `xc7z020` capacity. |",
        f"| **Minimum Area** | `{smallest['exp_name']}` | {smallest.get('hls_cpp_test_acc_1000', 0)*100:.2f}% | {smallest['latency_worst_us_est_clk']:.1f} us ({smallest['worst_latency_cycles']:,} cyc) | {smallest['interval_max_cycles']:,} | {smallest['throughput_fps_est_clk']:,.0f} | {smallest['peak_resource_pct']}% | Leaves maximum FPGA headroom for AXI-DMA, Zynq PS interconnect, and peripherals. |",
        f"| **Highest Accuracy** | `{best_acc['exp_name']}` | {best_acc.get('hls_cpp_test_acc_1000', 0)*100:.2f}% | {best_acc['latency_worst_us_est_clk']:.1f} us ({best_acc['worst_latency_cycles']:,} cyc) | {best_acc['interval_max_cycles']:,} | {best_acc['throughput_fps_est_clk']:,.0f} | {best_acc['peak_resource_pct']}% | Highest validation accuracy among feasible designs. |",
        "",
        "## 3. How to Decide Each Variable",
        "",
        "1. **`ReuseFactor` (Parallelism vs. Area):** Controls how many cycles each MAC/DSP unit is shared across. Lowering `RF` increases parallelism (cutting latency and II) at the cost of higher DSP/LUT usage; raising `RF` reduces DSP/LUT usage at the cost of longer latency and lower FPS (see `fig1_reuse_factor_sweep.png`).",
        "2. **Fixed-Point Precision (Accuracy vs. LUT/DSP/BRAM):** Moving from `Fixed-16` down to `Fixed-8` reduces bit-width and weight storage substantially while preserving near-FP32 accuracy; `Fixed-6` saves additional area but shows quantization accuracy loss (see `fig2_precision_sweep.png`).",
        "3. **Target Clock Period (`ClockPeriod`):** Tightening the clock target (e.g., `5 ns` / 200 MHz) can fail timing closure or inflate FF/LUT pipelining, while `10 ns` (100 MHz) or `7.5 ns` achieves reliable positive slack on Zynq-7020 (see `fig3_clock_period_sweep.png`).",
        "4. **`Strategy` & `ConvImplementation`:** `Resource` + `LineBuffer` is tailored for streaming CNNs on mid-size FPGAs like Zynq-7020, whereas `Encoded` or `Latency` shifts buffering/unrolling trade-offs (see `fig4_strategy_conv_comparison.png`).",
        "",
        "## 4. Generated HLS C++ & Verilog RTL Inspection (`rf72_fixed8_clk10` & `optimal_balanced_fixed8_clk15`)",
        "",
    ]
    for title, key, rtl_sub in (
        ("Baseline (`rf72_fixed8_clk10`)", "baseline", "results/task3/rtl_baseline/"),
        ("Final Recommended (`optimal_balanced_fixed8_clk15`)", "optimal", "results/task3/rtl_optimal/"),
    ):
        sub = code_info.get(key, {})
        if sub:
            lines.append(f"### {title}")
            if "myproject_cpp" in sub:
                lines.append(f"- `myproject.cpp`: `{sub['myproject_cpp']['lines']}` lines (top-level `hls::stream` dataflow pipeline connecting `conv2d_cl`, `relu`, `pooling2d_cl`, `dense`, and `softmax`).")
            if "parameters_h" in sub:
                lines.append(f"- `parameters.h`: `{sub['parameters_h']['lines']}` lines (per-layer compile-time `conv2d_config`, `pooling2d_config`, `dense_config`, `reuse_factor`, `n_filt`, and `LineBuffer` traits).")
            if "defines_h" in sub:
                lines.append(f"- `defines.h`: `{sub['defines_h']['lines']}` lines (exact `ap_fixed<W,I,AP_RND,AP_SAT>` typedefs per layer).")
            if "verilog_files" in sub:
                lines.append(f"- Generated Verilog RTL (`{rtl_sub}`): `{len(sub['verilog_files'])}` `.v` files (top module: `myproject.v`).")
            lines.append("")

    (RESULTS_TASK3_DIR / "task3_decision_guide.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    records = load_dse_records()
    if not records:
        raise RuntimeError("No successful DSE records found in results/task3/dse_results.json")

    feas = [r for r in records if r["fits_xc7z020"]]
    pareto_names = compute_pareto_frontier(feas)

    plot_reuse_factor_sweep(records, RESULTS_TASK3_DIR / "fig1_reuse_factor_sweep.png")
    plot_precision_sweep(records, RESULTS_TASK3_DIR / "fig2_precision_sweep.png")
    plot_clock_sweep(records, RESULTS_TASK3_DIR / "fig3_clock_period_sweep.png")
    plot_strategy_conv_comparison(records, RESULTS_TASK3_DIR / "fig4_strategy_conv_comparison.png")
    plot_pareto_decision_map(records, pareto_names, RESULTS_TASK3_DIR / "fig5_pareto_decision_map.png")

    code_info = inspect_baseline_hls_code()
    write_decision_guide(records, pareto_names, code_info)

    print("Generated all 5 decision graphs and task3_decision_guide.md in results/task3/")


if __name__ == "__main__":
    main()
