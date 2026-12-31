"""Task 3: hls4ml Conversion, C++ Validation, Vitis HLS 2026.1 Synthesis & Multi-Variable DSE.

Targets xc7z020clg400-1 (Zynq-7020) using io_stream and Vitis HLS 2026.1.
Sweeps ReuseFactor, fixed-point precision, target clock period, Strategy, and ConvImplementation.
All latency, II, clock, throughput, and utilization metrics are HLS synthesis estimates.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hls4ml
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

SEED = 42
FPGA_PART = "xc7z020clg400-1"
ZYNQ_CAPACITY = {"LUT": 53200, "FF": 106400, "DSP": 220, "BRAM_18K": 280}

VITIS_BIN = Path(r"C:\AMDDesignTools\2026.1\Vitis\bin")
VITIS_RUN_BAT = VITIS_BIN / "vitis-run.bat"
MINGW_BIN = Path(r"C:\AMDDesignTools\2026.1\Vitis\tps\mingw\10.0.0\win64.o\nt\bin")
MINGW_GPP = MINGW_BIN / "g++.exe"

MODELS_DIR = BASE_DIR / "models"
HLS_PRJ_ROOT = BASE_DIR / "hls4ml_prj"
RESULTS_TASK3_DIR = BASE_DIR / "results" / "task3"
REPORTS_DIR = RESULTS_TASK3_DIR / "reports"
TEMP_STAGING_ROOT = Path(r"C:\Users\user\AppData\Local\Temp\hls4ml_dse")


@dataclass(frozen=True)
class PrecisionProfile:
    name: str
    bit_width: int
    input_prec: str
    weight_prec: str
    relu_prec: str
    logit_prec: str
    accum_prec: str = "fixed<18,8,RND,SAT>"
    softmax_prec: str = "fixed<16,6>"


PREC_FIXED_6 = PrecisionProfile(
    name="Fixed-6",
    bit_width=6,
    input_prec="fixed<6,2,RND,SAT>",
    weight_prec="fixed<6,3,RND,SAT>",
    relu_prec="fixed<6,4,RND,SAT>",
    logit_prec="fixed<6,5,RND,SAT>",
)
PREC_FIXED_8 = PrecisionProfile(
    name="Fixed-8",
    bit_width=8,
    input_prec="fixed<8,2,RND,SAT>",
    weight_prec="fixed<8,2,RND,SAT>",
    relu_prec="fixed<8,5,RND,SAT>",
    logit_prec="fixed<8,6,RND,SAT>",
)
PREC_FIXED_10 = PrecisionProfile(
    name="Fixed-10",
    bit_width=10,
    input_prec="fixed<10,2,RND,SAT>",
    weight_prec="fixed<10,3,RND,SAT>",
    relu_prec="fixed<10,5,RND,SAT>",
    logit_prec="fixed<10,6,RND,SAT>",
)
PREC_FIXED_12 = PrecisionProfile(
    name="Fixed-12",
    bit_width=12,
    input_prec="fixed<12,2,RND,SAT>",
    weight_prec="fixed<12,5,RND,SAT>",
    relu_prec="fixed<12,5,RND,SAT>",
    logit_prec="fixed<12,6,RND,SAT>",
)
PREC_FIXED_16 = PrecisionProfile(
    name="Fixed-16",
    bit_width=16,
    input_prec="fixed<16,6,RND,SAT>",
    weight_prec="fixed<16,6,RND,SAT>",
    relu_prec="fixed<16,6,RND,SAT>",
    logit_prec="fixed<16,6,RND,SAT>",
)


@dataclass(frozen=True)
class ExperimentSpec:
    exp_name: str
    sweep_group: str
    reuse_factor: int
    precision: PrecisionProfile
    clock_ns: float
    strategy: str
    conv_impl: str
    run_csim: bool = True
    layer_reuse_map: dict[str, int] | None = None


BALANCED_RF_MAP: dict[str, int] = {
    "conv1": 3,
    "conv2": 24,
    "conv3": 108,
    "fc1": 288,
    "fc_out": 48,
}

OPTIMAL_BALANCED_RF_MAP: dict[str, int] = {
    "conv1": 9,
    "conv2": 36,
    "conv3": 216,
    "fc1": 432,
    "fc_out": 120,
}


EXPERIMENTS: list[ExperimentSpec] = [
    # Baseline anchor (shared across ReuseFactor, Precision, Clock, and Strategy/Conv sweeps)
    ExperimentSpec("rf72_fixed8_clk10", "Baseline / RF / Prec / Clock / Strategy", 72, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", True),
    # Sweep A: ReuseFactor (at Fixed-8, 10 ns, Resource, LineBuffer)
    ExperimentSpec("rf24_fixed8_clk10", "ReuseFactor", 24, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", False),
    ExperimentSpec("rf36_fixed8_clk10", "ReuseFactor", 36, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", False),
    ExperimentSpec("rf108_fixed8_clk10", "ReuseFactor", 108, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", False),
    ExperimentSpec("rf144_fixed8_clk10", "ReuseFactor", 144, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", False),
    # Sweep B: Fixed-Point Precision (at RF=72, 10 ns, Resource, LineBuffer)
    ExperimentSpec("rf72_fixed6_clk10", "Precision", 72, PREC_FIXED_6, 10.0, "Resource", "LineBuffer", True),
    ExperimentSpec("rf72_fixed10_clk10", "Precision", 72, PREC_FIXED_10, 10.0, "Resource", "LineBuffer", True),
    ExperimentSpec("rf72_fixed12_clk10", "Precision", 72, PREC_FIXED_12, 10.0, "Resource", "LineBuffer", True),
    ExperimentSpec("rf72_fixed16_clk10", "Precision", 72, PREC_FIXED_16, 10.0, "Resource", "LineBuffer", True),
    # Sweep C: Target Clock Period (at Fixed-8, RF=72, Resource, LineBuffer)
    ExperimentSpec("rf72_fixed8_clk5", "Clock", 72, PREC_FIXED_8, 5.0, "Resource", "LineBuffer", False),
    ExperimentSpec("rf72_fixed8_clk7_5", "Clock", 72, PREC_FIXED_8, 7.5, "Resource", "LineBuffer", False),
    ExperimentSpec("rf72_fixed8_clk15", "Clock", 72, PREC_FIXED_8, 15.0, "Resource", "LineBuffer", False),
    # Sweep D: Strategy / ConvImplementation / Dataflow-Balanced Per-Layer RF (at Fixed-8, 10 ns)
    ExperimentSpec("rf72_fixed8_clk10_res_enc", "Strategy / ConvImpl", 72, PREC_FIXED_8, 10.0, "Resource", "Encoded", True),
    ExperimentSpec("balanced_rf_fixed8_clk10", "Strategy / ConvImpl", 72, PREC_FIXED_8, 10.0, "Resource", "LineBuffer", True, BALANCED_RF_MAP),
    ExperimentSpec("optimal_balanced_fixed8_clk15", "Optimal / Strategy", 72, PREC_FIXED_8, 15.0, "Resource", "LineBuffer", True, OPTIMAL_BALANCED_RF_MAP),
]


def load_test_subsets(
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST test set and return aligned 1,000-image and 100-image stratified subsets."""
    local_mnist = BASE_DIR / "data" / "mnist.npz"
    if local_mnist.exists():
        with np.load(local_mnist) as f:
            x_test, y_test = f["x_test"], f["y_test"]
    else:
        (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]

    x_1000, _, y_1000, _ = train_test_split(
        x_test, y_test, train_size=1000, stratify=y_test, random_state=seed
    )
    idx_100, _, _, _ = train_test_split(
        np.arange(len(y_1000)), y_1000, train_size=100, stratify=y_1000, random_state=seed
    )
    x_100 = x_1000[idx_100]
    y_100 = y_1000[idx_100]
    return x_1000, y_1000, x_100, y_100, idx_100


def build_hls_config(model: keras.Model, spec: ExperimentSpec) -> dict:
    """Create a complete hls4ml 1.4.0 configuration dict with explicit per-layer settings."""
    cfg = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="Vitis")
    p = spec.precision

    cfg["Model"]["Strategy"] = spec.strategy
    cfg["Model"]["ReuseFactor"] = spec.reuse_factor
    cfg["Model"]["Precision"]["default"] = p.relu_prec

    layer_cfg = cfg["LayerName"]
    for lname, ldict in layer_cfg.items():
        if "ReuseFactor" in ldict:
            if spec.layer_reuse_map and lname in spec.layer_reuse_map:
                ldict["ReuseFactor"] = spec.layer_reuse_map[lname]
            else:
                ldict["ReuseFactor"] = spec.reuse_factor
        if "ConvImplementation" in ldict:
            ldict["ConvImplementation"] = spec.conv_impl

    layer_cfg["input_image"]["Precision"]["result"] = p.input_prec

    for conv_name in ("conv1", "conv2", "conv3"):
        layer_cfg[conv_name]["Precision"]["weight"] = p.weight_prec
        layer_cfg[conv_name]["Precision"]["bias"] = p.weight_prec
        layer_cfg[conv_name]["Precision"]["accum"] = p.accum_prec
        layer_cfg[conv_name]["Precision"]["result"] = p.relu_prec

    for pool_name in ("pool1", "pool2"):
        layer_cfg[pool_name]["Precision"]["accum"] = p.accum_prec
        layer_cfg[pool_name]["Precision"]["result"] = p.relu_prec

    for relu_name in ("relu1", "relu2", "relu3", "relu4"):
        layer_cfg[relu_name]["Precision"]["result"] = p.relu_prec

    layer_cfg["fc1"]["Precision"]["weight"] = p.weight_prec
    layer_cfg["fc1"]["Precision"]["bias"] = p.weight_prec
    layer_cfg["fc1"]["Precision"]["accum"] = p.accum_prec
    layer_cfg["fc1"]["Precision"]["result"] = p.relu_prec

    layer_cfg["fc_out"]["Precision"]["weight"] = p.weight_prec
    layer_cfg["fc_out"]["Precision"]["bias"] = p.weight_prec
    layer_cfg["fc_out"]["Precision"]["accum"] = p.accum_prec
    layer_cfg["fc_out"]["Precision"]["result"] = p.logit_prec

    layer_cfg["softmax"]["Precision"]["result"] = p.softmax_prec
    layer_cfg["softmax"]["Implementation"] = "stable"

    return cfg


def write_tb_data(prj_dir: Path, x_tb: np.ndarray, y_fp32_probs: np.ndarray) -> None:
    """Write tb_input_features.dat and tb_output_predictions.dat for Vitis csim_design."""
    tb_dir = prj_dir / "tb_data"
    tb_dir.mkdir(parents=True, exist_ok=True)
    x_flat = x_tb.reshape(len(x_tb), -1)
    np.savetxt(tb_dir / "tb_input_features.dat", x_flat, fmt="%.6f", delimiter=" ")
    np.savetxt(tb_dir / "tb_output_predictions.dat", y_fp32_probs, fmt="%.6f", delimiter=" ")


def parse_csim_results(csim_log_path: Path) -> np.ndarray | None:
    """Parse tb_data/csim_results.log produced by myproject_test.cpp."""
    if not csim_log_path.is_file():
        return None
    rows: list[list[float]] = []
    for line in csim_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [float(v) for v in line.split()]
        if len(vals) == 10:
            rows.append(vals)
    return np.array(rows, dtype=np.float32) if rows else None


def compile_and_eval_mingw_dll(
    prj_dir: Path,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    fp32_probs_eval: np.ndarray,
) -> dict:
    """Compile myproject.cpp + myproject_bridge.cpp with bundled MinGW g++ and run 1,000-image validation."""
    if not MINGW_GPP.is_file():
        return {"dll_status": "skipped", "error": f"MinGW g++ not found at {MINGW_GPP}"}

    dll_path = prj_dir / "firmware" / "myproject.dll"
    weights_dir = (prj_dir / "firmware" / "weights").as_posix()

    cmd = [
        str(MINGW_GPP),
        "-O3",
        "-std=c++11",
        "-Ifirmware/ap_types/",
        f'-DWEIGHTS_DIR="{weights_dir}"',
        "-shared",
        "-static-libgcc",
        "-static-libstdc++",
        "firmware/myproject.cpp",
        "myproject_bridge.cpp",
        "-o",
        str(dll_path),
    ]
    env = os.environ.copy()
    env["PATH"] = f"{MINGW_BIN};{env.get('PATH', '')}"

    res = subprocess.run(
        cmd,
        cwd=str(prj_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0 or not dll_path.is_file():
        return {
            "dll_status": "compile_failed",
            "error": (res.stdout + "\n" + res.stderr)[-1200:],
        }

    # Inspect bridge header/cpp to confirm exact exported float symbol name
    bridge_text = (prj_dir / "myproject_bridge.cpp").read_text(encoding="utf-8")
    if "myproject_float" not in bridge_text:
        return {"dll_status": "failed", "error": "myproject_float symbol not found in myproject_bridge.cpp"}

    with os.add_dll_directory(str(MINGW_BIN)):
        lib = ctypes.CDLL(str(dll_path))
        fn = lib.myproject_float
        fn.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        ]
        fn.restype = None

        n_samples = len(x_eval)
        preds_probs = np.zeros((n_samples, 10), dtype=np.float32)
        in_buf = np.ascontiguousarray(x_eval, dtype=np.float32)
        out_buf = np.zeros(10, dtype=np.float32)

        for i in range(n_samples):
            sample = np.ascontiguousarray(in_buf[i].ravel(), dtype=np.float32)
            fn(sample, out_buf)
            preds_probs[i] = out_buf

    hls_preds = np.argmax(preds_probs, axis=1)
    fp32_preds = np.argmax(fp32_probs_eval, axis=1)
    return {
        "dll_status": "success",
        "hls_cpp_test_acc_1000": float(np.mean(hls_preds == y_eval)),
        "top1_agreement_vs_fp32_1000": float(np.mean(hls_preds == fp32_preds)),
        "prob_mae_vs_fp32_1000": float(np.mean(np.abs(preds_probs - fp32_probs_eval))),
        "prob_max_err_vs_fp32_1000": float(np.max(np.abs(preds_probs - fp32_probs_eval))),
        "preds_probs": preds_probs,
    }


def write_build_opt_tcl(prj_dir: Path, run_csim: bool) -> None:
    """Write build_opt.tcl matching VitisBackend._write_build_opts."""
    content = "\n".join(
        [
            "array set opt {",
            "    reset      1",
            f"    csim       {1 if run_csim else 0}",
            "    synth      1",
            "    cosim      0",
            "    validation 0",
            "    export     0",
            "    vsynth     0",
            "    fifo_opt   0",
            "    pnr        0",
            "}",
            "",
        ]
    )
    (prj_dir / "build_opt.tcl").write_text(content, encoding="utf-8")


def run_vitis_hls(work_dir: Path, run_csim: bool) -> tuple[bool, float, str]:
    """Run Vitis HLS 2026.1 via vitis-run.bat --mode hls --tcl build_prj.tcl."""
    write_build_opt_tcl(work_dir, run_csim=run_csim)
    env = os.environ.copy()
    env["PATH"] = f"{VITIS_BIN};{MINGW_BIN};{env.get('PATH', '')}"

    stdout_log = work_dir / "build_stdout.log"
    stderr_log = work_dir / "build_stderr.log"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(VITIS_RUN_BAT), "--tcl", "build_prj.tcl", "--mode", "hls"],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    elapsed_s = time.perf_counter() - t0
    stdout_log.write_text(proc.stdout, encoding="utf-8", errors="replace")
    stderr_log.write_text(proc.stderr, encoding="utf-8", errors="replace")

    xml_path = work_dir / "myproject_prj" / "solution1" / "syn" / "report" / "myproject_csynth.xml"
    ok = proc.returncode == 0 and xml_path.is_file()
    tail_msg = (proc.stdout + "\n" + proc.stderr)[-1500:]
    return ok, elapsed_s, tail_msg


def parse_csynth_xml(xml_path: Path, target_clock_ns: float) -> dict:
    """Parse Vitis HLS myproject_csynth.xml into clean synthesis estimate metrics."""
    root = ET.parse(xml_path).getroot()
    perf = root.find("./PerformanceEstimates")
    timing = perf.find("./SummaryOfTimingAnalysis")
    lat = perf.find("./SummaryOfOverallLatency")
    area = root.find("./AreaEstimates")
    res = area.find("./Resources")
    avail = area.find("./AvailableResources")

    def _flt(node, tag, default=0.0):
        el = node.find(f"./{tag}") if node is not None else None
        return float(el.text) if el is not None and el.text else default

    def _int(node, tag, default=0):
        el = node.find(f"./{tag}") if node is not None else None
        return int(float(el.text)) if el is not None and el.text else default

    est_clk = _flt(timing, "EstimatedClockPeriod")
    tgt_clk = _flt(root.find("./UserAssignments"), "TargetClockPeriod", target_clock_ns)
    best_lat = _int(lat, "Best-caseLatency")
    avg_lat = _int(lat, "Average-caseLatency", best_lat)
    worst_lat = _int(lat, "Worst-caseLatency")
    ii_min = _int(lat, "Interval-min")
    ii_max = _int(lat, "Interval-max")

    lut = _int(res, "LUT")
    ff = _int(res, "FF")
    dsp = _int(res, "DSP") if res.find("./DSP") is not None else _int(res, "DSP48E")
    bram = _int(res, "BRAM_18K")
    uram = _int(res, "URAM")

    avail_lut = _int(avail, "LUT", ZYNQ_CAPACITY["LUT"])
    avail_ff = _int(avail, "FF", ZYNQ_CAPACITY["FF"])
    avail_dsp = _int(avail, "DSP", ZYNQ_CAPACITY["DSP"]) if avail.find("./DSP") is not None else _int(avail, "DSP48E", ZYNQ_CAPACITY["DSP"])
    avail_bram = _int(avail, "BRAM_18K", ZYNQ_CAPACITY["BRAM_18K"])

    lut_pct = 100.0 * lut / avail_lut
    ff_pct = 100.0 * ff / avail_ff
    dsp_pct = 100.0 * dsp / avail_dsp
    bram_pct = 100.0 * bram / avail_bram
    peak_pct = max(lut_pct, ff_pct, dsp_pct, bram_pct)

    fmax_mhz = (1000.0 / est_clk) if est_clk > 0 else 0.0
    lat_worst_us = worst_lat * est_clk / 1000.0
    lat_target_us = worst_lat * tgt_clk / 1000.0
    fps_est = (1e9 / (ii_max * est_clk)) if (ii_max > 0 and est_clk > 0) else 0.0
    fps_target = (1e9 / (ii_max * tgt_clk)) if (ii_max > 0 and tgt_clk > 0) else 0.0

    return {
        "target_clock_ns": tgt_clk,
        "estimated_clock_ns": est_clk,
        "timing_slack_ns": round(tgt_clk - est_clk, 4),
        "timing_met": bool(est_clk <= tgt_clk),
        "estimated_fmax_mhz": round(fmax_mhz, 2),
        "best_latency_cycles": best_lat,
        "avg_latency_cycles": avg_lat,
        "worst_latency_cycles": worst_lat,
        "interval_min_cycles": ii_min,
        "interval_max_cycles": ii_max,
        "latency_worst_us_est_clk": round(lat_worst_us, 3),
        "latency_worst_us_target_clk": round(lat_target_us, 3),
        "throughput_fps_est_clk": round(fps_est, 1),
        "throughput_fps_target_clk": round(fps_target, 1),
        "lut": lut,
        "ff": ff,
        "dsp": dsp,
        "bram_18k": bram,
        "uram": uram,
        "lut_pct": round(lut_pct, 2),
        "ff_pct": round(ff_pct, 2),
        "dsp_pct": round(dsp_pct, 2),
        "bram_pct": round(bram_pct, 2),
        "peak_resource_pct": round(peak_pct, 2),
        "fits_xc7z020": bool(peak_pct <= 100.0),
    }


def archive_experiment_outputs(
    exp_name: str,
    vitis_work_dir: Path,
    workspace_prj_dir: Path,
    used_staging: bool,
) -> int:
    """Copy synthesis reports, csim logs, and Verilog RTL into results/task3/reports/<exp_name>/."""
    out_rpt_dir = REPORTS_DIR / exp_name
    out_rpt_dir.mkdir(parents=True, exist_ok=True)

    sln_dir = vitis_work_dir / "myproject_prj" / "solution1"
    syn_rpt_dir = sln_dir / "syn" / "report"
    syn_verilog_dir = sln_dir / "syn" / "verilog"
    csim_rpt_dir = sln_dir / "csim" / "report"

    for f in (
        syn_rpt_dir / "myproject_csynth.rpt",
        syn_rpt_dir / "myproject_csynth.xml",
        csim_rpt_dir / "myproject_csim.log",
        sln_dir / "csim" / "build" / "tb_data" / "csim_results.log",
        vitis_work_dir / "build_stdout.log",
        vitis_work_dir / "build_stderr.log",
    ):
        if f.is_file():
            shutil.copy2(f, out_rpt_dir / f.name)
    if not (out_rpt_dir / "csim_results.log").is_file():
        alt_csim = vitis_work_dir / "tb_data" / "csim_results.log"
        if alt_csim.is_file():
            shutil.copy2(alt_csim, out_rpt_dir / "csim_results.log")

    verilog_files = list(syn_verilog_dir.glob("*.v")) if syn_verilog_dir.is_dir() else []

    # If staged in a spaceless temp dir, also sync reports and Verilog RTL back to workspace hls4ml_prj
    if used_staging:
        ws_sln = workspace_prj_dir / "myproject_prj" / "solution1"
        for sub in ("syn/report", "syn/verilog", "csim/report"):
            src = sln_dir / sub
            dst = ws_sln / sub
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                for item in src.iterdir():
                    if item.is_file():
                        shutil.copy2(item, dst / item.name)
        for log_name in ("tb_data/csim_results.log", "build_stdout.log", "build_stderr.log"):
            src_f = vitis_work_dir / log_name
            if src_f.is_file():
                dst_f = workspace_prj_dir / log_name
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)

    return len(verilog_files)


def run_single_experiment(
    spec: ExperimentSpec,
    model: keras.Model,
    x_1000: np.ndarray,
    y_1000: np.ndarray,
    fp32_probs_1000: np.ndarray,
    x_100: np.ndarray,
    y_100: np.ndarray,
    fp32_probs_100: np.ndarray,
    idx_100: np.ndarray,
    force_staging: bool = True,
) -> tuple[dict, bool]:
    """Convert, validate, and synthesize one configuration. Returns (record, used_staging)."""
    print(f"\n=== Running {spec.exp_name} ({spec.sweep_group}) ===")
    prj_dir = HLS_PRJ_ROOT / spec.exp_name
    if prj_dir.exists():
        shutil.rmtree(prj_dir)
    prj_dir.mkdir(parents=True, exist_ok=True)

    rpt_dir = REPORTS_DIR / spec.exp_name
    rpt_dir.mkdir(parents=True, exist_ok=True)

    hls_cfg = build_hls_config(model, spec)
    (rpt_dir / "hls_config.json").write_text(json.dumps(hls_cfg, indent=2), encoding="utf-8")

    record: dict = {
        "exp_name": spec.exp_name,
        "sweep_group": spec.sweep_group,
        "reuse_factor": spec.reuse_factor,
        "precision_name": spec.precision.name,
        "bit_width": spec.precision.bit_width,
        "weight_prec": spec.precision.weight_prec,
        "relu_prec": spec.precision.relu_prec,
        "logit_prec": spec.precision.logit_prec,
        "clock_ns": spec.clock_ns,
        "strategy": spec.strategy,
        "conv_impl": spec.conv_impl,
        "status": "pending",
    }

    try:
        hls_model = hls4ml.converters.convert_from_keras_model(
            model,
            hls_config=hls_cfg,
            output_dir=str(prj_dir),
            part=FPGA_PART,
            io_type="io_stream",
            clock_period=spec.clock_ns,
            backend="Vitis",
        )
        hls_model.write()
    except Exception as exc:
        record["status"] = "convert_failed"
        record["error"] = str(exc)
        print(f"  [ERROR] Conversion failed: {exc}")
        return record, force_staging

    # Write tb_data for Vitis csim_design
    write_tb_data(prj_dir, x_100, fp32_probs_100)

    # 1) Fast MinGW C++ DLL validation across 1,000 test images
    dll_res = compile_and_eval_mingw_dll(prj_dir, x_1000, y_1000, fp32_probs_1000)
    dll_probs = dll_res.pop("preds_probs", None)
    record.update(dll_res)
    if dll_res.get("dll_status") == "success":
        print(
            f"  MinGW C++ DLL (1,000 imgs): acc={dll_res['hls_cpp_test_acc_1000']*100:.2f}%, "
            f"agree={dll_res['top1_agreement_vs_fp32_1000']*100:.2f}%, "
            f"MAE={dll_res['prob_mae_vs_fp32_1000']:.5f}"
        )
        if spec.exp_name == "rf72_fixed8_clk10" and dll_probs is not None:
            np.savez_compressed(
                RESULTS_TASK3_DIR / "baseline_validation_1000.npz",
                y_true=y_1000,
                fp32_probs=fp32_probs_1000,
                hls_cpp_probs=dll_probs,
            )
    else:
        print(f"  [WARN] MinGW DLL check: {dll_res.get('dll_status')} -> {dll_res.get('error', '')[:200]}")

    # 2) Run Vitis HLS 2026.1 (try workspace first unless force_staging; fall back to spaceless staging on error)
    used_staging = force_staging
    vitis_work_dir = prj_dir
    if force_staging:
        vitis_work_dir = TEMP_STAGING_ROOT / spec.exp_name
        if vitis_work_dir.exists():
            shutil.rmtree(vitis_work_dir)
        shutil.copytree(prj_dir, vitis_work_dir)

    ok, synth_s, tail_msg = run_vitis_hls(vitis_work_dir, run_csim=spec.run_csim)
    if not ok and not force_staging:
        print("  [INFO] Workspace Vitis run failed (likely path spaces); retrying in spaceless staging directory...")
        used_staging = True
        vitis_work_dir = TEMP_STAGING_ROOT / spec.exp_name
        if vitis_work_dir.exists():
            shutil.rmtree(vitis_work_dir)
        shutil.copytree(prj_dir, vitis_work_dir)
        ok, synth_s, tail_msg = run_vitis_hls(vitis_work_dir, run_csim=spec.run_csim)

    record["vitis_wall_time_s"] = round(synth_s, 2)
    record["used_staging_dir"] = used_staging

    if not ok:
        record["status"] = "vitis_failed"
        record["error"] = tail_msg[-800:]
        archive_experiment_outputs(spec.exp_name, vitis_work_dir, prj_dir, used_staging)
        print(f"  [ERROR] Vitis HLS failed in {synth_s:.1f}s")
        return record, used_staging

    # 3) Parse Vitis csim_results.log if csim ran
    if spec.run_csim:
        csim_log_candidates = [
            vitis_work_dir / "myproject_prj" / "solution1" / "csim" / "build" / "tb_data" / "csim_results.log",
            vitis_work_dir / "tb_data" / "csim_results.log",
        ]
        csim_probs = None
        for cand in csim_log_candidates:
            csim_probs = parse_csim_results(cand)
            if csim_probs is not None:
                break
        if csim_probs is not None and len(csim_probs) == len(y_100):
            csim_preds = np.argmax(csim_probs, axis=1)
            fp32_preds_100 = np.argmax(fp32_probs_100, axis=1)
            record["vitis_csim_acc_100"] = float(np.mean(csim_preds == y_100))
            record["vitis_csim_agree_fp32_100"] = float(np.mean(csim_preds == fp32_preds_100))
            if dll_probs is not None:
                dll_100_probs = dll_probs[idx_100]
                record["csim_vs_dll_max_diff"] = float(np.max(np.abs(csim_probs - dll_100_probs)))
            print(
                f"  Vitis csim (100 imgs): acc={record['vitis_csim_acc_100']*100:.2f}%, "
                f"agree={record['vitis_csim_agree_fp32_100']*100:.2f}%, "
                f"max_diff_vs_dll={record.get('csim_vs_dll_max_diff', -1.0):.2e}"
            )

    # 4) Parse csynth.xml & archive reports + Verilog RTL
    xml_path = vitis_work_dir / "myproject_prj" / "solution1" / "syn" / "report" / "myproject_csynth.xml"
    synth_metrics = parse_csynth_xml(xml_path, target_clock_ns=spec.clock_ns)
    verilog_count = archive_experiment_outputs(spec.exp_name, vitis_work_dir, prj_dir, used_staging)

    record.update(synth_metrics)
    record["verilog_file_count"] = verilog_count
    record["status"] = "success"

    print(
        f"  Vitis csynth ({synth_s:.1f}s): Lat={synth_metrics['worst_latency_cycles']} cyc "
        f"({synth_metrics['latency_worst_us_est_clk']:.1f} us), II={synth_metrics['interval_max_cycles']}, "
        f"Clk={synth_metrics['estimated_clock_ns']:.2f}/{synth_metrics['target_clock_ns']:.1f} ns, "
        f"LUT={synth_metrics['lut']} ({synth_metrics['lut_pct']}%), "
        f"FF={synth_metrics['ff']} ({synth_metrics['ff_pct']}%), "
        f"DSP={synth_metrics['dsp']} ({synth_metrics['dsp_pct']}%), "
        f"BRAM={synth_metrics['bram_18k']} ({synth_metrics['bram_pct']}%), "
        f"RTL files={verilog_count}"
    )

    if used_staging and vitis_work_dir.exists():
        shutil.rmtree(vitis_work_dir, ignore_errors=True)

    return record, used_staging


def save_dse_tables(records: list[dict]) -> None:
    """Save dse_results.json and dse_results.csv."""
    RESULTS_TASK3_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_TASK3_DIR / "dse_results.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    csv_fields = [
        "exp_name",
        "sweep_group",
        "status",
        "reuse_factor",
        "precision_name",
        "bit_width",
        "clock_ns",
        "strategy",
        "conv_impl",
        "hls_cpp_test_acc_1000",
        "top1_agreement_vs_fp32_1000",
        "prob_mae_vs_fp32_1000",
        "vitis_csim_acc_100",
        "target_clock_ns",
        "estimated_clock_ns",
        "timing_slack_ns",
        "timing_met",
        "estimated_fmax_mhz",
        "best_latency_cycles",
        "worst_latency_cycles",
        "interval_min_cycles",
        "interval_max_cycles",
        "latency_worst_us_est_clk",
        "latency_worst_us_target_clk",
        "throughput_fps_est_clk",
        "lut",
        "lut_pct",
        "ff",
        "ff_pct",
        "dsp",
        "dsp_pct",
        "bram_18k",
        "bram_pct",
        "peak_resource_pct",
        "fits_xc7z020",
        "verilog_file_count",
        "vitis_wall_time_s",
    ]
    csv_path = RESULTS_TASK3_DIR / "dse_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def copy_clean_rtl(exp_name: str, dest_dir: Path) -> None:
    """Copy generated Verilog RTL files for an experiment into a clean folder."""
    src = HLS_PRJ_ROOT / exp_name / "myproject_prj" / "solution1" / "syn" / "verilog"
    if not src.is_dir():
        return
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for vf in src.glob("*.v"):
        shutil.copy2(vf, dest_dir / vf.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3: hls4ml conversion & Vitis HLS 2026.1 DSE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Run only the baseline pilot configuration")
    mode.add_argument("--all", action="store_true", help="Run all 15 DSE configurations")
    parser.add_argument("--force", action="store_true", help="Re-run experiments even if already completed")
    args = parser.parse_args()

    RESULTS_TASK3_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    HLS_PRJ_ROOT.mkdir(parents=True, exist_ok=True)

    model = keras.models.load_model(MODELS_DIR / "mnist_cnn_fp32.keras")
    print("=== Loaded Trained Keras Model for Task 3 ===")
    model.summary()

    x_1000, y_1000, x_100, y_100, idx_100 = load_test_subsets(SEED)
    fp32_probs_1000 = model.predict(x_1000, batch_size=256, verbose=0)
    fp32_probs_100 = fp32_probs_1000[idx_100]

    results_json_path = RESULTS_TASK3_DIR / "dse_results.json"
    existing_by_name: dict[str, dict] = {}
    if results_json_path.is_file():
        for item in json.loads(results_json_path.read_text(encoding="utf-8")):
            existing_by_name[item["exp_name"]] = item

    selected_specs = EXPERIMENTS[:1] if args.pilot or not args.all else EXPERIMENTS
    force_staging = True

    for spec in selected_specs:
        prev = existing_by_name.get(spec.exp_name)
        if prev and prev.get("status") == "success" and not args.force:
            print(f"\n=== Skipping {spec.exp_name} (already completed) ===")
            continue

        rec, used_staging = run_single_experiment(
            spec=spec,
            model=model,
            x_1000=x_1000,
            y_1000=y_1000,
            fp32_probs_1000=fp32_probs_1000,
            x_100=x_100,
            y_100=y_100,
            fp32_probs_100=fp32_probs_100,
            idx_100=idx_100,
            force_staging=force_staging,
        )
        if used_staging:
            force_staging = True

        existing_by_name[spec.exp_name] = rec
        ordered_records = [existing_by_name[s.exp_name] for s in EXPERIMENTS if s.exp_name in existing_by_name]
        save_dse_tables(ordered_records)

    # Archive clean Verilog RTL for baseline, balanced, and optimal configs
    if existing_by_name.get("rf72_fixed8_clk10", {}).get("status") == "success":
        copy_clean_rtl("rf72_fixed8_clk10", RESULTS_TASK3_DIR / "rtl_baseline")
    if existing_by_name.get("balanced_rf_fixed8_clk10", {}).get("status") == "success":
        copy_clean_rtl("balanced_rf_fixed8_clk10", RESULTS_TASK3_DIR / "rtl_balanced")
    if existing_by_name.get("optimal_balanced_fixed8_clk15", {}).get("status") == "success":
        copy_clean_rtl("optimal_balanced_fixed8_clk15", RESULTS_TASK3_DIR / "rtl_optimal")

    print("\n=== Task 3 DSE Run Complete ===")
    print(f"Saved results to {RESULTS_TASK3_DIR / 'dse_results.json'} and {RESULTS_TASK3_DIR / 'dse_results.csv'}")


if __name__ == "__main__":
    main()
