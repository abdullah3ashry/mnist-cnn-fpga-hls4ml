# Workspace Agent Rules — CIE 452 FPGA HLS (`hls4ml`) Assignment

These rules are always active for this repository.

## 1. Automatic Progress Tracking (`PROGRESS.md`)
1. **Session Startup:** At the start of every session in this workspace, read `PROGRESS.md` before proposing or running work so you have full continuity on completed tasks, environment setup, and current blockers.
2. **Automatic Updates:** Automatically update `PROGRESS.md` **without waiting for the user to ask** whenever any of the following occurs:
   - A checklist item or milestone is started or completed (`[ ]` -> `[x]`)
   - New verified metrics, synthesis reports, or comparison results are produced
   - New scripts, models, HLS projects, or report files are created
   - An environment workaround, Windows/Vitis quirk, or design decision is discovered
   - Before any `git commit` or at the end of a work session
3. Keep `PROGRESS.md` factual: only record numbers, file paths, and statuses directly observed from files or tool output. Update the **Resume Here** section, the **Master Checklist**, any relevant **Results / Metrics** tables, and append a concise row to the **Session Log**.

## 2. Project & Toolchain Conventions
- **Python environment:** Always use `.venv\Scripts\python.exe` (Python 3.12.16, TensorFlow 2.22.1, Keras 3.16.0, `hls4ml 1.4.0`, NumPy 2.2.6).
- **Target FPGA:** `xc7z020clg400-1` (Zynq-7020: 53,200 LUTs, 106,400 FFs, 220 DSP48E1, 280 BRAM18K).
- **AMD / Xilinx Tools:** Vivado & Vitis HLS `2026.1` are installed at `C:\AMDDesignTools\2026.1` (`Vitis\bin\vitis-run.bat`, `Vitis\.settings64-Vitis_for_HLS.bat`, bundled MinGW `10.0.0`).
- **Scope:** Only Tasks 1, 2, and 3 (`hls4ml` flow) are in scope; no manual Vivado HLS C/C++ implementation is required unless the user explicitly asks for one.
- **Reporting Integrity:** Always label HLS latency, II, clock, and resource utilization numbers as **HLS synthesis estimates**, not measured physical FPGA board performance (unless physical hardware deployment is actually performed).
