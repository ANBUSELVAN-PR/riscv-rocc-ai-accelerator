# Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse

> **Final-Year Engineering Project & IEEE Research Paper**
> *Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference*

A 100% open-source end-to-end hardware/software co-design framework implementing a quantized **INT8 RoCC AI Coprocessor** featuring a **4×4 MAC array**, **dual-bank local SRAM scratchpad** for spatial and temporal weight/activation reuse, and **fused post-processing** (bias addition, quantization right-shift, ReLU, and INT8 clamping).

---

## 1. 4-Layer Co-Design Architecture

```text
+-----------------------------------------------------------------------------+
| Layer 1: AI Workload & INT8 Quantization (sw/model/)                        |
|   PyTorch EdgeTinyBlock -> Symmetric INT8 PTQ -> Packed C Header Export     |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Layer 2: Bare-Metal RISC-V Software & RoCC ISA (sw/baremetal/)              |
|   Custom-0 (0x0B) .insn Macros (CFG, LD_W, LD_A, EXEC, READ) + rdcycle      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Layer 3: Coprocessor Microarchitecture RTL (rtl/)                           |
|   rocc_ai_accel FSM -> Dual-Bank Scratchpad -> 4x4 MAC Array -> Post-Proc   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Layer 4: Cycle-Accurate Verification & Open-Source PPA (tb/, sim/, synth/)  |
|   Verilator + GTKWave Functional Signoff -> Yosys + OpenLane Sky130 PPA     |
+-----------------------------------------------------------------------------+
```

---

## 2. Repository Map & Teammate Track Guide

| Path | Track | Description |
| :--- | :---: | :--- |
| `rtl/mac_pe.sv` | `[HW]` | Signed INT8×INT8→INT32 Multiply-Accumulate Processing Element |
| `rtl/mac_array_4x4.sv` | `[HW]` | 4×4 output-stationary compute tile (16 MACs/cycle, 4× operand reuse) |
| `rtl/scratchpad_mem.sv` | `[HW]` | Dual-bank local SRAM scratchpad (`W_BANK` & `A_BANK`) |
| `rtl/post_process.sv` | `[HW]` | 4-lane fused bias add, arithmetic shift, ReLU, and INT8 clamp |
| `rtl/rocc_ai_accel.sv` | `[HW]` | Top-level RoCC interface wrapper, DMA fetch engine, and master FSM |
| `tb/tb_rocc_ai_accel.cpp` | `[SW]` | Verilator C++ cycle-accurate testbench with golden reference & reuse test |
| `sim/Makefile` | `[SW]` | Automated `lint`, `sim`, and `wave` (GTKWave) targets |
| `sw/model/quantize_export.py` | `[SW]` | PyTorch INT8 quantization and packed C header generator |
| `sw/baremetal/rocc.h` | `[SW]` | RISC-V `.insn` custom-0 RoCC instruction wrappers and `rdcycle` helper |
| `sw/baremetal/main.c` | `[SW]` | CPU-only baseline vs. RoCC accelerator benchmark harness |
| `synth/yosys_synth.tcl` | `[HW]` | Open-source Yosys logic synthesis script (Sky130 Liberty / generic CMOS) |
| `docs/architecture.md` | `[BOTH]` | Block diagram, RoCC ISA encoding table, and memory packing layout |
| `PROJECT_PLAN.md` | `[BOTH]` | 2-person role split, 5-sprint roadmap, and HW/SW interface freeze |
| `CONTRIBUTING.md` | `[BOTH]` | GitHub Flow rules, semantic commits, and PR checklist |

- **Partner A (`[HW]`):** Develops in `hw/*` branches (`rtl/`, `synth/`).
- **Partner B (`[SW]`):** Develops in `sw/*` branches (`sw/`, `tb/`, `sim/`).

---

## 3. Open-Source Toolchain & Quickstart

### Prerequisites
- **Simulation & Lint:** `verilator`, `gtkwave`, `g++`, `make`
- **Synthesis & PPA:** `yosys` (and OpenLane / Sky130 PDK for physical design)
- **Software & Model:** `python3` + `torch`, `riscv64-unknown-elf-gcc` (or `riscv32-unknown-elf-gcc`)

### Quickstart Commands

```bash
# 1. Run strict SystemVerilog RTL lint check (matches GitHub Actions CI)
make -C sim lint

# 2. Build and run cycle-accurate Verilator testbench (generates sim/build/wave.vcd)
make -C sim sim

# 3. Inspect waveforms in GTKWave
make -C sim wave

# 4. Run open-source Yosys synthesis (generic CMOS, or set SKY130_LIB=/path/to/sky130.lib)
yosys -c synth/yosys_synth.tcl

# 5. Quantize PyTorch model to INT8 and export C header for bare-metal firmware
python3 sw/model/quantize_export.py --out sw/baremetal/model_weights.h
```

---

## 4. Roadmap

1. **Sprint 1:** Architecture bring-up, interface freeze, and initial RoCC smoke simulation.
2. **Sprint 2:** PyTorch INT8 PTQ integration and multi-tile accumulation support.
3. **Sprint 3:** Stationary weight reuse benchmarks and external memory traffic analysis.
4. **Sprint 4:** Yosys + OpenLane Sky130 PPA closure (area, $f_{\max}$, power).
5. **Sprint 5:** Final microarchitectural evaluation and IEEE research manuscript completion.
