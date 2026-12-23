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
|   RoCC custom-0 (0x0B): CFG, LD_W, LD_A, EXEC, READ, BIAS_WR; rdcycle       |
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
| `sw/model/quantize_export.py` | `[SW]` | PyTorch INT8 quantization and packed C header generator (MNIST) |
| `sw/model/train_tinyml.py` | `[SW]` | Generic trainer for MNIST / Fashion-MNIST / KMNIST |
| `sw/model/export_tinyml_int8.py` | `[SW]` | Generic INT8 exporter for all TinyML datasets |
| `sw/model/gen_tinyml_data.py` | `[SW]` | Firmware data header generator for all datasets |
| `sw/model/gen_tb_headers.py` | `[SW]` | Testbench header generator for standalone RTL verification |
| `sw/baremetal/rocc.h` | `[SW]` | RISC-V `.insn` custom-0 RoCC instruction wrappers and `rdcycle` helper |
| `sw/baremetal/mnist_main.c` | `[SW]` | Bare-metal MNIST firmware: real RoCC execution through SoC |
| `sw/baremetal/mnist_cpu.c` | `[SW]` | Scalar CPU baseline (same quantization) |
| `sw/baremetal/accuracy_search.sh` | `[SW]` | Binary search over tohost for exact hardware correct count |
| `sw/baremetal/cycles_search.sh` | `[SW]` | Binary search over tohost for exact cycle count |
| `synth/yosys_synth.tcl` | `[HW]` | Open-source Yosys logic synthesis script (Sky130 Liberty / generic CMOS) |
| `docs/architecture.md` | `[BOTH]` | Block diagram, RoCC ISA encoding table, and memory packing layout |
| `docs/final_project_report.md` | `[BOTH]` | Comprehensive final project report |
| `docs/verification_report.md` | `[BOTH]` | Standalone + SoC + DMA verification report |
| `docs/yosys_ppa_report.md` | `[BOTH]` | Yosys synthesis + PPA report |
| `docs/research_novelty.md` | `[BOTH]` | Base-paper comparison and novelty analysis |
| `docs/ieee_paper_draft.md` | `[BOTH]` | IEEE-style research paper draft |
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

# 2. Build and run cycle-accurate Verilator testbench (MNIST, generates sim/build/wave.vcd)
make -C sim sim

# 2b. Run testbench for Fashion-MNIST (DATASET=1)
make -C sim sim-fmnist

# 2c. Run testbench for KMNIST (DATASET=2)
make -C sim sim-kmnist

# 3. Inspect waveforms in GTKWave
make -C sim wave

# 4. Run open-source Yosys synthesis (generic CMOS; set SKY130_LIB for Sky130 mapping)
yosys -c synth/yosys_synth.tcl
#   -> reports in synth/build/synth_stat.rpt

# 5. Train a TinyML MLP (MNIST / fashion-mnist / kmnist)
.venv/bin/python3 sw/model/train_tinyml.py --dataset mnist --epochs 10 --seed 42
.venv/bin/python3 sw/model/train_tinyml.py --dataset fashion-mnist --epochs 10 --seed 42
.venv/bin/python3 sw/model/train_tinyml.py --dataset kmnist --epochs 10 --seed 42

# 6. Export INT8 model + C header (all datasets)
.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset mnist
.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset fashion-mnist
.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset kmnist

# 7. Generate firmware packed test images + labels (16 official test images per dataset)
mkdir -p sw/firmware
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset mnist --test-samples 16 \
    --output sw/firmware/mnist_data.h
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset fashion-mnist --test-samples 16 \
    --output sw/firmware/fashion-mnist_data.h
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset kmnist --test-samples 16 \
    --output sw/firmware/kmnist_data.h
```

### Running full TinyML inference on the Rocket Chip SoC (Chipyard)

The Chipyard simulator is prebuilt at:
`$HOME/src/chipyard-1.15.0/sims/verilator/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config`

```bash
# Build and run any dataset via sw/baremetal/run_soc.sh:
#   DATASET: 0=MNIST, 1=Fashion-MNIST, 2=KMNIST
#   NSAMPLES: number of test images
#   THRESHOLD: tohost=1 iff correct >= THRESHOLD (0 = always pass)
cd sw/baremetal
bash run_soc.sh 0 16 0 300     # MNIST, 16 samples
bash run_soc.sh 1 16 0 300     # Fashion-MNIST, 16 samples
bash run_soc.sh 2 16 0 300     # KMNIST, 16 samples
#   exit 0 = PASS (correct >= threshold); exit 1 = fail/hang
```

Example: run MNIST with cycle count via verbose trace:
```bash
cd $HOME/src/chipyard-1.15.0/sims/verilator
./simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config \
    +permissive +verbose +loadmem=/tmp/opencode/tinyml_probe.elf \
    +permissive-off /tmp/opencode/tinyml_probe.elf </dev/null
#   "Completed after N simulation cycles" in stderr
```

### Accuracy reporting

| Dataset | Float PyTorch | Quantized Python | Hardware (SoC) | RTL Verified |
|---------|--------------|------------------|----------------|--------------|
| MNIST (16 images) | 94.93% | 95.10% (1,000-img) | 93.75% (15/16) | ✅ Bit-exact |
| Fashion-MNIST | 87.20% | 86.80% | 100.00% (16/16) | ✅ Bit-exact |
| KMNIST | 76.30% | 76.00% | 81.25% (13/16) | ✅ Bit-exact |

The firmware reports correctness through the `tohost` interface (write `1` = PASS). Because
`tohost` carries only a single clean value, the exact correct count (and hence hardware
accuracy) is recovered by a host-side binary search over `MNIST_THRESHOLD` — see
`sw/baremetal/accuracy_search.sh` (accuracy) and `sw/baremetal/cycles_search.sh` (cycle count).

---

## 4. Roadmap

1. **Sprint 1:** Architecture bring-up, interface freeze, and initial RoCC smoke simulation.
2. **Sprint 2:** PyTorch INT8 PTQ integration and multi-tile accumulation support.
3. **Sprint 3:** Stationary weight reuse benchmarks and external memory traffic analysis.
4. **Sprint 4:** Yosys + OpenLane Sky130 PPA closure (area, $f_{\max}$, power).
5. **Sprint 5:** Final microarchitectural evaluation and IEEE research manuscript completion.
