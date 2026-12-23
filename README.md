# RISC-V RoCC INT8 AI Coprocessor with Scratchpad Data Reuse

> **Final-Year Engineering Project**  
> **Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference**  
> **Repository:** https://github.com/ANBUSELVAN-PR/riscv-rocc-ai-accelerator  
> **Maintained on:** `main`

A complete, open-source hardware/software co-design of a tightly coupled **RISC-V RoCC (RISC-V Coprocessor)** AI accelerator integrated into an RV32 **Rocket Chip SoC**. The accelerator executes quantized **INT8 TinyML inference** through the actual SoC pipeline using custom RoCC instructions and HellaCache DMA, with measured results on MNIST, Fashion-MNIST, and KMNIST.

---

## Problem and Solution

Edge inference requires AI computation that is **low-latency, energy-efficient, area-constrained, and programmable** — without the high latency of a discrete accelerator on an external bus, and without the slowness of a software-only CPU baseline.

This project addresses those constraints by integrating an **INT8 AI coprocessor directly into the Rocket core pipeline** as a **RoCC custom-0 coprocessor** (opcode `0x0B`). The host core issues six custom instructions (`CFG`, `LD_W`, `LD_A`, `EXEC`, `READ`, `BIAS_WR`) over the RoCC command channel, while a read-only **HellaCache DMA** engine streams weights and activations from DDR into a local **dual-bank scratchpad**. A **4×4 output-stationary INT8 MAC array** performs 16 multiply-accumulates per cycle with 4× spatial operand reuse, followed by a **fused post-processing stage** (bias add, arithmetic right-shift, ReLU, INT8 saturation).

Three TinyML workloads — MNIST, Fashion-MNIST, and KMNIST (each a 784→16→10 MLP) — are executed end-to-end through the real SoC, with hardware accuracy verified against the quantized Python reference.

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph Host["RV32 Rocket Core (Host)"]
        H1[Scalar ALU + Register File]
        H2[RoCC custom-0 decode<br/>opcode 0x0B]
    end

    subgraph Accel["RoCC AI Coprocessor<br/>(rocc_ai_accel)"]
        direction TB
        FSM[Master Control FSM<br/>IDLE → DMA → EXEC → POST → RESP]
        CFG[Configuration Registers<br/>k_len, relu_en, clear_acc,<br/>shift, per-column bias]
        DMA[DMA Fetch Engine<br/>HellaCache read-only,<br/>one outstanding request]
        SPAD[Dual-Bank Scratchpad<br/>W_BANK 256×32 | A_BANK 256×32<br/>4× INT8 packed per 32-bit word]
        MAC[4×4 INT8 MAC Array<br/>16 signed MACs/cycle<br/>output-stationary, 4× reuse]
        PP[Fused Post-Processor<br/>bias add → arithmetic shift →<br/>ReLU → INT8 saturation]
        OB[Output Buffer<br/>4 × 32-bit packed rows]
    end

    subgraph Mem["Memory System"]
        DDR[(DDR<br/>0x8000_0000)]
        TOHOST[(tohost<br/>0x8000_1000)]
    end

    H1 -.->|cmd_valid / cmd_ready| FSM
    H2 -.->|funct7 / funct3 / rs1 / rs2| FSM
    FSM <-->|resp_valid / resp_ready| H1
    FSM --- CFG
    FSM --- DMA
    DMA -.-|mem_req / mem_resp| DDR
    FSM --- SPAD
    SPAD --- MAC
    MAC --- PP
    PP --- OB
    OB ---|READ → resp_data| H1
    H1 -.->|tohost = 1 → PASS| TOHOST

    style Host fill:#e1f5e1,stroke:#2e7d32
    style Accel fill:#fff3e0,stroke:#ef6c00
    style Mem fill:#e3f2fd,stroke:#1565c0
```

---

## Hardware Specifications

| Parameter | Value |
|-----------|-------|
| Host core | RV32 Rocket core (Chipyard 1.15.0) |
| Coprocessor interface | RoCC custom-0, opcode `0x0B` |
| MAC array | 4×4 output-stationary INT8 MAC (16 PEs) |
| MAC precision | Signed INT8×INT8 → INT32 accumulate |
| Throughput | 16 MACs/cycle; 4× spatial reuse of activations and weights |
| Scratchpad | Dual-bank 256×32 SRAM (W_BANK + A_BANK) |
| Data packing | 4× INT8 per 32-bit word, little-endian |
| Custom instructions | 6: CFG, LD_W, LD_A, EXEC, READ, BIAS_WR |
| Post-processing | Per-column INT32 bias, arithmetic right-shift, ReLU, INT8 clamp |
| Output buffer | 4 × 32-bit packed rows, one `READ` per row |
| DMA | Read-only HellaCache, word-aligned, one outstanding request |
| RTL language | SystemVerilog (5 modules) |
| Simulation | Verilator (cycle-accurate) + GTKWave |
| Synthesis | Yosys (generic CMOS); Sky130/OpenLane blocked by missing PDK/toolchain |

---

## RoCC Instruction Interface

All instructions use the R-type `custom-0` opcode (`0x0B`), with `funct3 = {xd, xs1, xs2}` selecting the register operand class.

| Mnemonic | funct7 | funct3 | rs1 payload | rs2 payload | rd | Operation |
|----------|--------|--------|-------------|-------------|----|-----------|
| **CFG** | `0x00` | `3'b011` | `[7:0]` k_len, `[8]` relu_en, `[9]` clear_acc | `[4:0]` quant_shift, `[31:16]` bias (broadcast) | `x0` | Configure tile depth, ReLU, clear mode, shift, broadcast bias |
| **LD_W** | `0x01` | `3'b011` | mem_addr (word-aligned byte address) | `[23:16]` spad_addr, `[15:0]` num_words | `x0` | DMA weight words into W_BANK |
| **LD_A** | `0x02` | `3'b011` | mem_addr (word-aligned byte address) | `[23:16]` spad_addr, `[15:0]` num_words | `x0` | DMA activation words into A_BANK |
| **EXEC** | `0x03` | `3'b011` | `[23:16]` w_spad_base, `[7:0]` a_spad_base | `[7:0]` k_len override (`0` = CFG.k_len) | `x0` | K MAC iterations + post-process into output buffer |
| **READ** | `0x04` | `3'b110` | `[1:0]` out_row_idx | `x0` | `C[row][3:0]` | Return one packed output row via `resp_data` |
| **BIAS_WR** | `0x05` | `3'b011` | `[1:0]` output_col | `[31:0]` signed INT32 bias | `x0` | Per-column bias (reused across all output rows) |

`CFG.bias_i16` is sign-extended and broadcast to all four column bias registers; a later `BIAS_WR` updates only the selected column. `num_words == 0` is a safe 1-cycle no-op. Malformed `funct3` values are rejected and the accelerator stays in `IDLE`.

---

## Scratchpad Data Reuse and 4×4 INT8 MAC Array

### MAC array

The `mac_array_4x4` contains 16 `mac_pe` processing elements in an **output-stationary** grid. Each PE holds a partial sum for one output element:

- **Activation reuse (4×):** Each activation byte is broadcast across all 4 columns of its PE row.
- **Weight reuse (4×):** Each weight byte is broadcast across all 4 rows of its PE column.
- **Result:** 16 MACs per cycle from only 8 INT8 operand reads per cycle (two 32-bit words).

Parameters: `DATA_W = 8`, `ACC_W = 32`, `ROWS = 4`, `COLS = 4`.

### Dual-bank scratchpad

Two independent 256×32 banks:

- **W_BANK** — stationary weights reused across activation tiles.
- **A_BANK** — stationary activations reused across weight groups.

Weights resident in W_BANK persist across consecutive `LD_A` + `EXEC` cycles, eliminating redundant off-chip weight traffic for batched inference and multi-tile feature maps.

### Data packing

| Tensor | Layout | Word packing |
|--------|--------|--------------|
| Activations $A_{4\times K}$ | Column-major | `{ A[3][k], A[2][k], A[1][k], A[0][k] }` |
| Weights $W_{K\times 4}$ | Row-major | `{ W[k][3], W[k][2], W[k][1], W[k][0] }` |
| Outputs $C_{4\times 4}$ | Row-major | `READ(r)` returns `{ C[r][3], C[r][2], C[r][1], C[r][0] }` |

### Fused post-processing

Per lane, in a single combinational stage:

```
q = clamp( ReLU( (acc + bias) >> shift ), -128, 127 )   [hidden layer, ReLU enabled]
q = clamp(        (acc + bias) >> shift,      -128, 127 )   [output layer, ReLU disabled]
```

A 33-bit intermediate prevents accumulator overflow. Bias is applied exactly once before the final tile in multi-tile workloads, avoiding redundant bias additions.

---

## System Architecture and Rocket Chip Integration

```mermaid
flowchart LR
    subgraph SoC["Rocket Chip SoC (Chipyard 1.15.0)"]
        direction TB
        Core[RV32 Rocket Core]
        RoCC[RoCC custom-0<br/>opcode 0x0B]
        Hella[HellaCache<br/>DMA port]
        DDR[DDR memory<br/>0x8000_0000]
    end

    subgraph SW["Bare-metal firmware<br/>(sw/baremetal/)"]
        FW[tinyml_main.c<br/>rocc.h · crt0.S · linker.ld<br/>printf.c · uart.h]
    end

    subgraph Model["INT8 model exports<br/>(sw/model/exports/)"]
        MD[mnist_model_data.h<br/>fashion-mnist_model_data.h<br/>kmnist_model_data.h]
    end

    Core <-->|command / response| RoCC
    RoCC --- Hella
    Hella -.- DDR
    FW --> RoCC
    FW --> MD
    FW -.->|tohost = 1 → PASS| DDR
```

The accelerator is instantiated as a `LazyRoCC` module on `OpcodeSet.custom0` in the `RoCCAIAccelRV32Config` configuration, composed with `RV32RocketConfig`. Elaboration constraints: `XLEN == 32`, 32-bit address/data, 4-byte data. Bare-metal firmware (no C runtime) enters at `0x80000000` and signals completion by writing `1` to `tohost` at `0x80001000`.

---

## TinyML Model Architecture

All three datasets use the same **784 → 16 → 10 MLP**:

| Layer | Operation | Input | Output |
|-------|-----------|-------|--------|
| `fc1` | Linear + ReLU | 784 (28×28 image) | 16 hidden |
| `fc2` | Linear | 16 hidden | 10 logits |

- **Training:** PyTorch, Adam (lr=1e-3), CrossEntropyLoss, 10 epochs, batch 128, seed 42.
- **Quantization:** Symmetric per-tensor post-training INT8 quantization with common power-of-two shifts and per-column INT32 biases.
- **Exports:** Weights, activations, biases, and quantization parameters packed into C headers for firmware and testbench use.

| Dataset | Float PyTorch | Quantized Python |
|---------|--------------|------------------|
| MNIST | 94.93% | 95.10% (1,000-img subset) |
| Fashion-MNIST | 87.20% | 86.80% |
| KMNIST | 76.30% | 76.00% |

Hardware predictions match the quantized Python reference **exactly** for all three datasets — no hardware defects observed. Where misclassifications occur, they are quantization-induced model differences, not accelerator errors.

---

## Three-Dataset Evaluation Results

Hardware accuracy measured on **16 official test images per dataset**, executed through the actual Rocket Chip + RoCC SoC via HellaCache DMA:

| Dataset | Float PyTorch | Quantized Python | Hardware (SoC) | Correct | RTL Verified |
|---------|--------------|------------------|----------------|---------|--------------|
| MNIST | 94.93% | 95.10% | **93.75%** | 15/16 | ✅ Bit-exact |
| Fashion-MNIST | 87.20% | 86.80% | **100.00%** | 16/16 | ✅ Bit-exact |
| KMNIST | 76.30% | 76.00% | **81.25%** | 13/16 | ✅ Bit-exact |

**MNIST single error (sample 8):** label = 5, float prediction = 6, quantized prediction = 6. The quantized model itself misclassifies this sample; the hardware correctly implements the quantized model — not an RTL defect.

---

## Standalone RTL Verification

All verification runs with Verilator, cycle-accurate, bit-exact against an independent Python golden reference:

| Check | Command | Result |
|-------|---------|--------|
| Strict lint (`-Wall`) | `make -C sim lint` | **PASS** (0 warnings, 0 errors) |
| MNIST regression (DATASET=0) | `make -C sim sim` | **PASS**, 17,052 cycles |
| Fashion-MNIST (DATASET=1) | `make -C sim sim-fmnist` | **PASS**, 17,052 cycles |
| KMNIST (DATASET=2) | `make -C sim sim-kmnist` | **PASS**, 17,052 cycles |

**12 tests** cover: 4×4 MAC + ReLU, scratchpad weight reuse, `BIAS_WR` isolated column, `BIAS_WR` signed INT32, `BIAS_WR` reset, K=12 multi-tile accumulation, full MNIST 784→16→10 inference (64 hidden + 40 logits), isolated FC2 regression, invalid `funct3` rejection, `num_words == 0` no-op, INT8 saturation boundaries, DMA/resp backpressure, and `clear_acc` accumulation. All 64 FC1 hidden elements and 40 FC2 logits match bit-exact for all three datasets.

Identical cycle counts across datasets reflect identical architecture, data sizes, and tile counts (784→16→10, four 196-word FC1 tiles, three FC2 groups).

---

## Rocket SoC Execution Results

Full inference executed through the real Rocket Chip + RoCC SoC (Chipyard Verilator simulator, `+verbose` trace_count, 16 samples each):

| Dataset | SoC Cycles | Cycles/Sample | Hardware Accuracy |
|---------|-----------|---------------|-------------------|
| MNIST | 344,876 | ~21,555 | 93.75% (15/16) |
| Fashion-MNIST | 345,366 | ~21,585 | 100.00% (16/16) |
| KMNIST | 345,356 | ~21,585 | 81.25% (13/16) |

Cycle counts are nearly identical across datasets because the architecture, data sizes, and tile counts are the same. An exact CPU-versus-accelerator speedup could not be measured in this environment (the scalar CPU baseline with per-MAC DDR cache loads did not complete within a 15-minute simulation window, and the SoC `rdcycle` CSR does not increment in this configuration); these are documented platform limitations.

---

## Yosys Synthesis Results

| Metric | Value |
|--------|-------|
| Total hierarchy cells | 54,915 |
| Total wires | 94,189 (114,935 wire bits) |
| Inferred latches | **0** |
| `mac_pe` (×16) | 1,111 cells each |
| `scratchpad_mem` (dual-bank 256×32) | 33,734 cells (flip-flop mapped) |
| `post_process` (4-lane fused) | 1,895 cells |
| Top glue logic (`rocc_ai_accel`) | ~1,510 cells |

**Important distinction:** 54,915 is a **generic Yosys CMOS synthesis cell count**, not a Sky130 standard-cell area result. The scratchpad is mapped to flip-flops because no SRAM macro blackbox is provided; this accounts for ~30% of cell count. Sky130/OpenLane physical design (placement, CTS, routing, timing/DRC/power signoff, DRC/LVS, GDSII) was **not performed** — the OpenLane executable and Sky130 PDK/Liberty are unavailable in this environment (`SKY130_LIB` and `PDK_ROOT` unset). Generic synthesis is not equivalent to physical design; area, timing, power, DRC, LVS, and GDSII results are not available and are documented as future work.

---

## Repository Directory Structure

```
riscv-rocc-ai-accelerator/
├── README.md
├── CONTRIBUTING.md
├── PROJECT_PLAN.md
├── .github/
│   ├── ISSUE_TEMPLATE/task.md
│   └── workflows/
│       └── rtl_lint.yml
├── rtl/                     # SystemVerilog RTL (5 modules)
│   ├── mac_pe.sv
│   ├── mac_array_4x4.sv
│   ├── scratchpad_mem.sv
│   ├── post_process.sv
│   └── rocc_ai_accel.sv
├── tb/                      # Verilator C++ testbench + dataset headers
│   ├── tb_rocc_ai_accel.cpp
│   ├── mnist_model_data.h / mnist_four_inputs.h
│   ├── fashion_mnist_model_data.h / fashion_mnist_four_inputs.h
│   └── kmnist_model_data.h / kmnist_four_inputs.h
├── sim/                     # Verilator build & test targets
│   ├── Makefile             # lint, sim, sim-fmnist, sim-kmnist, wave
│   └── build/               # build artifacts (git-ignored)
├── sw/
│   ├── baremetal/           # RV32 bare-metal runtime + firmware
│   │   ├── crt0.S, linker.ld, uart.h, printf.c, rocc.h
│   │   ├── mnist_main.c, mnist_cpu.c, tinyml_main.c
│   │   ├── run_soc.sh, accuracy_search.sh, cycles_search.sh
│   │   └── main.c
│   ├── firmware/            # Packed firmware data headers (images + labels)
│   │   ├── mnist_data.h
│   │   ├── fashion-mnist_data.h
│   │   └── kmnist_data.h
│   └── model/               # Training, quantization, export, header generation
│       ├── train_tinyml.py, train_mnist_mlp.py
│       ├── export_tinyml_int8.py, export_mnist_int8.py
│       ├── quantize_export.py, gen_tinyml_data.py
│       ├── gen_firmware_data.py, gen_tb_headers.py
│       ├── requirements.txt
│       ├── checkpoints/     # trained model checkpoints + JSON manifests
│       └── exports/         # INT8 exports (JSON + C headers per dataset)
├── synth/                   # Yosys synthesis
│   └── yosys_synth.tcl
└── docs/                    # Documentation
    ├── architecture.md
    ├── final_project_report.md
    ├── verification_report.md
    ├── yosys_ppa_report.md
    ├── research_novelty.md
    ├── ieee_paper_draft.md
    ├── progress_and_verification.md
    └── sprint1_hw_audit.md
```

Build artifacts (`obj_dir/`, `sim/build/`, `*.vcd`, `*.elf`, `__pycache__/`, `.venv/`) and datasets (`data/`) are excluded from Git per `.gitignore`. Necessary model JSON manifests and firmware headers are tracked.

---

## Installation and Reproducible Commands

### Prerequisites

- **Simulation & lint:** `verilator`, `g++`, `make` (GTKWave for waveforms)
- **Synthesis:** `yosys` (OpenLane/Sky130 PDK for physical design — not available in this environment)
- **Software & model:** `python3`, `torch`, `riscv64-unknown-elf-gcc` (or `riscv32-unknown-elf-gcc`)

### Standalone RTL verification (recommended first step)

```bash
# 1. Strict SystemVerilog lint (matches GitHub Actions CI)
make -C sim lint

# 2. MNIST regression (DATASET=0, default)
make -C sim sim

# 2b. Fashion-MNIST (DATASET=1)
make -C sim sim-fmnist

# 2c. KMNIST (DATASET=2)
make -C sim sim-kmnist

# 3. Inspect waveforms
make -C sim wave
```

### Train and export INT8 models (all datasets)

```bash
.venv/bin/python3 sw/model/train_tinyml.py --dataset mnist --epochs 10 --seed 42
.venv/bin/python3 sw/model/train_tinyml.py --dataset fashion-mnist --epochs 10 --seed 42
.venv/bin/python3 sw/model/train_tinyml.py --dataset kmnist --epochs 10 --seed 42

.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset mnist
.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset fashion-mnist
.venv/bin/python3 sw/model/export_tinyml_int8.py --dataset kmnist
```

### Generate firmware data headers (16 test images per dataset)

```bash
mkdir -p sw/firmware
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset mnist --test-samples 16 \
    --output sw/firmware/mnist_data.h
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset fashion-mnist --test-samples 16 \
    --output sw/firmware/fashion-mnist_data.h
.venv/bin/python3 sw/model/gen_tinyml_data.py --dataset kmnist --test-samples 16 \
    --output sw/firmware/kmnist_data.h
```

### Run inference on the Rocket Chip SoC (Chipyard)

The Chipyard simulator is prebuilt at:
`$HOME/src/chipyard-1.15.0/sims/verilator/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config`

```bash
cd sw/baremetal
bash run_soc.sh 0 16 0 300     # MNIST, 16 samples
bash run_soc.sh 1 16 0 300     # Fashion-MNIST, 16 samples
bash run_soc.sh 2 16 0 300     # KMNIST, 16 samples
#   exit 0 = PASS (correct >= threshold); exit 1 = fail/hang
```

Example verbose MNIST run:
```bash
cd $HOME/src/chipyard-1.15.0/sims/verilator
./simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config \
    +permissive +verbose +loadmem=/tmp/opencode/tinyml_probe.elf \
    +permissive-off /tmp/opencode/tinyml_probe.elf </dev/null
#   "Completed after N simulation cycles" in stderr
```

### Yosys synthesis

```bash
yosys -c synth/yosys_synth.tcl
#   -> reports in synth/build/synth_stat.rpt (generic CMOS)
```

---

## Links to Detailed Project Documents

| Document | Description |
|----------|-------------|
| [`docs/architecture.md`](docs/architecture.md) | Block diagram, RoCC ISA encoding table, memory packing layout |
| [`docs/final_project_report.md`](docs/final_project_report.md) | Comprehensive final-year project report |
| [`docs/verification_report.md`](docs/verification_report.md) | Standalone RTL + SoC + DMA verification report |
| [`docs/yosys_ppa_report.md`](docs/yosys_ppa_report.md) | Yosys synthesis + PPA report (generic CMOS; Sky130/OpenLane status) |
| [`docs/research_novelty.md`](docs/research_novelty.md) | Base-paper comparison and novelty analysis |
| [`docs/ieee_paper_draft.md`](docs/ieee_paper_draft.md) | IEEE-style research paper draft |
| [`docs/progress_and_verification.md`](docs/progress_and_verification.md) | Project progress and verification log |
| [`docs/sprint1_hw_audit.md`](docs/sprint1_hw_audit.md) | Sprint 1 hardware audit & interface freeze |
| [`PROJECT_PLAN.md`](PROJECT_PLAN.md) | Role split, sprint roadmap, HW/SW interface freeze |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | GitHub Flow rules, semantic commits, PR checklist |

---

## Limitations and Future Improvements

### Limitations (documented honestly)

1. **Sky130/OpenLane physical design:** Not performed — OpenLane executable and Sky130 PDK/Liberty unavailable. Yosys generic CMOS synthesis only; no area/timing/power/D/LVS/GDSII results.
2. **CPU-versus-accelerator speedup:** Not measurable — scalar CPU baseline too slow (>15 min sim for 4 samples); `rdcycle` CSR non-functional in this simulator configuration.
3. **Hardware accuracy dataset size:** 16 images per dataset (SoC simulation time constraints).
4. **Dynamic cache replay/nack injection:** Not demonstrable with the pinned Chipyard `SimpleHellaCacheIF` harness (no safe nack/exception injection point); a harness limitation, not an RTL defect.
5. **Common-shift quantization:** Approximation of per-output scales; may not exactly reproduce float results.

### Future work

1. Complete Sky130/OpenLane physical design (area, timing, power, DRC, LVS, GDSII).
2. Measure CPU-versus-accelerator cycle comparison with a working `rdcycle`.
3. Extend hardware accuracy to a larger MNIST subset (e.g., 1,000 images).
4. Run Fashion-MNIST and KMNIST cycle-accurate SoC timing at larger sample counts.
5. Add dynamic cache replay/nack verification.
6. Explore per-output-scale quantization (requires RTL changes).
7. Integrate an SRAM macro for the scratchpad to reduce flip-flop area.

---

## Research Contributions and Novelty

Novelty is claimed only for **implemented, measured extensions** — not for features that exist in prior work:

1. **RoCC custom-0 instruction interface and Rocket Chip RV32 SoC integration** — six instructions (`CFG`, `LD_W`, `LD_A`, `EXEC`, `READ`, `BIAS_WR`) over the RoCC command channel with HellaCache DMA.
2. **Dual-bank scratchpad with 4× spatial operand reuse** — stationary weights/activations eliminating redundant off-chip traffic.
3. **Fused quantized post-processing** — bias add, arithmetic shift, ReLU, INT8 saturation in a single stage.
4. **Multi-tile execution with accumulator clear/preserve** — bias applied exactly once before the final tile.
5. **End-to-end SoC demonstration with measured accuracy** — MNIST 93.75%, Fashion-MNIST 100.00%, KMNIST 81.25% on 16 images each, all bit-exact against the quantized Python reference.
6. **Yosys synthesis results** — 54,915 generic CMOS cells, zero inferred latches.

Not claimed as novelty: features inherited from prior work, unmeasured performance improvements, or Sky130 physical design results (not performed).

---

## Conclusion

This repository demonstrates a complete, working, open-source RISC-V RoCC AI coprocessor integrated into an RV32 Rocket Chip SoC, executing real TinyML networks with measured hardware accuracy, all matching the quantized Python references exactly. The design is reproducible, documented, and includes RTL, testbenches, bare-metal firmware, model training/export scripts, synthesis results, and research documentation — with a clear, honest path to Sky130/OpenLane physical design.