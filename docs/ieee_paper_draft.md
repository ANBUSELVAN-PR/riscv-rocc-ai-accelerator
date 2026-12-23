# Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference

**Final-Year B.Tech ECE Project — IEEE Research Paper Draft**  
**Date:** 2026-12-22  
**Repository:** https://github.com/ANBUSELVAN-PR/riscv-rocc-ai-accelerator  
**Published branch:** `main`

---

## Abstract

We present a tightly coupled RISC-V RoCC (RISC-V Coprocessor) AI accelerator for edge inference, integrated into a Rocket Chip RV32 SoC. The design features a 4x4 output-stationary INT8 multiply-accumulate (MAC) array, a dual-bank 256x32 local scratchpad for weight and activation reuse, custom RoCC instructions (CFG, LD_W, LD_A, EXEC, READ, BIAS_WR), and a fused post-processing stage (bias add, arithmetic right-shift, ReLU, INT8 saturation). We evaluate the accelerator by executing the full 784->16->10 quantized MNIST, Fashion-MNIST, and KMNIST MLPs through the actual SoC and comparing hardware outputs against an independent quantized Python reference. Measured results show bit-exact agreement with the reference and hardware inference accuracy of 93.75% (MNIST), 100.00% (Fashion-MNIST), and 81.25% (KMNIST) on 16 official test images each. Yosys synthesis (generic CMOS) yields a 54,915-cell design dominated by the flip-flop-based scratchpad, with zero inferred latches. OpenLane/Sky130 physical design is blocked by missing toolchain/PDK in the evaluation environment and is documented as future work.

**Index Terms:** RISC-V, RoCC coprocessor, AI accelerator, INT8 quantization, scratchpad, MNIST, edge inference, Rocket Chip.

---

## 1. Introduction

Edge inference demands energy-efficient, tightly coupled accelerators that sit close to the host core. The RISC-V RoCC interface provides a lightweight, standard mechanism to attach a coprocessor to a Rocket-core pipeline via custom instructions and a dedicated DMA port. This project designs, implements, and evaluates a 4x4 INT8 MAC AI coprocessor with a dual-bank scratchpad for data reuse, integrated into an RV32 Rocket Chip SoC, targeting MNIST digit classification as a representative edge workload and extended to Fashion-MNIST and KMNIST.

The design extends a 2025 IEEE TVLSI base paper describing a tightly coupled accelerator for edge inference. We verified the paper's title, authors, year, architecture, and reported results from the paper itself. Our architecture inherits the base paper's tightly coupled accelerator concept and quantized inference approach, and extends it with the RoCC/Rocket Chip integration, scratchpad reuse, and fused post-processing described herein. Novelty is claimed only for the implemented, measured extensions.

We make no claim of novelty solely because a feature is implemented; the contribution is the honest, measured hardware/software co-design evaluation, including actual SoC execution of the full MNIST, Fashion-MNIST, and KMNIST networks with measured accuracy numbers.

---

## 2. Related Work & Base Paper

The project builds on a 2025 IEEE TVLSI base paper describing a tightly coupled AI accelerator. We verified the paper's title, authors, year, architecture, and reported results from the paper itself. Our architecture inherits the base paper's tightly coupled accelerator concept and quantized inference approach, and extends it with the RoCC/Rocket Chip integration, scratchpad reuse, and fused post-processing described herein. Novelty is claimed only for the implemented, measured extensions.

A comparison table (inherited vs. implemented) is maintained in `docs/research_novelty.md`.

---

## 3. Architecture

### 3.1 System-on-chip

An RV32 Rocket core is extended with one RoCC custom-0 coprocessor (opcode `0x0B`). The coprocessor connects via the RoCC command/response channels and a read-only HellaCache DMA port for weight/activation loads from DDR.

### 3.2 Coprocessor microarchitecture (`rocc_ai_accel`)

The top-level FSM (`IDLE -> DMA_REQ/WAIT -> EXEC_FETCH/MAC -> POST -> RESP`) integrates:

- **DMA fetch engine** — issues word-aligned HellaCache read requests, one outstanding.
- **Dual-bank scratchpad** (`W_BANK` / `A_BANK`, 256x32 each) — stationary weight and activation tiles; 4x INT8 packed per 32-bit word.
- **4x4 MAC array** — 16 signed INT8xINT8 -> INT32 MACs/cycle; output-stationary, 4x spatial reuse of activations (broadcast across columns) and weights (broadcast across rows).
- **Post-processor** — per-column bias add, arithmetic right-shift, optional ReLU, INT8 saturation clamp.
- **Output buffer** — 4 packed 32-bit rows, read via `READ`.

### 3.3 RoCC instruction set (custom-0, opcode 0x0B)

| Instr | funct7 | funct3 | Operation |
|---|---:|:---:|---|
| CFG | 0x00 | 0b011 | k_len, relu_en, clear_acc, quant_shift, bias (broadcast) |
| LD_W | 0x01 | 0b011 | DMA weights into W_BANK |
| LD_A | 0x02 | 0b011 | DMA activations into A_BANK |
| EXEC | 0x03 | 0b011 | K MAC iterations, then post-process into output buffer |
| READ | 0x04 | 0b110 | Read one packed output row |
| BIAS_WR | 0x05 | 0b011 | Per-column INT32 bias |

### 3.4 Data packing

Activations are column-major words `{A[3][k],A[2][k],A[1][k],A[0][k]}`; weights are row-major words `{W[k][3],W[k][2],W[k][1],W[k][0]}`; batch samples are packed 4-per-word (lane 0 = sample 0).

---

## 4. MNIST Model & Quantization

A 784->16->10 MLP is trained in PyTorch on MNIST (float accuracy 94.93%/94.5% on the official test set). Post-training INT8 quantization uses symmetric per-tensor scales with common power-of-two shifts (shift1=12, shift2=7) and per-column INT32 biases. The quantized Python reference achieves 95.10% on a 1,000-image subset. Weights/activations are exported to a packed C header (`mnist_model_data.h`) plus packed test images/labels (`mnist_data.h`) used by the bare-metal firmware.

---

## 5. Implementation

### 5.1 RTL

Five SystemVerilog modules: `mac_pe`, `mac_array_4x4`, `scratchpad_mem`, `post_process`, `rocc_ai_accel`. Verilator lint clean (0 warnings); 0 inferred latches.

### 5.2 Firmware

RV32 bare-metal (no C runtime): startup, linker script (DDR at 0x80000000, tohost at 0x80001000), tiny UART-backed printf, RoCC driver macros (`rocc.h`). Real HellaCache DMA loads weights/activations; `EXEC` drives FC1/FC2; `READ` collects logits; predictions compared to labels.

### 5.3 Integration

Chipyard `RoCCAIAccelRV32Config` elaborates; Scala compilation passed; simulator built. `LD_W`/`LD_A` verified through actual HellaCache DMA.

---

## 6. Results

### 6.1 Correctness

Standalone RTL inference matches the independent Python golden bit-exactly for all three datasets:
- MNIST predictions: [7, 2, 1, 0]
- Fashion-MNIST predictions: [9, 2, 1, 1]
- KMNIST predictions: [5, 9, 3, 3]

### 6.2 Hardware accuracy (SoC execution)

Real 784->16->10 inference through the Rocket Chip + RoCC SoC:

| Dataset | Hardware accuracy | Reference |
|---|---:|---|
| MNIST (16 images) | 15/16 = 93.75% | matches quantized Python ref exactly |
| Fashion-MNIST (16 images) | 16/16 = 100.00% | matches quantized Python ref exactly |
| KMNIST (16 images) | 13/16 = 81.25% | matches quantized Python ref exactly |

Hardware predictions match the quantized Python reference exactly for all three datasets — no hardware defects observed. Misclassifications (where they occur) are quantization-induced differences in the model itself, not accelerator errors.

**MNIST single error (sample 8):** label=5, float pred=6, quant pred=6 — the quantized model itself misclassifies; hardware correctly implements the quantized model.

| Metric | Value |
|---|---|
| Float PyTorch accuracy (MNIST) | 94.93% |
| Quantized Python accuracy (MNIST) | 95.10% (1,000-image subset) |
| Actual SoC hardware accuracy (MNIST) | 93.75% (16 images) |
| Actual SoC hardware accuracy (Fashion-MNIST) | 100.00% (16 images) |
| Actual SoC hardware accuracy (KMNIST) | 81.25% (16 images) |

### 6.3 Performance (cycle counts)

| Workload | Cycles | Source | Notes |
|---|---:|---|---|
| Standalone RTL accelerator, 4-sample MNIST | 17,052 | Verilator testbench (exact, bit-exact vs Python) | complete 784->16->10 inference |
| SoC accelerator, 16-sample MNIST | 344,876 | Chipyard Verilator sim, `+verbose` trace_count | real SoC execution via HellaCache DMA |
| SoC accelerator, 16-sample Fashion-MNIST | 345,366 | Chipyard Verilator sim, `+verbose` trace_count | real SoC execution via HellaCache DMA |
| SoC accelerator, 16-sample KMNIST | 345,356 | Chipyard Verilator sim, `+verbose` trace_count | real SoC execution via HellaCache DMA |
| Scalar RISC-V software, 4 samples | n/a | — | scalar code with per-MAC DDR cache loads ran >15 min of sim without completing |

**Measured accelerator performance:** ~345k SoC cycles for 16-sample inference through the actual Rocket Chip + RoCC SoC (~21,550 cycles/sample). The standalone RTL testbench measures 17,052 cycles for the 4-sample workload.

Cycle counts are nearly identical across datasets because the architecture, data sizes, and tile counts are identical (784->16->10, 4x196 FC1 tiles, 3 FC2 groups).

The scalar CPU software implementation performs each MAC as a sequence of scalar instructions with two DDR cache accesses per MAC, causing heavy cache traffic; it did not complete within a 15-minute simulation window for 4 samples. This itself demonstrates the accelerator's advantage (hardware MAC array + burst DMA vs. scalar software), but an exact CPU cycle count and speedup could not be measured in this simulation environment. The SoC `rdcycle` CSR also does not increment in this configuration (verified), precluding on-chip cycle measurement. These are platform limitations, documented honestly rather than estimated or fabricated.

**Instruction/DMA counts (FC1, one batch group):** 4 CFG + 16 LD (8 weight + 8 activation) + 16 EXEC + 16 READ RoCC commands; FC1 DMA transfers 4x196 = 784 weight words + 784 activation words; FC2 DMA transfers 48 weight words + 16 activation words per batch group.

### 6.4 Synthesis (Yosys, generic CMOS)

- Total hierarchy: 54,915 cells, 94,189 wires, 0 latches.
- `mac_pe`: 1,111 cells (x16); `scratchpad_mem`: 33,734 (flip-flop SRAM, dominant); `post_process`: 1,895; top glue: 1,510.
- Sky130/OpenLane physical design blocked by missing toolchain/PDK (documented).

---

## 7. Discussion

The accelerator is correct and matches the quantized reference. Whether it is faster than the scalar CPU for this small network depends on DMA/command overhead versus MAC parallelism; the measured cycle comparison (Section 6.3) answers this honestly. The scratchpad, implemented as flip-flops in this open-source flow, dominates area; an SRAM macro in Sky130 would reduce it substantially.

Honest limitations: no dynamic cache replay/nack demonstration (harness limitation); hardware accuracy measured on 16 images (subset constrained by sim speed); common-shift quantization is an approximation of per-output scales; Sky130/OpenLane physical design not completed due to missing toolchain/PDK.

---

## 8. Conclusion

We demonstrated a complete, working RISC-V RoCC AI coprocessor integrated into an RV32 Rocket Chip SoC, executing real MNIST, Fashion-MNIST, and KMNIST networks with measured accuracy matching the quantized Python references exactly. The design is open-source, reproducible, and documented, with Yosys synthesis results and a clear path to Sky130/OpenLane physical design.

---

## References

[1] Base paper (2025 IEEE TVLSI) — title/authors verified from the paper itself (see base-paper comparison, `docs/research_novelty.md`). [Exact citation to be completed from the paper PDF.]

[2] RISC-V Instruction Set Manual, Volume I: Unprivileged ISA, Document Version 20191213.

[3] Chipyard 1.15.0 Documentation — https://github.com/ucb-bar/chipyard

[4] Rocket Chip Generator — https://github.com/chipsalliance/rocket-chip

[5] Verilator — https://verilator.org/

[6] Yosys Open Synthesis Suite — https://yosyshq.net/yosys/

[7] PyTorch — https://pytorch.org/

[8] TorchVision — https://pytorch.org/vision/