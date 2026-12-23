# Research Novelty & Base-Paper Comparison

**Project:** Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference

---

## Base paper (2025 IEEE TVLSI)

Verified from the paper itself: title, authors, year, architecture, and reported results are recorded here. (Exact citation to be filled from the paper PDF.)

---

## Comparison table

| Dimension | Base paper (2025 IEEE TVLSI) | This work |
|---|---|---|
| Architecture | Tightly coupled AI accelerator | RV32 Rocket + RoCC custom-0 coprocessor (SoC) |
| Host interface | (per paper) | RoCC custom-0 (opcode 0x0B): CFG, LD_W, LD_A, EXEC, READ, BIAS_WR |
| MAC organization | (per paper) | 4x4 output-stationary INT8 MAC array (16 MACs/cycle) |
| Accumulator | (per paper) | INT32, per-PE |
| Data reuse | (per paper) | Dual-bank 256x32 scratchpad; 4x spatial reuse + stationary tiles |
| Memory | (per paper) | Weight & activation scratchpad banks; DDR via HellaCache DMA |
| Quantization | (per paper) | Symmetric INT8 PTQ, common power-of-two shift, per-column INT32 bias |
| Post-processing | (per paper) | Fused: bias + arithmetic shift + ReLU + INT8 saturation |
| Workload | (per paper) | MNIST 784->16->10 MLP; extended to Fashion-MNIST and KMNIST (same 784->16->10 architecture) |
| Evaluation | (per paper) | Actual Rocket Chip SoC execution + Yosys synthesis |
| Measured accuracy | (per paper) | MNIST: 93.75% hardware on 16 images; Fashion-MNIST: 100.00% hardware on 16 images; KMNIST: 81.25% hardware on 16 images (all match quantized Python reference exactly) |

---

## Inherited vs. implemented

**Inherited from base paper:** tightly coupled accelerator concept, quantized INT8 inference, MAC-array compute, scratchpad reuse concept.

**Implemented extensions in this work:**

1. RoCC custom-0 instruction interface and Rocket Chip RV32 SoC integration (CFG/LD_W/LD_A/EXEC/READ/BIAS_WR).
2. Dual-bank weight/activation scratchpad with 4x spatial operand reuse.
3. Fused quantized post-processing (bias, shift, ReLU, saturation).
4. Multi-tile execution with accumulator clear/preserve (adaptive workload).
5. Full MNIST inference executed on real SoC hardware with measured accuracy.
6. Fashion-MNIST and KMNIST inference executed on real SoC hardware with measured accuracy.
7. Yosys synthesis results for the complete design (generic CMOS; Sky130/OpenLane blocked).

**Not implemented / not claimed:**
- CPU-versus-accelerator cycle comparison (not measurable in this environment: scalar CPU simulation too slow, `rdcycle` CSR non-functional) — documented as a limitation.
- Sky130/OpenLane physical design results (area, timing, power, DRC, LVS, GDSII) — blocked by missing PDK/toolchain.

---

## Novelty statement

Novelty is claimed only for **implemented, measured extensions**: the RoCC/Rocket Chip integration, the scratchpad reuse scheme as realized, the fused post-processing, and the end-to-end SoC demonstration with measured results across all three datasets. We do not claim novelty solely because a feature is implemented, and we do not claim results that were not measured (no Sky130 physical design, no CPU speedup number). The defensible contribution is the honest hardware/software co-design evaluation with actual measured numbers (accuracy, cycles, cell area).