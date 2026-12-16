# Project Plan & 2-Person Execution Roadmap

**Project Title:** *Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference*

---

## 1. Two-Person Role Split

| Role | Track Tag | Primary Ownership | Core Deliverables |
| :--- | :---: | :--- | :--- |
| **Partner A** | `[HW]` | **RTL Microarchitecture & Physical Synthesis** | • `rtl/*.sv` (`mac_pe`, `mac_array_4x4`, `scratchpad_mem`, `post_process`, `rocc_ai_accel`)<br>• RoCC & DMA handshake FSM, dual-bank scratchpad reuse<br>• Yosys + OpenLane Sky130 PPA evaluation (Area, $f_{\max}$, Power) |
| **Partner B** | `[SW]` | **AI Quantization, Bare-Metal C & Verification** | • `sw/model/quantize_export.py` (PyTorch INT8 PTQ & header export)<br>• `sw/baremetal/rocc.h` & `main.c` (`rdcycle` benchmark suite)<br>• `tb/tb_rocc_ai_accel.cpp`, `sim/Makefile`, golden reference models |
| **Joint** | `[BOTH]` | **Integration & IEEE Paper** | • HW/SW interface freeze reviews & PR cross-approvals<br>• Cycle-accurate speedup & Sky130 PPA experiments<br>• IEEE conference paper figures, tables, and manuscript (`docs/`) |

---

## 2. Five-Sprint Parallel Milestone Table

| Sprint | Focus | Partner A (`[HW]`) | Partner B (`[SW]`) | Sync Checkpoint |
| :---: | :--- | :--- | :--- | :--- |
| **Sprint 1** | **Architecture & Interface Freeze** | Complete `rtl/*.sv` skeletons, RoCC port contracts, and pass `verilator --lint-only -Wall` | Implement `rocc.h` `.insn` macros, `tb_rocc_ai_accel.cpp` harness, and `sim/Makefile` | Sign off HW/SW Interface Freeze Checklist & run first `make sim` |
| **Sprint 2** | **Core Datapath & Quantization** | Refine `mac_array_4x4` pipelining, multi-tile accumulation (`clear_acc=0`), and stall safety | Build PyTorch `quantize_export.py` (symmetric INT8 PTQ + C header) & CPU baseline | Verify bit-exact parity between PyTorch quantized layer, C baseline, and RTL |
| **Sprint 3** | **Scratchpad Reuse & Workloads** | Optimize `scratchpad_mem` bank addressing, burst DMA overlap, and per-channel bias option | Implement multi-tile GEMM/Conv2D drivers in `main.c` exploiting stationary `W_BANK` reuse | Quantify external memory traffic reduction ($\%$) & speedup via `rdcycle` |
| **Sprint 4** | **PPA Synthesis & Sky130 Tapeout Flow** | Run Yosys cell stats and OpenLane Sky130 RTL-to-GDSII flow; tune critical paths | Expand Verilator corner-case regression (saturation, zero-length DMA, backpressure) | Capture Area ($\mu\text{m}^2$), $f_{\max}$ (MHz), Power (mW), and GOPs/W metrics |
| **Sprint 5** | **Evaluation & IEEE Paper Writing** | Generate microarchitecture block diagrams, die layout snapshot, and PPA ablation tables | Generate CPU-vs-RoCC cycle breakdowns, reuse ablation charts, and accuracy results | Finalize IEEE two-column manuscript & reproducibility release tag `v1.0` |

---

## 3. Hardware-Software Interface Freeze Checklist

Both partners must review and check off every item before Sprint 2 feature branches diverge:

- [x] **Opcode & `funct7` Space:** `custom-0` (`0x0B`), `CFG=0x00`, `LD_W=0x01`, `LD_A=0x02`, `EXEC=0x03`, `READ=0x04`.
- [x] **RoCC `funct3` Flags:** `{xd, xs1, xs2}` = `3'b011` (`3`) for `CFG`/`LD_W`/`LD_A`/`EXEC`; `3'b110` (`6`) for `READ`.
- [x] **Bit-Field Packing (`XLEN=32`):**
  - `CFG`: `rs1[7:0]=k_len`, `rs1[8]=relu_en`, `rs1[9]=clear_acc`, `rs2[4:0]=shift`, `rs2[31:16]=bias_i16`.
  - `LD_W`/`LD_A`: `rs1=mem_byte_addr`, `rs2[23:16]=spad_word_addr`, `rs2[15:0]=num_words`.
  - `EXEC`: `rs1[23:16]=w_spad_base`, `rs1[7:0]=a_spad_base`, `rs2[7:0]=k_len_override`.
  - `READ`: `rs1[1:0]=out_row_idx`, returns `4x INT8` packed little-endian in `rd`.
- [x] **Tensor Memory Layout:** `A[4][K]` packed column-wise per 32-bit word; `W[K][4]` packed row-wise per 32-bit word.
- [x] **Fixed-Point Post-Processing Arithmetic:** `clamp_i8(relu((acc + sign_ext(bias_i16)) >>> shift))` using arithmetic right shift and saturation to `[-128, 127]`.
- [x] **Scratchpad Timing & Stalls:** `cmd_ready` deasserts (`busy=1`) while DMA, compute, or response is active; host issues `READ` only after `EXEC` retires or via RoCC in-order commit.
- [ ] **Golden Regression Vectors:** Add quantized `EdgeTinyBlock` weights exported by `quantize_export.py` directly into Verilator regression suite (Sprint 2).
