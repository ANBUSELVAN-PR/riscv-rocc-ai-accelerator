# Sprint 1 Hardware Audit & Interface Freeze Report

**Project:** *Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference*  
**Role:** Partner A (`[HW]` Lead)  
**Branch:** `hw/sprint1-rtl-bringup` (branched from `main` at `e4496d2`)  
**Date:** 2026-12-17

---

## 1. Environment Information

| Component | Observed Status / Version |
| :--- | :--- |
| **Git Branch / Tree** | `hw/sprint1-rtl-bringup` (up to date with `origin/main` at `e4496d2`) |
| **Verilator** | `Verilator 5.020 2024-01-01 rev (Debian 5.020-1)` |
| **GTKWave** | `GTKWave Analyzer v3.3.116 (w)1999-2023 BSI` (installed; GUI not launched) |
| **Yosys** | `Yosys 0.33 (git sha1 2584903a060)` |
| **OpenLane** | `NOT AVAILABLE` (`openlane` and `docker` binaries not present) |
| **Sky130 PDK / Liberty** | `NOT AVAILABLE` (`SKY130_LIB` and `PDK_ROOT` unset; `/usr/share/pdk` and `~/.volare` absent) |

---

## 2. RTL Module Audit (Source Inspection + Synthesis/Lint Verification)

All five RTL modules under `rtl/` were audited against the 15 architectural and coding criteria:

### 2.1 `rtl/mac_pe.sv`
- **Ports & Parameters:** `DATA_W=8`, `ACC_W=32`; clean `clk`, `rst_n`, `clr_i`, `en_i`, signed `act_i`, signed `weight_i`, signed `acc_o`.
- **Arithmetic:** `prod = act_i * weight_i` (`signed [15:0]`) covers `[-128, 127] x [-128, 127] = [-16256, +16384]` without overflow; `prod_ext` sign-extends bit `15` to 32 bits.
- **Control & Reset:** Async active-low `negedge rst_n` clears `acc_o <= '0`. Synchronous `clr_i` takes priority over `en_i`.
- **Synthesizability / Lint:** `always_ff` only, zero inferred latches, zero width mismatches, zero unused signals.

### 2.2 `rtl/mac_array_4x4.sv`
- **Ports & Parameters:** `ROWS=4`, `COLS=4`, `DATA_W=8`, `ACC_W=32`.
- **Packing & Reuse:** `act_vec_i[r*8 +: 8]` broadcasts row `r` across all 4 columns; `weight_vec_i[c*8 +: 8]` broadcasts column `c` across all 4 rows. `acc_matrix_o[((r*4)+c)*32 +: 32]` packs outputs row-major.
- **Valid Flag & Reset:** `valid_o` is a registered 1-cycle delayed `en_i`, cleared on `!rst_n` or `clr_i`.
- **Synthesizability / Lint:** Parameterized 2D `generate` grid of 16 `mac_pe` instances; zero latches or width warnings.

### 2.3 `rtl/scratchpad_mem.sv`
- **Ports & Parameters:** `DEPTH=256`, `WORD_W=32`, `ADDR_W=$clog2(DEPTH)=8`.
- **Dual-Bank Structure:** Independent `w_mem[0:255]` (`W_BANK`) and `a_mem[0:255]` (`A_BANK`) with synchronous writes and 1-cycle registered reads (`w_rdata_o`, `a_rdata_o` reset on `!rst_n`).
- **Bounds & Timing:** `ADDR_W=8` exactly indexes `0..255` for `DEPTH=256`. Simultaneous read/write on the same bank does not occur under `rocc_ai_accel` FSM scheduling (`ST_DMA_WAIT` vs. `ST_EXEC_FETCH`/`ST_EXEC_MAC`).
- **Synthesis Note:** Without SRAM macro blackboxing, generic Yosys synthesis expands both banks into `16,384` `$_DFFE_PP_` flip-flops; Sprint 4 OpenLane integration should map these banks to Sky130 OpenRAM macros.

### 2.4 `rtl/post_process.sv`
- **Ports & Parameters:** `LANES=4`, `ACC_W=32`, `OUT_W=8`.
- **Bias & Sign Extension:** Updated line 42 to wrap operands with explicit `$signed({lane_acc[ACC_W-1], lane_acc}) + $signed({bias_i[ACC_W-1], bias_i})` in 33 bits, preventing 32-bit wraparound overflow.
- **Shift, ReLU & Clamping:** `sum_biased >>> shift_i` performs signed arithmetic right shift; `relu_en_i && shifted[ACC_W]` clamps negative values to `0`; `always_comb` saturates to `[MIN_INT8 (-128), MAX_INT8 (+127)]` across all branches with zero inferred latches.
- **Output Packing:** Packs 4× INT8 little-endian into `quant_vec_o[31:0]` with 1-cycle registered latency (`valid_o <= valid_i`).

### 2.5 `rtl/rocc_ai_accel.sv`
- **Parameters & Ports:** `XLEN=32`, `SPAD_DEPTH=256`, `ARRAY_N=4`, `DATA_W=8`, `ACC_W=32`; preserves all frozen RoCC, DMA, and status ports (`cmd_*`, `resp_*`, `mem_*`, `busy`, `irq`).
- **Instruction Decoding Fix:** Added `FUNCT3_XS1_XS2 = 3'b011` (`CFG`/`LD_W`/`LD_A`/`EXEC`) and `FUNCT3_XD_XS1 = 3'b110` (`READ`) enforcement in both `always_comb` and `always_ff` under `ST_IDLE`, removing `cmd_funct3` from `_unused_ok`.
- **FSM & Handshakes:** Implements all 8 required states (`ST_IDLE`, `ST_DMA_REQ`, `ST_DMA_WAIT`, `ST_EXEC_FETCH`, `ST_EXEC_MAC`, `ST_POST_FEED`, `ST_POST_DRAIN`, `ST_RESP`) with `cmd_ready = (state_q == ST_IDLE)`, `busy = (state_q != ST_IDLE)`, and `resp_valid = (state_q == ST_RESP)`.
- **Reset & Latches:** All control, DMA, config, response registers, and `out_buf_q[0:3]` reset cleanly on `!rst_n`. Yosys `PROC_DLATCH` confirmed **0 inferred latches**.
- **Unused Signals:** `_unused_ok` cleanly sinks `cmd_rs1_idx`, `cmd_rs2_idx`, and `mac_valid_unused` (unused because the controller FSM deterministically tracks MAC cycles and reads register values directly via `cmd_rs1_data`/`cmd_rs2_data`).

---

## 3. Interface Freeze Verification Checklist

> **Methodology Distinction:** Entries distinguish **Source Inspection** vs. **Dynamic Verilator Simulation** (`make -C sim sim`).

| Contract Item | Status | Evidence & Scope |
| :--- | :---: | :--- |
| Parameters (`XLEN=32`, `SPAD_DEPTH=256`, `ARRAY_N=4`, `DATA_W=8`, `ACC_W=32`) | **PASS** | Source inspection (`rtl/rocc_ai_accel.sv:12-16`) & Verilator build |
| `custom-0` opcode (`7'b0001011` / `0x0B`) runtime decode | **NOT VERIFIED** | `rocc_ai_accel.sv` has no `cmd_opcode` input port; opcode filtering is an upstream host-core contract (`docs/architecture.md`) |
| `funct7` runtime decode (`0x00..0x04`) | **PASS** | Source inspection (`rtl/rocc_ai_accel.sv:55-59`, `220-245`) & simulation (`CFG`, `LD_W`, `LD_A`, `EXEC`, `READ`) |
| `funct3` runtime decode (`3` for `CFG/LD_W/LD_A/EXEC`, `6` for `READ`) — valid path | **PASS** | Fixed in `rtl/rocc_ai_accel.sv`; verified in source & positive simulation (`0x3`, `0x6`) |
| `funct3` rejection of malformed `funct3` values | **NOT VERIFIED** | Enforced in RTL source (`rtl/rocc_ai_accel.sv:225-245`), but `tb_rocc_ai_accel.cpp` only drives valid `funct3` values |
| `CFG` register packing (`k_len`, `relu_en`, `clear_acc`, `shift`, `bias_i16` sext) | **PASS** | Verified in source & simulation for `k_len=4`, `relu_en=0/1`, `clear_acc=1`, `shift=1/2`, `bias=4/-2` |
| `CFG` edge cases (`k_len==0` clamp to `1`; `clear_acc==0` multi-tile accum) | **NOT VERIFIED** | Present in RTL source (`rtl/rocc_ai_accel.sv:351`, `372`), not dynamically exercised by `tb_rocc_ai_accel.cpp` |
| `LD_W` / `LD_A` packing (`rs1=addr`, `rs2[23:16]=spad`, `rs2[15:0]=words`) | **PASS** | Verified in source & simulation (`Test 1` & `Test 2`) |
| `LD_W` / `LD_A` `num_words == 0` safe no-op | **NOT VERIFIED** | Present in RTL source (`rtl/rocc_ai_accel.sv:230`), not dynamically exercised by `tb_rocc_ai_accel.cpp` |
| `EXEC` packing (`w_spad_base`, `a_spad_base`, `k_len` override) | **PASS** | Verified in source & simulation (`w_base=0`, `a_base=0/4`, `k_len=4`); `k_len_override==0` fallback verified in source only |
| `READ` packing (`rs1[1:0]=row`, little-endian 4×INT8 in `rd`) | **PASS** | Verified in source & simulation across rows `0..3` in both tests |
| Tensor layout (`A[4][K]` col-major, `W[K][4]` row-major, `C[4][4]` row-major) | **PASS** | Bit-exact match across 32 output elements in simulation |
| Post-processing (`clamp_i8(relu((acc + sext(bias)) >>> shift))`) | **PASS** (nominal) / **NOT VERIFIED** (saturation bounds) | Arithmetic shift, negative values, and ReLU verified in `Test 1`/`Test 2`; `+127`/`-128` clamping limits verified in source (`rtl/post_process.sv:27-54`), not hit in current test vectors |
| Required 8 FSM states & `cmd_ready`/`busy`/`resp_valid` handshakes | **PASS** (nominal) / **NOT VERIFIED** (backpressure) | Nominal transitions verified in simulation; stalled `mem_req_ready=0` / `resp_ready=0` backpressure verified in source only |

---

## 4. Verilator Lint Output Summary

- **Strict Top-Module Lint:**
  ```bash
  verilator --lint-only -Wall --top-module rocc_ai_accel rtl/*.sv
  ```
  **Result:** Exit code `0`, `0` warnings, `0` errors.
- **CI Workflow Lint (`.github/workflows/rtl_lint.yml`):**
  ```bash
  verilator --lint-only -Wall rtl/*.sv
  ```
  **Result:** Exit code `0`, `0` warnings, `0` errors.
- **CI Assessment:** `.github/workflows/rtl_lint.yml` currently passes without `--top-module rocc_ai_accel` because `rocc_ai_accel` instantiates all other `rtl/*.sv` modules into a single root hierarchy. No CI change was required in Sprint 1 (adding `--top-module rocc_ai_accel` is recommended only if standalone auxiliary `.sv` modules are later added to `rtl/`).

---

## 5. Simulation Integration Status

- **Command:** `make -C sim sim` (uses existing `sim/Makefile` & `tb/tb_rocc_ai_accel.cpp`, untouched)
- **Exact Measured Output:**
  ```text
  [TEST 1] 4x4x4 INT8 MatMul + ReLU completed in 11 cycles.
  [TEST 2] Scratchpad Weight Reuse (ReLU=0) completed in 11 cycles.
  [PASS] All 32 output elements matched bit-exact golden reference! Total sim cycles: 73
  ```
- **Waveform Artifact:** `sim/build/wave.vcd` generated locally (`git`-ignored).

---

## 6. Yosys Synthesis Status

- **Command:** `yosys -c synth/yosys_synth.tcl` (**Generic CMOS fallback** — `SKY130_LIB` unset; Sky130 / OpenLane PPA **NOT RUN**)
- **Verification Results:**
  - All 5 SystemVerilog files parsed via `read_verilog -sv` and elaborated under top module `rocc_ai_accel` with `0` errors.
  - `PROC_DLATCH`: **0 inferred latches**.
  - `out_buf_q` (`4x32-bit` unpacked output array) converted to registers (`Warning: Replacing memory \out_buf_q with list of registers.`).
- **Measured Generic CMOS Cell Statistics (`synth/build/synth_stat.rpt`, git-ignored):**
  - Total hierarchy: `94,013` wires (`114,319` wire bits), `54,801` generic CMOS cells (`16,384` `$_DFFE_PP_` from flip-flop-mapped `scratchpad_mem`, `16,458` `$_NMUX_`, `888` `$_DFFE_PN0P_`, `3` `$_DFFE_PN1P_`, `4` `$_DFF_PN0_`, plus combinational logic gates).
  - Submodule cell counts: `mac_pe` = `1,111` (×16), `mac_array_4x4` wrapper = `19` (+16 `mac_pe`), `scratchpad_mem` = `33,734`, `post_process` = `1,957`, `rocc_ai_accel` top glue = `1,334` (+3 submodule instances).

---

## 7. Bugs Fixed (Hardware Track)

1. **`rtl/rocc_ai_accel.sv`:** Enforced runtime `cmd_funct3` validation (`FUNCT3_XS1_XS2 = 3'b011` for `CFG`/`LD_W`/`LD_A`/`EXEC`; `FUNCT3_XD_XS1 = 3'b110` for `READ`) in `ST_IDLE` combinational and sequential decode blocks, eliminating silent acceptance of mismatched `xd/xs1/xs2` flags and removing `cmd_funct3` from `_unused_ok`.
2. **`rtl/post_process.sv`:** Wrapped 33-bit sign-extended operands in explicit `$signed(...)` inside `sum_biased` computation for unambiguous signedness.
3. **`docs/architecture.md`:** Updated the Sprint 1 Interface Freeze Note to reflect runtime `cmd_funct3` validation and host-core `custom-0` opcode filtering.

---

## 8. Remaining Issues / Future Sprint Items

1. `custom-0` (`0x0B`) opcode filtering relies on the upstream RISC-V host core (no `cmd_opcode` port on `rocc_ai_accel`).
2. `scratchpad_mem.sv` synthesizes to flip-flops in generic CMOS flow; Sprint 4 requires SRAM macro replacement/blackboxing for OpenLane Sky130 area/power efficiency.
3. `SPAD_DEPTH` > 256 would exceed the 8-bit scratchpad address fields in `LD_W`/`LD_A`/`EXEC`; kept at `256` per frozen Sprint 1 contract.

---

## 9. Partner B (`[SW]`) Handoff Notes

1. **`sw/baremetal/rocc.h` (RV64 Pointer Truncation):** `rocc_ai_ld_w` and `rocc_ai_ld_a` cast `mem_addr` to `uint32_t` (`(uint32_t)(uintptr_t)mem_addr`), and `ROCC_CMD_NO_RD` casts `rs1`/`rs2` to `uint32_t`. For 64-bit Rocket Chip targets, either constrain DMA buffers below 4 GiB or coordinate an `XLEN=64` interface revision in Sprint 2/3.
2. **`sw/baremetal/main.c` (Signed Shift & Bare-Metal Syscall Stub):** `cpu_matmul_int8_baseline` uses `(acc + (int32_t)bias) >> shift` (implementation-defined in ISO C for negative values, though arithmetic on RISC-V GCC/Clang) and `printf` requires a bare-metal `_write`/UART/HTIF stub when linked for RISC-V ELF execution.
3. **`tb/tb_rocc_ai_accel.cpp` (Sprint 2/4 Coverage Gaps):** Add tests for:
   - `clear_acc = false` (`0`) multi-tile accumulation (`K > 4`),
   - `k_len = 0` clamp-to-1 and `EXEC` `k_len_override = 0` fallback,
   - `LD_W` / `LD_A` `num_words = 0` no-op,
   - Invalid `cmd_funct3` rejection (e.g., `READ` with `funct3 = 3` does not assert `resp_valid`),
   - INT8 saturation clamping boundaries (`+127` / `-128`),
   - `mem_req_ready = 0` and `resp_ready = 0` backpressure stalls,
   - Golden vectors exported by `sw/model/quantize_export.py`.
4. **`sw/model/quantize_export.py` (Scale-to-Shift Alignment):** `quant_shift` currently defaults to `6` independently of `act_scale * w_scale`, and `bias_mean` averages per-channel biases; align power-of-two rescaling with PyTorch outputs in Sprint 2.

---

## 10. Evidence & Exact Commands Used

```bash
git branch -a && git status && git log -n 5 --oneline
verilator --lint-only -Wall --top-module rocc_ai_accel rtl/*.sv
verilator --lint-only -Wall rtl/*.sv
make -C sim lint
make -C sim sim
yosys -c synth/yosys_synth.tcl
```
