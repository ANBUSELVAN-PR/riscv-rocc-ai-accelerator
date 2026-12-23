# Yosys Synthesis & Sky130/OpenLane PPA Report

**Project:** Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference  
**Report covers:** Priority 5 (Yosys logic synthesis + Sky130/OpenLane physical design attempt)  
**Date:** 2026-12-22

---

## 9.1 Yosys Logic Synthesis

### Toolchain
- Yosys 0.33 (git sha1 2584903a060)
- Verilator 5.020 (lint only)
- Generic CMOS standard-cell library (Sky130 Liberty not available in this environment)

### Command
```bash
yosys -c synth/yosys_synth.tcl
```

### Script behavior (`synth/yosys_synth.tcl`)
1. `yosys -import` then `read_verilog -sv` on all five RTL sources.
2. `synth -top rocc_ai_accel` (generic coarse-grained synthesis).
3. Technology mapping:
   - Sky130 Liberty via `dfflibmap`/`abc -liberty` if `SKY130_LIB` is set and the file exists.
   - Generic CMOS via `abc -g cmos` otherwise (this run).
4. `opt_clean -purge`, then `stat` (tee'd to `synth/build/synth_stat.rpt`).
5. `write_verilog -noattr` netlist + `write_json`.

### Synthesis result (PASS, exit 0)
- All five SystemVerilog files parsed and elaborated under top `rocc_ai_accel` with **0 errors**.
- `PROC_DLATCH`: **0 inferred latches** (all storage is clocked flip-flops).
- `scratchpad_mem` maps to flip-flops (16,384 `$_DFFE_PP_`) because no SRAM macro blackbox is provided; this is the area-dominant block.
- `out_buf_q` (4×32-bit unpacked array) converted to registers.

### Cell statistics (generic CMOS, `synth/build/synth_stat.rpt`)

| Module | Cells | Notes |
|---|---:|---|
| `mac_pe` (×16 instances) | 1,111 each | Signed 8×8→32 MAC with accumulator |
| `mac_array_4x4` wrapper | 19 | Contains 16× `mac_pe` |
| `scratchpad_mem` (dual-bank 256×32) | 33,734 | 16,384 DFFE_PP_ (flip-flop SRAM) |
| `post_process` (4-lane fused) | 1,895 | Bias, shift, ReLU, INT8 clamp |
| `rocc_ai_accel` top glue | 1,510 | FSM, DMA engine, register file |
| **Total design hierarchy** | **54,915** | Includes all submodule instances |

### Design hierarchy totals
- Wires: 94,189 (114,935 wire bits)
- Cells: 54,915
- Memories: 0 (all SRAM expanded to flip-flops)
- Processes: 0

### Combinational cell breakdown (total hierarchy)
`$_NAND_` 3,455, `$_NOR_` 4,906, `$_NOT_` 3,040, `$_AOI3_` 1,625, `$_AOI4_` 455, `$_XOR_` 1,640, `$_XNOR_` 3,424, `$_NMUX_` 16,439, `$_MUX_` 28, `$_OAI3_` 1,625, `$_OAI4_` 5, `$_DFFE_PP_` 16,384, `$_DFFE_PN0P_` 1,000, `$_DFF_PN0_` 4, `$_DFFE_PN1P_` 3.

### Observations
- The scratchpad (2 banks × 256 words × 32 b = 16,384 bits) implemented as flip-flops consumes ~16,384 of the 54,915 cells (~30%). This is expected for an FPGA-free ASIC flow without an SRAM macro.
- No latch warnings, no multiple-driver warnings, no unsupported constructs.
- The design synthesizes cleanly; timing closure would require a standard-cell library and constraint set (not available here).

---

## 9.2 Sky130 / OpenLane Physical Design

**Status: NOT COMPLETED — environment blocker (documented).**

- OpenLane executable: NOT installed (`openlane` and `docker` binaries absent).
- Sky130 PDK / Liberty: NOT available (`SKY130_LIB` and `PDK_ROOT` unset; `/usr/share/pdk` and `~/.volare` absent).
- This was already noted in the Sprint 1 hardware audit (`docs/sprint1_hw_audit.md`).

### What would be required (documented for future completion)
1. Install OpenLane (or OpenLane 2) + Sky130 PDK (`sky130_fd_sc_hd`).
2. Set `PDK_ROOT` and `SKY130_LIB` (e.g., `sky130_fd_sc_hd__tt_025C_1v80.lib`).
3. Blackbox/replace `scratchpad_mem` flip-flops with Sky130 OpenRAM macros (2× 256×32 SRAM).
4. Provide clock constraints (e.g., 500 MHz target matching the Chipyard harness), reset constraints, and IO constraints.
5. Run: synthesis → floorplan → placement → CTS → routing → timing/DRC/power signoff.
6. Report: cell area, sequential/combinational area, timing (WNS/TNS), estimated power, utilization, DRC status.

### What is retained from this run
- Yosys synthesis script (`synth/yosys_synth.tcl`) is complete and reproducible.
- Yosys generic-CMOS cell statistics above are valid and recorded.
- The design is unchanged for PPA (no functional RTL alteration to obtain attractive numbers), per the preservation rules.

### Bottom line
Yosys synthesis: **PASS** (cell statistics recorded).  
Sky130/OpenLane physical design: **blocked by missing toolchain/PDK**; documented here with a concrete completion path. This does not affect the research contribution or the SoC demonstration.
