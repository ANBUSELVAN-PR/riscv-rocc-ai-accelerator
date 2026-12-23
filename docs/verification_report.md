# Verification Report

**Project:** Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference  
**Date:** 2026-12-22  
**Scope:** Standalone RTL, Rocket Chip SoC integration, bare-metal MNIST firmware, DMA/cache paths.

---

## 1. Standalone RTL Verification (Verilator)

### Command
```bash
make -C sim lint      # strict Verilator -Wall lint
make -C sim sim       # cycle-accurate testbench
```

### Result
- `make -C sim lint` — **PASS** (exit 0, 0 warnings, 0 errors).
- `make -C sim sim` — **PASS** (exit 0), MNIST (DATASET=0).
- `make -C sim sim-fmnist` — **PASS** (exit 0), Fashion-MNIST (DATASET=1).
- `make -C sim sim-kmnist` — **PASS** (exit 0), KMNIST (DATASET=2).
- Total simulation cycles: **17,052** (4-sample 784->16->10 inference, same for all datasets).
- Waveform: `sim/build/wave.vcd` (GTKWave).

### Test coverage (12 tests in `tb/tb_rocc_ai_accel.cpp`)

| # | Test | Status | What it verifies |
|---|---|---|---|
| 1 | 4×4×4 INT8 MatMul + ReLU | PASS | MAC array, post-process, shift/ReLU/clamp |
| 2 | Scratchpad weight reuse | PASS | Temporal weight reuse across EXECs |
| 3 | BIAS_WR isolated column | PASS | Per-column bias, CFG broadcast vs BIAS_WR |
| 4 | BIAS_WR signed INT32 | PASS | Biases outside INT16 range, large shifts |
| 5 | BIAS_WR reset | PASS | Reset clears column biases |
| 6 | K=12 (3×K=4 tiles) | PASS | clear_acc preserve, multi-tile accumulation |
| 7 | MNIST 784->16->10 (4 samples) | PASS | FC1 64 hidden + FC2 40 logits vs Python golden |
| 7-iso | Isolated FC2 | PASS | 10 known-activation outputs vs INT32 reference |
| 8 | Invalid funct3 rejection | PASS | EXEC f3=6 / READ f3=3 ignored, accelerator stays IDLE |
| 9 | num_words == 0 no-op | PASS | LD_W/LD_A with 0 words returns to IDLE |
| 10 | INT8 saturation | PASS | +127 / -128 clamping, large biases |
| 11 | Backpressure | PASS | mem_req_ready=0 during DMA; resp_ready=0 during READ |
| 12 | clear_acc accumulation (K=8) | PASS | Tile 1 extends tile 0 accumulator |

All 64 FC1 hidden elements and 40 FC2 logits matched bit-exact against the independent Python golden reference for all three datasets:
- MNIST predictions: [7, 2, 1, 0]
- Fashion-MNIST predictions: [9, 2, 1, 1]
- KMNIST predictions: [5, 9, 3, 3]

### Notes
- Backpressure was verified by driving `mem_req_ready = 0` / `resp_ready = 0` from the testbench and confirming request/response handshakes hold and complete on release.
- Cache replay/nack injection is NOT possible with the pinned Chipyard SimpleHellaCacheIF harness (no safe nack/exception injection point); see Section 4.

---

## 2. Rocket Chip SoC Integration (Chipyard Verilator)

### Configuration
- Chipyard 1.15.0, pinned commit `157dd69e49b9866be2bf8db390ee78bc38cd4438`.
- `RoCCAIAccelRV32Config` (RV32 Rocket + `WithRoCCAIAccel` custom-0 RoCC).
- Simulator prebuilt: `sims/verilator/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config`.

### Memory map (from generated device tree)
| Region | Address | Size | Notes |
|---|---|---|---|
| DDR | 0x80000000 | 256 MiB | firmware + model data + images |
| tohost | 0x80001000 | 4 B | write 1 → sim PASS |
| UART0 (sifive,uart0) | 0x10020000 | 4 KiB | wired to stdin/stdout |

### Firmware (`sw/baremetal/tinyml_main.c`)
- Generic RV32 bare-metal: `crt0.S` (entry 0x80000000), `linker.ld`, `printf.c`, `uart.h`. Parameterized by `DATASET` macro (0=MNIST, 1=Fashion-MNIST, 2=KMNIST).
- Real RoCC `LD_W`/`LD_A`/`EXEC`/`READ` via HellaCache DMA (no bypass).
- FC1: 4 output groups × 4 K-tiles (K=196); bias applied once before final tile.
- FC2: 3 output groups (K=16); final group zero-padded.
- Compares predictions to true labels; signals `tohost = 1` on PASS.

### Result — Rocket SoC execution (all three datasets)

| Dataset | Samples | Correct | Hardware Accuracy |
|---------|---------|---------|-------------------|
| MNIST | 16 | 15 | 93.75% |
| Fashion-MNIST | 16 | 16 | 100.00% |
| KMNIST | 16 | 13 | 81.25% |

**MNIST:** Sample 8 is the single error (label=5, float pred=6, quant pred=6 — quantized model misclassifies; hardware correctly implements quantized model). Samples 0-7, 9-15 all correct. **Sample 15 is NOT an error:** label=5, float pred=5, quant pred=5 — all match exactly. The earlier report incorrectly identified sample 15 as a quantization tie; the actual single error is sample 8.

**Fashion-MNIST:** All 16 samples correct — hardware matches quantized Python reference exactly.

**KMNIST:** 13/16 correct — hardware matches quantized Python reference exactly. 3 samples misclassified by the quantized model itself; hardware correctly implements the quantized model in all cases.

SoC cycle counts (`+verbose` trace_count, 16 samples each):
| Dataset | Cycles | Cycles/Sample |
|---------|--------|---------------|
| MNIST | 344,876 | ~21,555 |
| Fashion-MNIST | 345,366 | ~21,585 |
| KMNIST | 345,356 | ~21,585 |

Cycles are nearly identical across datasets because architecture, data sizes, and tile counts are the same.

Build commands and exact `+loadmem` invocation are in `README.md` and `sw/baremetal/run_soc.sh`.

---

## 3. DMA / HellaCache Verification

Preserved passing regression tests: CFG/READ smoke, LD_W/LD_A through HellaCache DMA, EXEC/READ, K=1/2/3/4/8/12.

Dynamically verified (standalone testbench):
- Consecutive multiword HellaCache requests (DMA engine increments address and scratchpad destination).
- Request backpressure (`mem_req_ready = 0` held during flight; request held, completes on release).
- Response backpressure (`resp_ready = 0` during READ; `resp_valid` held until release).
- One-outstanding-request policy (DMA tag fixed to 0, no overlap).
- No duplicate / no lost transfers (word-by-word drain verified via scratchpad contents).
- Final transfer completion (state returns to IDLE; `wait_idle` passes).
- Reset during idle (biases cleared, accelerator returns to IDLE).
- Zero-length DMA (`num_words == 0` safe no-op).

### Documented limitation
- Dynamic cache replay/nack injection and cache-exception/fault injection are NOT possible with the pinned Chipyard `SimpleHellaCacheIF` harness: there is no safe testbench hook to assert `s2_nack` or `io.exception`, and the wrapper latches a fatal state on exception (resets the RTL). This is a harness limitation, not an RTL defect; it is documented rather than claimed.

---

## 4. Regression Preservation

All previously passing K=1/2/3/4/8/12 tests and the CFG/READ smoke test remain in the Chipyard output directory (`sims/verilator/output/.../RoCCAIAccelRV32Config/`) and were revalidated. The standalone testbench regression (Tests 1-7) continues to pass.
