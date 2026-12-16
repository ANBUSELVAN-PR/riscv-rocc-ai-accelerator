# Contributing & Collaboration Guidelines

This repository follows a structured **2-person GitHub Flow** designed to keep Hardware (`[HW]`) and Software (`[SW]`) development parallel without breaking `main`.

---

## 1. Branching Strategy (GitHub Flow)

- **`main` is protected:** Never commit directly to `main`. All changes enter via Pull Requests (PRs).
- **Hardware branches (`hw/*`):** Used by Partner A for RTL modules, FSM updates, synthesis, and OpenLane scripts (e.g., `hw/pipelined-mac-array`, `hw/openlane-sky130`).
- **Software & Verification branches (`sw/*`):** Used by Partner B for PyTorch quantization, bare-metal drivers, benchmarks, and Verilator testbenches (e.g., `sw/ptq-export`, `sw/verilator-corner-cases`).
- **Shared docs/CI branches (`docs/*`, `ci/*`):** Used for IEEE paper figures, documentation, or workflow updates.

```bash
git checkout main && git pull origin main
git checkout -b hw/your-feature-name   # or sw/your-feature-name
```

---

## 2. Semantic Commit Conventions

Use clear, scoped commit prefixes matching the repository tracks:

| Prefix | Scope | Example |
| :--- | :--- | :--- |
| `rtl:` | SystemVerilog design files (`rtl/`) | `rtl: add multi-tile accumulation bypass to mac_array_4x4` |
| `sw:` | Python quantization or bare-metal C (`sw/`) | `sw: export per-layer INT8 scale and shift to model_weights.h` |
| `sim:` | Testbenches & simulation Makefiles (`tb/`, `sim/`) | `sim: add backpressure stall test to tb_rocc_ai_accel` |
| `synth:` | Yosys & OpenLane Sky130 flows (`synth/`) | `synth: add Sky130 liberty timing constraints` |
| `docs:` | Architecture docs, IEEE paper, plans (`docs/`) | `docs: document LD_W burst alignment in architecture.md` |
| `ci:` | GitHub Actions & templates (`.github/`) | `ci: enforce verilator -Wall lint on PRs` |
| `feat:` / `fix:` / `chore:` | Cross-cutting features, bug fixes, repo maintenance | `chore: update .gitignore for OpenLane runs` |

---

## 3. Pull Request Review Checklist

Before requesting a review from your teammate:

- [ ] **CI Green:** GitHub Actions `RTL Lint` (`verilator --lint-only -Wall rtl/*.sv`) passes with zero warnings.
- [ ] **Simulation Passes:** `make -C sim sim` completes with `0` mismatches.
- [ ] **Interface Sync:** Any change touching RoCC encodings, bit-fields, or tensor packing updates `docs/architecture.md`, `rtl/rocc_ai_accel.sv`, `sw/baremetal/rocc.h`, and `tb/tb_rocc_ai_accel.cpp` together.
- [ ] **Clean Diff:** No generated artifacts (`obj_dir/`, `*.vcd`, `build/`, `*.elf`) committed.
- [ ] **Peer Approval:** `[HW]` PRs reviewed by Partner B (SW impact check); `[SW]` PRs reviewed by Partner A (HW contract check).
