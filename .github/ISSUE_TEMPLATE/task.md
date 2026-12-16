---
name: Project Task
about: Create a tracked HW or SW task for the RISC-V RoCC AI Coprocessor project
title: "[HW/SW] <Short task summary>"
labels: enhancement
assignees: ""
---

## Track
- [ ] `[HW]` Partner A — RTL, Testbench Architecture & Synthesis (Yosys / OpenLane Sky130)
- [ ] `[SW]` Partner B — AI Quantization, Bare-Metal C & Verilator Verification

## Sprint
- **Sprint Tag:** `Sprint-X` (e.g., `Sprint-1` .. `Sprint-5`)
- **Target Branch:** `hw/<feature>` or `sw/<feature>`

## Description
<!-- Describe the microarchitectural or software goal and any HW/SW interface touchpoints. -->

## Acceptance Criteria
- [ ] Implementation matches `docs/architecture.md` and `PROJECT_PLAN.md` interface freeze specs
- [ ] `verilator --lint-only -Wall rtl/*.sv` passes with zero warnings/errors
- [ ] `make -C sim sim` passes bit-exact golden checks
- [ ] Relevant documentation (`docs/` or comments) updated
