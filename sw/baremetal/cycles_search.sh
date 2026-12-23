#!/usr/bin/env bash
# ===========================================================================
# File        : sw/baremetal/cycles_search.sh
# Project     : RISC-V RoCC AI Coprocessor
# Description : Binary-search the exact SoC total cycle count for the MNIST
#               accelerator inference using the tohost=1 PASS signal.
# Usage: ./cycles_search.sh <num_samples>
# ===========================================================================
set -u

PROJECT="${PROJECT:-/home/anbu/Desktop/Major Project}"
FW="$PROJECT/sw/baremetal"
SIM="/home/anbu/src/chipyard-1.15.0/sims/verilator/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config"
LIBGCC32="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/lib/gcc/riscv64-unknown-elf/16.1.0/rv32im/ilp32/libgcc.a"

NSAMPLES="${1:-4}"
PROBE_TIMEOUT="${2:-200}"
CYCLE_MAX="${3:-6000000}"
echo "[CYCLES] num_samples=$NSAMPLES cycle_max=$CYCLE_MAX probe_timeout=${PROBE_TIMEOUT}s"

"$PROJECT/.venv/bin/python3" "$PROJECT/sw/model/gen_firmware_data.py" \
    --test-samples "$NSAMPLES" --output "$PROJECT/sw/firmware/mnist_data.h" >/dev/null 2>&1

run_probe() {
    local thresh="$1"
    local elf="$FW/mnist_cycles.elf"
    export PATH="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/bin:$PATH"
    riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -static -nostdlib \
        -ffreestanding -nostartfiles -T /tmp/min.ld \
        -DMNIST_CYCLE_MODE=1 -DMNIST_CYCLE_THRESHOLD="$thresh" \
        -I "$PROJECT/sw/model/exports/mnist_int8" \
        -I "$PROJECT/sw/firmware" \
        "$FW/crt0.S" "$FW/mnist_main.c" -o "$elf" "$LIBGCC32" >/dev/null 2>&1 || return 2
    cp "$elf" /tmp/opencode/mnist_cycles.elf
    local attempt
    for attempt in 1 2; do
        local out log
        out="$(mktemp)"; log="$(mktemp)"
        if timeout "$PROBE_TIMEOUT" "$SIM" +permissive +loadmem=/tmp/opencode/mnist_cycles.elf \
            +permissive-off /tmp/opencode/mnist_cycles.elf </dev/null >"$log" 2>"$out"; then
            rm -f "$out" "$log"; return 0   # PASS: cycles >= thresh
        fi
        rm -f "$out" "$log"
    done
    return 1   # hang/fail: cycles < thresh
}

lo=0; hi=$CYCLE_MAX
while [ "$lo" -lt "$hi" ]; do
    mid=$(( (lo + hi + 1) / 2 ))
    if run_probe "$mid"; then
        lo=$mid
    else
        hi=$((mid - 1))
    fi
    echo "[CYCLES] lo=$lo hi=$hi (mid=$mid) cycles>=lo, cycles<hi+1"
done

echo "[RESULT] SoC accelerator total cycles (${NSAMPLES} samples) = $lo"
awk -v c="$lo" -v n="$NSAMPLES" 'BEGIN{printf "[RESULT] approx cycles/sample = %.1f\n", c/n}'
