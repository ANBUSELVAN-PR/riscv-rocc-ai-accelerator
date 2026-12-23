#!/usr/bin/env bash
# ===========================================================================
# File        : sw/baremetal/accuracy_search.sh
# Project     : RISC-V RoCC AI Coprocessor
# Description : Binary-search the exact hardware correct-count using the
#               tohost=1 PASS signal (clean, exit 0) vs. non-termination
#               (hang, timeout => correct < threshold).
#
# Robustness: each probe timeout is generous; a probe that times out is
# retried once before being counted as a fail (protects against slow sim
# under load being miscounted as a fail).
#
# Usage: ./accuracy_search.sh <num_samples>
# ===========================================================================
set -u

PROJECT="${PROJECT:-/home/anbu/Desktop/Major Project}"
FW="$PROJECT/sw/baremetal"
SIMDIR="/home/anbu/src/chipyard-1.15.0/sims/verilator"
SIM="$SIMDIR/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config"
LIBGCC32="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/lib/gcc/riscv64-unknown-elf/16.1.0/rv32im/ilp32/libgcc.a"

NSAMPLES="${1:-16}"
PROBE_TIMEOUT="${2:-400}"
echo "[SEARCH] num_samples=$NSAMPLES probe_timeout=${PROBE_TIMEOUT}s"

# Regenerate deterministic firmware data header.
"$PROJECT/.venv/bin/python3" "$PROJECT/sw/model/gen_firmware_data.py" \
    --test-samples "$NSAMPLES" \
    --output "$PROJECT/sw/firmware/mnist_data.h" >/dev/null 2>&1

run_probe() {
    local thresh="$1"
    local elf="$FW/mnist_probe.elf"
    export PATH="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/bin:$PATH"
    riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -static -nostdlib \
        -ffreestanding -nostartfiles -T /tmp/min.ld \
        -DMNIST_THRESHOLD="$thresh" \
        -I "$PROJECT/sw/model/exports/mnist_int8" \
        -I "$PROJECT/sw/firmware" \
        "$FW/crt0.S" "$FW/mnist_main.c" -o "$elf" "$LIBGCC32" >/dev/null 2>&1 || {
        echo "[PROBE] thresh=$thresh BUILD_FAIL"; return 2;
    }
    cp "$elf" /tmp/opencode/mnist_probe.elf
    local attempt
    for attempt in 1 2; do
        local out log
        out="$(mktemp)"; log="$(mktemp)"
        local start=$(date +%s)
        if timeout "$PROBE_TIMEOUT" "$SIM" +permissive +loadmem=/tmp/opencode/mnist_probe.elf \
            +permissive-off /tmp/opencode/mnist_probe.elf </dev/null >"$log" 2>"$out"; then
            local rc=$?
            rm -f "$out" "$log"
            return 0   # PASS: correct >= thresh
        else
            rm -f "$out" "$log"
            : # fall through to retry (hang => correct < thresh)
        fi
    done
    return 1   # hang/fail: correct < thresh
}

lo=0; hi=$NSAMPLES
while [ "$lo" -lt "$hi" ]; do
    mid=$(( (lo + hi + 1) / 2 ))
    if run_probe "$mid"; then
        lo=$mid
    else
        hi=$((mid - 1))
    fi
    echo "[SEARCH] lo=$lo hi=$hi (mid=$mid)  correct>=lo, correct<hi+1"
done

echo "[RESULT] hardware correct = $lo / $NSAMPLES"
awk -v c="$lo" -v n="$NSAMPLES" 'BEGIN{printf "[RESULT] hardware accuracy = %.4f%%\n", c/n*100}'
