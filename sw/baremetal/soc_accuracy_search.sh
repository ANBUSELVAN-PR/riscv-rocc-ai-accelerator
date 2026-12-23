#!/usr/bin/env bash
# ===========================================================================
# File        : sw/baremetal/soc_accuracy_search.sh
# Project     : RISC-V RoCC AI Coprocessor
# Description : Binary-search exact hardware accuracy for all three datasets
#               on the Rocket Chip + RoCC SoC using tohost=1 PASS signal.
#
# Usage: ./soc_accuracy_search.sh <dataset> <num_samples> <probe_timeout_s>
#   dataset: 0=MNIST, 1=Fashion-MNIST, 2=KMNIST
# ===========================================================================
set -u

PROJECT="${PROJECT:-/home/anbu/Desktop/Major Project}"
FW="$PROJECT/sw/baremetal"
SIM="/home/anbu/src/chipyard-1.15.0/sims/verilator/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config"
LIBGCC32="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/lib/gcc/riscv64-unknown-elf/16.1.0/rv32im/ilp32/libgcc.a"

DATASET="${1:-0}"
NSAMPLES="${2:-16}"
PROBE_TIMEOUT="${3:-300}"

case "$DATASET" in
    0) DS_NAME="mnist"       ; DS_DIR="mnist_int8"       ;;
    1) DS_NAME="fashion-mnist" ; DS_DIR="fashion-mnist_int8" ;;
    2) DS_NAME="kmnist"      ; DS_DIR="kmnist_int8"      ;;
    *) echo "[ERROR] Invalid DATASET=$DATASET"; exit 2 ;;
esac

MODEL_DIR="$PROJECT/sw/model/exports/$DS_DIR"
FW_DIR="$PROJECT/sw/firmware"

echo "[SEARCH] dataset=$DS_NAME samples=$NSAMPLES probe_timeout=${PROBE_TIMEOUT}s"

# Regenerate deterministic firmware data header
"$PROJECT/.venv/bin/python3" "$PROJECT/sw/model/gen_tinyml_data.py" \
    --dataset "$DS_NAME" \
    --json "$MODEL_DIR/${DS_NAME}_mlp_int8.json" \
    --data-dir "$PROJECT/data/tinyml" \
    --test-samples "$NSAMPLES" \
    --output "${FW_DIR}/${DS_NAME}_data.h" >/dev/null 2>&1 || {
    echo "[SEARCH] DATA GEN FAIL"; exit 2;
    }

run_probe() {
    local thresh="$1"
    local elf="$FW/tinyml_probe.elf"
    export PATH="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/bin:$PATH"
    riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -static -nostdlib \
        -ffreestanding -nostartfiles -T /tmp/min.ld \
        -DDATASET="$DATASET" -DDATASET_THRESHOLD="$thresh" \
        -I "$MODEL_DIR" -I "$FW_DIR" \
        "$FW/crt0.S" "$FW/tinyml_main.c" -o "$elf" "$LIBGCC32" >/dev/null 2>&1 || {
        echo "[PROBE] thresh=$thresh BUILD_FAIL"; return 2;
    }
    cp "$elf" /tmp/opencode/tinyml_probe.elf
    local attempt
    for attempt in 1 2; do
        local out log
        out="$(mktemp)"; log="$(mktemp)"
        if timeout "$PROBE_TIMEOUT" "$SIM" +permissive +loadmem=/tmp/opencode/tinyml_probe.elf \
            +permissive-off /tmp/opencode/tinyml_probe.elf </dev/null >"$log" 2>"$out"; then
            rm -f "$out" "$log"; return 0   # PASS: correct >= thresh
        fi
        rm -f "$out" "$log"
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
    echo "[SEARCH] $DS_NAME lo=$lo hi=$hi (mid=$mid)  correct>=lo, correct<hi+1"
done

ACC=$(awk -v c="$lo" -v n="$NSAMPLES" 'BEGIN{printf "%.4f", c/n*100}')
echo "[RESULT] $DS_NAME hardware correct = $lo / $NSAMPLES"
echo "[RESULT] $DS_NAME hardware accuracy = ${ACC}%"
