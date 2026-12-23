#!/usr/bin/env bash
# ===========================================================================
# File        : sw/baremetal/run_soc.sh
# Project     : RISC-V RoCC AI Coprocessor
# Description : Build and run TinyML firmware on the Rocket Chip + RoCC SoC
#               simulator for a specific dataset, sample count, and threshold.
#
#   DATASET: 0=MNIST, 1=Fashion-MNIST, 2=KMNIST
#   THRESHOLD: tohost=1 iff correct >= THRESHOLD (0 = always pass)
#   NSAMPLES: number of test samples (must match firmware data header)
#
# Exit codes:
#   0 = PASS (correct >= threshold)
#   1 = hang/fail (correct < threshold) or timeout
#   2 = build failure
# ===========================================================================
set -u

PROJECT="${PROJECT:-/home/anbu/Desktop/Major Project}"
FW="$PROJECT/sw/baremetal"
SIMDIR="/home/anbu/src/chipyard-1.15.0/sims/verilator"
SIM="$SIMDIR/simulator-chipyard.harness-chipyard.RoCCAIAccelRV32Config"
LIBGCC32="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/lib/gcc/riscv64-unknown-elf/16.1.0/rv32im/ilp32/libgcc.a"
RISCV_GCC="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/bin/riscv64-unknown-elf-gcc"

DATASET="${1:-0}"          # 0=MNIST, 1=Fashion-MNIST, 2=KMNIST
NSAMPLES="${2:-16}"
THRESHOLD="${3:-0}"
PROBE_TIMEOUT="${4:-300}"

# Dataset-specific paths
case "$DATASET" in
    0) DS_NAME="mnist"       ; DS_DIR="mnist_int8"       ; DS_HDR="mnist_model_data.h"       ; DS_DATA="mnist_data.h"       ;;
    1) DS_NAME="fashion-mnist" ; DS_DIR="fashion-mnist_int8" ; DS_HDR="fashion-mnist_model_data.h" ; DS_DATA="fashion-mnist_data.h" ;;
    2) DS_NAME="kmnist"      ; DS_DIR="kmnist_int8"      ; DS_HDR="kmnist_model_data.h"      ; DS_DATA="kmnist_data.h"      ;;
    *) echo "[ERROR] Invalid DATASET=$DATASET (use 0,1,2)"; exit 2 ;;
esac

MODEL_DIR="$PROJECT/sw/model/exports/$DS_DIR"
FW_DIR="$PROJECT/sw/firmware"

echo "[RUN] dataset=$DS_NAME samples=$NSAMPLES threshold=$THRESHOLD"

# Step 1: Generate firmware data header (deterministic, matches export JSON)
"$PROJECT/.venv/bin/python3" "$PROJECT/sw/model/gen_tinyml_data.py" \
    --dataset "$DS_NAME" \
    --json "$MODEL_DIR/${DS_NAME}_mlp_int8.json" \
    --data-dir "$PROJECT/data/tinyml" \
    --test-samples "$NSAMPLES" \
    --output "$FW_DIR/$DS_DATA" >/dev/null 2>&1 || {
    echo "[RUN] DATA GEN FAIL"; exit 2;
    }

# Step 2: Build firmware ELF
export PATH="/home/anbu/src/chipyard-1.15.0/.conda-env/riscv-tools/bin:$PATH"
ELF="$FW_DIR/tinyml_probe.elf"
"$RISCV_GCC" -march=rv32imc -mabi=ilp32 -static -nostdlib \
    -ffreestanding -nostartfiles -T /tmp/min.ld \
    -DDATASET="$DATASET" -DDATASET_THRESHOLD="$THRESHOLD" \
    -I "$MODEL_DIR" -I "$FW_DIR" \
    "$FW/crt0.S" "$FW/tinyml_main.c" -o "$ELF" "$LIBGCC32" >/dev/null 2>&1 || {
    echo "[RUN] BUILD FAIL"; exit 2;
    }
cp "$ELF" /tmp/opencode/tinyml_probe.elf

# Step 3: Run on SoC simulator
OUT="$(mktemp)"; LOG="$(mktemp)"
rc=0
if timeout "$PROBE_TIMEOUT" "$SIM" +permissive +loadmem=/tmp/opencode/tinyml_probe.elf \
    +permissive-off /tmp/opencode/tinyml_probe.elf </dev/null >"$LOG" 2>"$OUT"; then
    rc=0   # PASS: correct >= threshold
else
    rc=1   # hang/fail: correct < threshold
fi

# Extract cycle count from verbose output if present
CYCLES=$(grep -o "Completed after [0-9]* simulation cycles" "$LOG" 2>/dev/null | grep -o "[0-9]*" | head -1)

rm -f "$OUT" "$LOG"

if [ "$rc" -eq 0 ]; then
    echo "[RUN] PASS (correct >= $THRESHOLD)"
    if [ -n "$CYCLES" ]; then
        echo "[CYCLES] $CYCLES simulation cycles"
    fi
else
    echo "[RUN] FAIL/HANG (correct < $THRESHOLD)"
fi
exit $rc
