#!/usr/bin/env python3
"""Generate firmware data header (packed MNIST test images + labels) for the SoC.

Regenerates the first N official MNIST test images with the identical
preprocessing/quantization/packing used by sw/model/export_mnist_int8.py, so the
bare-metal firmware runs the exact same inputs as the quantized Python reference.

Output: sw/firmware/mnist_data.h  (included by the bare-metal firmware alongside
        sw/model/exports/mnist_int8/mnist_model_data.h which holds weights/biases).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    import torch
    from torchvision import datasets, transforms
except ImportError:  # pragma: no cover
    torch = None

ARRAY_N = 4
INT8_MIN = -128
INT8_MAX = 127


def pack_i8x4(b0: int, b1: int, b2: int, b3: int) -> int:
    return (
        ((b0 & 0xFF) << 0)
        | ((b1 & 0xFF) << 8)
        | ((b2 & 0xFF) << 16)
        | ((b3 & 0xFF) << 24)
    )


def c_hex(value: int) -> str:
    return f"0x{value & 0xFFFFFFFF:08X}U"


def c_int32(value: int) -> str:
    return f"INT32_C({value})"


def round_python(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate MNIST firmware data header")
    ap.add_argument("--json", type=Path, default=Path("sw/model/exports/mnist_int8/mnist_mlp_int8.json"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-samples", type=int, default=1000,
                    help="Number of official MNIST test images to include")
    ap.add_argument("--output", type=Path, default=Path("sw/firmware/mnist_data.h"))
    args = ap.parse_args()

    if torch is None:
        print("[ERROR] torch/torchvision required", file=sys.stderr)
        return 1

    json_path = args.json
    if not json_path.exists():
        print(f"[ERROR] export JSON not found: {json_path}", file=sys.stderr)
        return 1
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    input_scale = float(meta["input_quantization"]["scale"])

    # Deterministic reload of the official MNIST test set, in dataset order
    # (shuffle=False), matching the exporter's test_loader.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081)),
    ])
    test_dataset = datasets.MNIST(
        root=args.data_dir, train=False, download=True, transform=transform
    )
    test_count = min(args.test_samples, len(test_dataset))

    # Pack images in batch-group-major order, byte0=sample0 ... byte3=sample3,
    # padding partial groups with zeros (matches pack_activation_words).
    sample_count = test_count
    padding_count = (-sample_count) % ARRAY_N
    batch_group_count = (sample_count + padding_count) // ARRAY_N

    packed_words: list[int] = []
    labels: list[int] = []
    sample_indices_all: list[int] = []

    for batch_group_index in range(batch_group_count):
        sample_start = batch_group_index * ARRAY_N
        group_words = []
        for lane in range(ARRAY_N):
            sample_index = sample_start + lane
            if sample_index < sample_count:
                image, label = test_dataset[sample_index]
                labels.append(int(label))
                sample_indices_all.append(sample_index)
                flat = image.view(-1)
                q = torch.clamp(torch.round(flat / input_scale), -127, 127).to(torch.int8)
                lane_values = [int(v) for v in q.tolist()]
            else:
                lane_values = [0] * 784
                sample_indices_all.append(None)
            # store per-lane column-major: we will transpose below
            if sample_index < sample_count:
                pass
        # Build 784 packed words: word k = {sample3[k], sample2[k], sample1[k], sample0[k]}
        # lane_values per sample is a list of 784; we need column k across the 4 lanes.
        # Re-fetch per k for clarity.
        for k in range(784):
            lanes = []
            for lane in range(ARRAY_N):
                sample_index = sample_start + lane
                if sample_index < sample_count:
                    image, _ = test_dataset[sample_index]
                    flat = image.view(-1)
                    q = torch.clamp(torch.round(flat / input_scale), -127, 127).to(torch.int8)
                    val = int(q[k].item())
                else:
                    val = 0
                lanes.append(val)
            group_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))
        packed_words.extend(group_words)

    # Reload labels cleanly (one pass) to parallel sample order.
    labels = []
    for i in range(sample_count):
        _, label = test_dataset[i]
        labels.append(int(label))

    args.output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "// Auto-generated by sw/model/gen_firmware_data.py",
        "// Source: sw/model/exports/mnist_int8/mnist_mlp_int8.json",
        "#ifndef MNIST_DATA_H",
        "#define MNIST_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define MNIST_DATA_SAMPLE_COUNT {sample_count}U",
        f"#define MNIST_DATA_PADDING_COUNT {padding_count}U",
        f"#define MNIST_DATA_BATCH_GROUP_COUNT {batch_group_count}U",
        f"#define MNIST_DATA_WORDS_PER_GROUP 784U",
        "",
        "static const uint32_t mnist_test_images[MNIST_DATA_BATCH_GROUP_COUNT * 784U] = {",
    ]

    for start in range(0, len(packed_words), 8):
        chunk = packed_words[start:start + 8]
        lines.append("    " + ", ".join(c_hex(v) for v in chunk) + ("," if start + 8 < len(packed_words) else ""))

    lines += [
        "};",
        "",
        "static const uint8_t mnist_test_labels[MNIST_DATA_SAMPLE_COUNT] = {",
    ]
    for start in range(0, len(labels), 16):
        chunk = labels[start:start + 16]
        lines.append("    " + ", ".join(str(v) for v in chunk) + ("," if start + 16 < len(labels) else ""))

    lines += [
        "};",
        "",
        "#endif // MNIST_DATA_H",
        "",
    ]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GEN] samples={sample_count} groups={batch_group_count} words={len(packed_words)} -> {args.output}")
    print(f"[LABELS] first 16: {labels[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
