#!/usr/bin/env python3
"""Generate Verilator testbench-ready headers from exported TinyML models.

Creates dataset-specific headers with consistent variable names for use in
standalone RTL simulation testbenches:

  tb/{dataset}_model_data.h   - weights/biases + shift constants
  tb/{dataset}_four_inputs.h  - packed 4-sample test images + golden logits/predictions

Variable names are consistent across datasets so a single parameterized
testbench can be compiled for any dataset.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import torch
    from torchvision import datasets, transforms
except ImportError:  # pragma: no cover
    torch = None

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion-mnist": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
}

NORMALIZATION = {
    "mnist": {"mean": 0.1307, "std": 0.3081},
    "fashion-mnist": {"mean": 0.2860, "std": 0.3530},
    "kmnist": {"mean": 0.1909, "std": 0.3493},
}

ARRAY_N = 4


def pack_i8x4(b0: int, b1: int, b2: int, b3: int) -> int:
    return ((b0 & 0xFF) << 0) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def c_hex(value: int) -> str:
    return f"0x{value & 0xFFFFFFFF:08X}U"


def c_int32(value: int) -> str:
    return f"INT32_C({value})"


def golden_post_process(acc: int, bias: int, shift: int, relu_en: bool) -> int:
    sum_val = acc + bias
    shifted = sum_val >> shift
    if relu_en and shifted < 0:
        shifted = 0
    if shifted > 127:
        return 127
    if shifted < -128:
        return -128
    return shifted


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Generate testbench headers for TinyML datasets")
    ap.add_argument("--dataset", type=str, default="mnist", choices=list(DATASETS.keys()))
    ap.add_argument("--json", type=Path, default=None,
                    help="Export JSON (default: sw/model/exports/{dataset}_int8/{dataset}_mlp_int8.json)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/tinyml"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-samples", type=int, default=4,
                    help="Number of test images (must be multiple of 4)")
    ap.add_argument("--output-dir", type=Path, default=Path("tb"))
    args = ap.parse_args()

    if torch is None:
        print("[ERROR] torch/torchvision required", file=sys.stderr)
        return 1

    if args.json is None:
        args.json = Path(f"sw/model/exports/{args.dataset}_int8/{args.dataset}_mlp_int8.json")

    if not args.json.exists():
        print(f"[ERROR] export JSON not found: {args.json}", file=sys.stderr)
        return 1

    meta = json.loads(args.json.read_text(encoding="utf-8"))
    fc1_weights = meta["layers"]["fc1"]["packed_weight_words"]
    fc2_weights = meta["layers"]["fc2"]["packed_weight_words"]
    fc1_biases = meta["layers"]["fc1"]["bias_int32"]
    fc2_biases = meta["layers"]["fc2"]["bias_int32"]
    hidden_shift = meta["layers"]["fc1"]["shift"]
    output_shift = meta["layers"]["fc2"]["shift"]

    fc1_w_by_group = fc1_weights  # dict of group_name -> {packed_words: [...]}
    fc2_w_by_group = fc2_weights

    # Flatten weights in group order: outputs_0_3, outputs_4_7, outputs_8_11, outputs_12_15
    fc1_flat = []
    for gname in ("outputs_0_3", "outputs_4_7", "outputs_8_11", "outputs_12_15"):
        fc1_flat.extend(fc1_w_by_group[gname]["packed_words"])

    fc2_flat = []
    for gname in ("outputs_0_3", "outputs_4_7", "outputs_8_9"):
        fc2_flat.extend(fc2_w_by_group[gname]["packed_words"])

    norm = NORMALIZATION[args.dataset]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((norm["mean"],), (norm["std"],)),
    ])
    test_dataset = DATASETS[args.dataset](root=args.data_dir, train=False, download=True, transform=transform)
    test_count = min(args.test_samples, len(test_dataset))

    input_scale = float(meta["input_quantization"]["scale"])

    # Compute golden hidden activations and logits for the first 4 samples
    # Match the testbench golden computation exactly
    test_images = []
    test_labels = []
    for i in range(test_count):
        image, label = test_dataset[i]
        flat = image.view(-1)
        q = torch.clamp(torch.round(flat / input_scale), -127, 127).to(torch.int8)
        test_images.append([int(v) for v in q.tolist()])
        test_labels.append(int(label))

    # Pack input words: word k = {sample3[k], sample2[k], sample1[k], sample0[k]}
    input_words = []
    for k in range(784):
        lanes = []
        for lane in range(ARRAY_N):
            sample_index = lane
            if sample_index < test_count:
                val = test_images[sample_index][k]
            else:
                val = 0
            lanes.append(val)
        input_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))

    # Compute golden hidden: for each sample, each output, acc = sum(act*weight)
    golden_hidden = [[0] * 16 for _ in range(test_count)]
    for sample in range(test_count):
        for out in range(16):
            acc = 0
            for k in range(784):
                act = test_images[sample][k]
                # weight word for output group out//4, feature k, byte lane out%4
                word_idx = (out // 4) * 784 + k
                weight_word = fc1_flat[word_idx]
                weight = (weight_word >> ((out % 4) * 8)) & 0xFF
                if weight >= 128:
                    weight -= 256
                acc += act * weight
            golden_hidden[sample][out] = golden_post_process(acc, fc1_biases[out], hidden_shift, True)

    # Pack FC2 activation words: word k = {sample3[k], sample2[k], sample1[k], sample0[k]}
    fc2_input_words = []
    for k in range(16):
        lanes = []
        for lane in range(ARRAY_N):
            sample_index = lane
            if sample_index < test_count:
                val = golden_hidden[sample_index][k]
            else:
                val = 0
            lanes.append(val)
        fc2_input_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))

    # Compute golden logits
    golden_logits = [[0] * 10 for _ in range(test_count)]
    for sample in range(test_count):
        for out in range(10):
            acc = 0
            for k in range(16):
                act = golden_hidden[sample][k]
                word_idx = (out // 4) * 16 + k
                weight_word = fc2_flat[word_idx]
                weight = (weight_word >> ((out % 4) * 8)) & 0xFF
                if weight >= 128:
                    weight -= 256
                acc += act * weight
            golden_logits[sample][out] = golden_post_process(acc, fc2_biases[out], output_shift, False)

    golden_predictions = []
    for sample in range(test_count):
        pred = 0
        for out in range(1, 10):
            if golden_logits[sample][out] > golden_logits[sample][pred]:
                pred = out
        golden_predictions.append(pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Write model_data.h
    ds_upper = args.dataset.upper().replace("-", "_")
    ds_lower = args.dataset.replace("-", "_")

    model_data = args.output_dir / f"{ds_lower}_model_data.h"
    lines = [
        f"// Auto-generated by sw/model/gen_tb_headers.py",
        f"// Source: {args.json}",
        f"#ifndef {ds_upper}_MODEL_DATA_H",
        f"#define {ds_upper}_MODEL_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define {ds_upper}_INPUT_DIM   784U",
        f"#define {ds_upper}_HIDDEN_DIM  16U",
        f"#define {ds_upper}_OUTPUT_DIM  10U",
        f"#define {ds_upper}_ARRAY_N     4U",
        f"#define {ds_upper}_HIDDEN_TILE_COUNT 4U",
        f"#define {ds_upper}_HIDDEN_TILE_LEN   196U",
        f"#define {ds_upper}_OUTPUT_K_LEN      16U",
        f"#define {ds_upper}_FC1_WEIGHT_WORDS  3136U",
        f"#define {ds_upper}_FC2_WEIGHT_WORDS  48U",
        "",
        f"#define {ds_upper}_HIDDEN_SHIFT {hidden_shift}U",
        f"#define {ds_upper}_OUTPUT_SHIFT {output_shift}U",
        "",
        f"static const uint32_t fc1_weights[{ds_upper}_FC1_WEIGHT_WORDS] = {{",
    ]
    for start in range(0, len(fc1_flat), 8):
        chunk = fc1_flat[start:start + 8]
        lines.append("    " + ", ".join(c_hex(v) for v in chunk) + ("," if start + 8 < len(fc1_flat) else ""))
    lines += [
        "};",
        "",
        f"static const int32_t fc1_biases[{ds_upper}_HIDDEN_DIM] = {{",
        "    " + ", ".join(c_int32(v) for v in fc1_biases),
        "};",
        "",
        f"static const uint32_t fc2_weights[{ds_upper}_FC2_WEIGHT_WORDS] = {{",
    ]
    lines.append("    " + ", ".join(c_hex(v) for v in fc2_flat) + ",")
    lines += [
        "};",
        "",
        f"static const int32_t fc2_biases[{ds_upper}_OUTPUT_DIM] = {{",
        "    " + ", ".join(c_int32(v) for v in fc2_biases),
        "};",
        "",
        f"#endif // {ds_upper}_MODEL_DATA_H",
        "",
    ]
    model_data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GEN] {model_data}")

    # Write four_inputs.h
    four_inputs = args.output_dir / f"{ds_lower}_four_inputs.h"
    lines = [
        f"// Auto-generated by sw/model/gen_tb_headers.py",
        f"// Source: {args.json}",
        f"#pragma once",
        f"#include <cstdint>",
        "",
        f"static const uint32_t input_words[784] = {{",
    ]
    for start in range(0, len(input_words), 8):
        chunk = input_words[start:start + 8]
        lines.append("    " + ", ".join(c_hex(v) for v in chunk) + ("," if start + 8 < len(input_words) else ""))
    lines += [
        "};",
        "",
        f"static const uint8_t python_predictions[{test_count}] = {{",
        "    " + ", ".join(str(v) for v in golden_predictions) + ",",
        "};",
        "",
        f"static const int8_t python_logits[{test_count}][10] = {{",
    ]
    for sample in range(test_count):
        row = ", ".join(str(v) for v in golden_logits[sample])
        lines.append(f"    {{ {row} }},")
    lines += [
        "};",
        "",
    ]
    four_inputs.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GEN] {four_inputs}")
    print(f"[GOLDEN] predictions: {golden_predictions}")
    print(f"[GOLDEN] logits: {golden_logits}")
    return 0


def round_python(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


if __name__ == "__main__":
    raise SystemExit(main())
