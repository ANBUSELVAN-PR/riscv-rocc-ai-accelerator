#!/usr/bin/env python3
"""Export the trained 784-16-10 MNIST MLP for the 4x4 INT8 RoCC reference."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
except ImportError:
    torch = None

ARRAY_N = 4
DATA_W = 8
ACC_W = 32
SPAD_DEPTH = 256
INT8_MIN = -128
INT8_MAX = 127
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


class MNISTMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def symmetric_scale(tensor: torch.Tensor) -> Tuple[float, torch.Tensor]:
    max_abs = float(tensor.abs().max().item())
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    quantized = torch.clamp(torch.round(tensor / scale), -127, 127).to(torch.int8)
    return scale, quantized


def per_output_scales(weight: torch.Tensor) -> List[float]:
    scales: List[float] = []
    for output in range(weight.shape[0]):
        max_abs = float(weight[output].abs().max().item())
        scales.append(max_abs / 127.0 if max_abs > 1e-12 else 1.0)
    return scales


def clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def round_python(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def round_int(value: float) -> int:
    result = round_python(value)
    if result < INT32_MIN or result > INT32_MAX:
        raise ValueError(f"INT32 bias overflow: {result}")
    return result


def arith_shift_right(value: int, shift: int) -> int:
    if shift < 0:
        raise ValueError("Quantization shift must be non-negative")
    return value >> shift


def choose_shift(input_weight_scale: float, target_activation_scale: float) -> int:
    ideal_scale = target_activation_scale / input_weight_scale
    if ideal_scale <= 0:
        return 0
    shift_float = math.log2(ideal_scale)
    shift = int(round_python(shift_float))
    return clamp_int(shift, 0, 31)


def pack_i8x4(b0: int, b1: int, b2: int, b3: int) -> int:
    return (
        ((b0 & 0xFF) << 0)
        | ((b1 & 0xFF) << 8)
        | ((b2 & 0xFF) << 16)
        | ((b3 & 0xFF) << 24)
    )


def make_hidden_output_group_schedule(
    calibration_layout: Dict[str, object],
    test_layout: Dict[str, object],
) -> List[Dict[str, object]]:
    groups: List[Dict[str, object]] = []
    tile_starts = [0, 196, 392, 588]
    for group_start in range(0, 16, ARRAY_N):
        tiles: List[Dict[str, object]] = []
        for tile_index, k_start in enumerate(tile_starts):
            k_end = k_start + 196
            tiles.append({
                "tile_index": tile_index,
                "k_start": k_start,
                "k_end": k_end,
                "k_dimension": 784,
                "exec_k_len": 196,
                "dma_word_count": 196,
                "w_spad_base": 0,
                "a_spad_base": 0,
                "w_external_byte_offset": (group_start * 784 + k_start) * 4,
                "a_external_byte_offset_formula": "(batch_group_index * 784 + k_start) * 4",
                "a_external_byte_offsets": {
                    "calibration": [
                        (batch_group_index * 784 + k_start) * 4
                        for batch_group_index in range(calibration_layout["batch_group_count"])
                    ],
                    "test": [
                        (batch_group_index * 784 + k_start) * 4
                        for batch_group_index in range(test_layout["batch_group_count"])
                    ],
                },
                "clear_acc": tile_index == 0,
                "bias_application_tile": tile_index == 3,
            })
        groups.append({
            "group_name": f"fc1_outputs_{group_start}_{group_start + 3}",
            "output_start": group_start,
            "output_count": 4,
            "bias_columns": [group_start, group_start + 1, group_start + 2, group_start + 3],
            "tiles": tiles,
        })
    return groups


def make_output_output_group_schedule(
    calibration_hidden_layout: Dict[str, object],
    test_hidden_layout: Dict[str, object],
) -> List[Dict[str, object]]:
    groups: List[Dict[str, object]] = []
    for group_start in range(0, 10, ARRAY_N):
        real_count = min(ARRAY_N, 10 - group_start)
        padded_biases = [group_start + i if i < real_count else 0 for i in range(ARRAY_N)]
        tiles = [{
            "tile_index": 0,
            "k_start": 0,
            "k_end": 16,
            "k_dimension": 16,
            "exec_k_len": 16,
            "dma_word_count": 16,
            "w_spad_base": 0,
            "a_spad_base": 0,
            "w_external_byte_offset": group_start * 16 * 4,
            "a_external_byte_offset": 0,
            "a_external_byte_offset_formula": "(batch_group_index * 16 + k_start) * 4",
            "a_external_byte_offsets": {
                "calibration": [
                    (batch_group_index * 16 + 0) * 4
                    for batch_group_index in range(calibration_hidden_layout["batch_group_count"])
                ],
                "test": [
                    (batch_group_index * 16 + 0) * 4
                    for batch_group_index in range(test_hidden_layout["batch_group_count"])
                ],
            },
            "clear_acc": True,
            "bias_application_tile": True,
        }]
        groups.append({
            "group_name": f"fc2_outputs_{group_start}_{group_start + real_count - 1}",
            "output_start": group_start,
            "output_count": real_count,
            "bias_columns": padded_biases,
            "padded_lane_count": ARRAY_N - real_count,
            "padded_bias_columns": [i for i in range(real_count, ARRAY_N)],
            "padded_weight": [0, 0, 0, 0][:ARRAY_N - real_count],
            "tiles": tiles,
        })
    return groups


def pack_activation_words(input_q: torch.Tensor) -> Dict[str, object]:
    """Pack activation words in batch-group-major external-memory layout."""
    sample_count = input_q.shape[0]
    k_dimension = input_q.shape[1]
    padding_count = (-sample_count) % ARRAY_N
    batch_group_count = (sample_count + padding_count) // ARRAY_N
    groups = []

    for batch_group_index in range(batch_group_count):
        sample_start = batch_group_index * ARRAY_N
        packed_words = []
        sample_indices = []
        for lane in range(ARRAY_N):
            sample_index = sample_start + lane
            sample_indices.append(sample_index if sample_index < sample_count else None)

        for k in range(k_dimension):
            lanes = []
            for lane in range(ARRAY_N):
                sample_index = sample_start + lane
                value = int(input_q[sample_index, k].item()) if sample_index < sample_count else 0
                lanes.append(value)
            packed_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))

        groups.append({
            "batch_group_index": batch_group_index,
            "sample_indices": sample_indices,
            "packed_words": packed_words,
        })

    words_per_group = k_dimension
    bytes_per_group = words_per_group * 4
    total_bytes = batch_group_count * bytes_per_group
    return {
        "layout_name": "batch-group-major",
        "sample_count": sample_count,
        "padding_count": padding_count,
        "batch_group_count": batch_group_count,
        "words_per_group": words_per_group,
        "bytes_per_group": bytes_per_group,
        "total_bytes": total_bytes,
        "packing_order": "{A[3][k],A[2][k],A[1][k],A[0][k]}",
        "lane_definition": "byte 0=sample 0, byte 1=sample 1, byte 2=sample 2, byte 3=sample 3 within one batch group",
        "words_by_batch_group": groups,
    }


def pack_hidden_activation_words(hidden_q: torch.Tensor, activation_scale_hidden: float) -> Dict[str, object]:
    """Pack quantized FC1 outputs in batch-group-major FC2 activation layout."""
    sample_count = hidden_q.shape[0]
    k_dimension = hidden_q.shape[1]
    if k_dimension != 16:
        raise ValueError("FC2 hidden activation K dimension must be 16")

    padding_count = (-sample_count) % ARRAY_N
    batch_group_count = (sample_count + padding_count) // ARRAY_N
    groups = []

    for batch_group_index in range(batch_group_count):
        sample_start = batch_group_index * ARRAY_N
        sample_indices = []
        packed_words = []
        for lane in range(ARRAY_N):
            sample_index = sample_start + lane
            sample_indices.append(sample_index if sample_index < sample_count else None)

        for k in range(k_dimension):
            lanes = []
            for lane in range(ARRAY_N):
                sample_index = sample_start + lane
                value = int(hidden_q[sample_index, k].item()) if sample_index < sample_count else 0
                lanes.append(value)
            packed_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))

        groups.append({
            "batch_group_index": batch_group_index,
            "sample_indices": sample_indices,
            "packed_words": packed_words,
        })

    words_per_group = k_dimension
    bytes_per_group = words_per_group * 4
    total_bytes = batch_group_count * bytes_per_group
    return {
        "layout_name": "batch-group-major",
        "sample_count": sample_count,
        "padding_count": padding_count,
        "batch_group_count": batch_group_count,
        "words_per_group": words_per_group,
        "bytes_per_group": bytes_per_group,
        "total_bytes": total_bytes,
        "packing_order": "{A[3][k],A[2][k],A[1][k],A[0][k]}",
        "lane_definition": "byte 0=sample 0, byte 1=sample 1, byte 2=sample 2, byte 3=sample 3 within one batch group",
        "activation_scale_hidden": activation_scale_hidden,
        "words_by_batch_group": groups,
    }


def quantized_hidden_batch(
    input_q: torch.Tensor,
    weight_q: torch.Tensor,
    bias_int32: Sequence[int],
    shift: int,
) -> Tuple[torch.Tensor, int, int]:
    q_input = input_q.numpy().tolist()
    q_weight = weight_q.numpy().tolist()
    rows = len(q_input)
    outputs = len(q_weight)
    result = [[0] * outputs for _ in range(rows)]
    max_acc = 0
    min_acc = 0

    for row in range(rows):
        for output in range(outputs):
            acc = sum(
                int(q_input[row][k]) * int(q_weight[output][k])
                for k in range(len(q_input[row]))
            )
            min_acc = min(min_acc, acc)
            max_acc = max(max_acc, acc)
            if acc < INT32_MIN or acc > INT32_MAX:
                raise OverflowError("Hidden accumulator exceeds INT32")
            biased = acc + int(bias_int32[output])
            if biased < -(1 << 32) or biased > ((1 << 32) - 1):
                raise OverflowError("Hidden 33-bit biased sum exceeded RTL range")
            shifted = arith_shift_right(biased, shift)
            if shifted < 0:
                shifted = 0
            result[row][output] = clamp_int(shifted, INT8_MIN, INT8_MAX)

    return torch.tensor(result, dtype=torch.int8), min_acc, max_acc


def quantized_output_batch(
    hidden_q: torch.Tensor,
    weight_q: torch.Tensor,
    bias_int32: Sequence[int],
    shift: int,
) -> Tuple[torch.Tensor, int, int]:
    q_hidden = hidden_q.numpy().tolist()
    q_weight = weight_q.numpy().tolist()
    rows = len(q_hidden)
    outputs = len(q_weight)
    result = [[0] * outputs for _ in range(rows)]
    max_acc = 0
    min_acc = 0

    for row in range(rows):
        for output in range(outputs):
            acc = sum(
                int(q_hidden[row][k]) * int(q_weight[output][k])
                for k in range(len(q_hidden[row]))
            )
            min_acc = min(min_acc, acc)
            max_acc = max(max_acc, acc)
            if acc < INT32_MIN or acc > INT32_MAX:
                raise OverflowError("Output accumulator exceeds INT32")
            biased = acc + int(bias_int32[output])
            if biased < -(1 << 32) or biased > ((1 << 32) - 1):
                raise OverflowError("Output 33-bit biased sum exceeded RTL range")
            shifted = arith_shift_right(biased, shift)
            result[row][output] = clamp_int(shifted, INT8_MIN, INT8_MAX)

    return torch.tensor(result, dtype=torch.int8), min_acc, max_acc


def tensor_range(tensor: torch.Tensor) -> Dict[str, int]:
    return {
        "min": int(tensor.min().item()),
        "max": int(tensor.max().item()),
    }


def assert_activation_layout(layout: Dict[str, object]) -> None:
    assert layout["layout_name"] == "batch-group-major"
    assert layout["batch_group_count"] >= 1
    assert layout["words_per_group"] == 784
    assert layout["bytes_per_group"] == 784 * 4
    assert layout["total_bytes"] == layout["batch_group_count"] * layout["bytes_per_group"]
    assert len(layout["words_by_batch_group"]) == layout["batch_group_count"]

    for group in layout["words_by_batch_group"]:
        assert len(group["packed_words"]) == 784
        assert group["batch_group_index"] >= 0
        assert len(group["sample_indices"]) == 4


def assert_hidden_activation_layout(layout: Dict[str, object]) -> None:
    assert layout["layout_name"] == "batch-group-major"
    assert layout["batch_group_count"] >= 1
    assert layout["words_per_group"] == 16
    assert layout["bytes_per_group"] == 16 * 4
    assert layout["total_bytes"] == layout["batch_group_count"] * layout["bytes_per_group"]
    assert len(layout["words_by_batch_group"]) == layout["batch_group_count"]

    for group in layout["words_by_batch_group"]:
        assert len(group["packed_words"]) == 16
        assert len(group["sample_indices"]) == 4


def assert_schedule_contract(metadata: Dict[str, object]) -> None:
    hidden = metadata["layers"]["fc1"]
    hidden_groups = hidden["tile_schedule"]
    expected_hidden_ranges = [(0, 196), (196, 392), (392, 588), (588, 784)]

    assert hidden["k_dimension_words"] == 784
    assert hidden["words_per_k_tile"] == 196
    assert hidden["number_of_k_tiles"] == 4

    assert_activation_layout(metadata["input_quantization"]["packed_calibration"])
    assert_activation_layout(metadata["input_quantization"]["packed_test"])
    assert_hidden_activation_layout(metadata["layers"]["fc2"]["packed_hidden_activation_calibration"])
    assert_hidden_activation_layout(metadata["layers"]["fc2"]["packed_hidden_activation_test"])

    covered = []
    for group in hidden_groups:
        assert group["output_count"] == 4
        assert len(group["bias_columns"]) == 4
        assert len(group["tiles"]) == 4
        clear_flags = []
        for tile_index, tile in enumerate(group["tiles"]):
            actual_range = (tile["k_start"], tile["k_end"])
            assert actual_range == expected_hidden_ranges[tile_index]
            assert tile["exec_k_len"] == 196
            assert tile["dma_word_count"] == 196
            assert tile["dma_word_count"] <= SPAD_DEPTH
            assert 1 <= tile["exec_k_len"] <= 255
            assert tile["w_spad_base"] == 0
            assert tile["a_spad_base"] == 0
            assert tile["a_external_byte_offset_formula"] == "(batch_group_index * 784 + k_start) * 4"
            for layout_name in ("calibration", "test"):
                layout = metadata["input_quantization"][f"packed_{layout_name}"]
                for batch_group_index, offset in enumerate(tile["a_external_byte_offsets"][layout_name]):
                    expected_offset = (batch_group_index * 784 + tile["k_start"]) * 4
                    assert offset == expected_offset
                    group_start = batch_group_index * layout["bytes_per_group"]
                    group_end = group_start + layout["bytes_per_group"]
                    assert group_start <= offset
                    assert offset + tile["dma_word_count"] * 4 <= group_end
            clear_flags.append(tile["clear_acc"])
            covered.append(actual_range)
        assert clear_flags == [True, False, False, False]

    assert len(hidden_groups) == 4
    assert all(sorted((tile["k_start"], tile["k_end"]) for tile in group["tiles"]) == expected_hidden_ranges for group in hidden_groups)
    flattened = sorted([index for start, end in covered for index in range(start, end)])
    assert sorted(set(flattened)) == list(range(784))

    output = metadata["layers"]["fc2"]
    output_groups = output["tile_schedule"]
    assert output["k_dimension_words"] == 16
    assert output["words_per_k_tile"] == 16
    assert output["number_of_k_tiles"] == 1
    assert [group["output_count"] for group in output_groups] == [4, 4, 2]

    for group in output_groups:
        assert len(group["tiles"]) == 1
        tile = group["tiles"][0]
        assert tile["k_start"] == 0
        assert tile["k_end"] == 16
        assert tile["exec_k_len"] == 16
        assert tile["dma_word_count"] == 16
        assert tile["dma_word_count"] <= SPAD_DEPTH
        assert 1 <= tile["exec_k_len"] <= 255
        assert tile["clear_acc"] is True
        assert tile["bias_application_tile"] is True
        assert tile["a_external_byte_offset_formula"] == "(batch_group_index * 16 + k_start) * 4"
        for layout_name in ("calibration", "test"):
            fc2_layout = output[f"packed_hidden_activation_{layout_name}"]
            offsets = tile["a_external_byte_offsets"][layout_name]
            assert len(offsets) == fc2_layout["batch_group_count"]
            for batch_group_index, offset in enumerate(offsets):
                expected = (batch_group_index * 16) * 4
                assert offset == expected
                assert offset + 16 * 4 <= (batch_group_index + 1) * fc2_layout["bytes_per_group"]

        assert output_groups[2]["padded_lane_count"] == 2
    assert output_groups[2]["padded_bias_columns"] == [2, 3]


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[MNISTMLP, Dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = MNISTMLP().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def c_hex(value: int) -> str:
    return f"0x{value & 0xFFFFFFFF:08X}U"


def c_int32(value: int) -> str:
    if value < 0:
        return f"INT32_C({value})"
    return f"INT32_C({value})"


def generate_c_header(metadata: Dict[str, object]) -> str:
    fc1 = metadata["layers"]["fc1"]
    fc2 = metadata["layers"]["fc2"]

    fc1_words = fc1["packed_weight_words"]
    fc2_words = fc2["packed_weight_words"]
    fc1_biases = fc1["bias_int32"]
    fc2_biases = fc2["bias_int32"]

    fc1_count = sum(len(group["packed_words"]) for group in fc1_words.values())
    fc2_count = sum(len(group["packed_words"]) for group in fc2_words.values())

    if fc1_count != 4 * 784:
        raise ValueError(f"Expected 3136 FC1 packed words, found {fc1_count}")
    if fc2_count != 3 * 16:
        raise ValueError(f"Expected 48 FC2 packed words, found {fc2_count}")
    if len(fc1_biases) != 16 or len(fc2_biases) != 10:
        raise ValueError("Unexpected bias counts")

    fc1_weight_words: List[int] = []
    for group_name in ("outputs_0_3", "outputs_4_7", "outputs_8_11", "outputs_12_15"):
        fc1_weight_words.extend(fc1_words[group_name]["packed_words"])

    fc2_weight_words: List[int] = []
    for group_name in ("outputs_0_3", "outputs_4_7", "outputs_8_9"):
        fc2_weight_words.extend(fc2_words[group_name]["packed_words"])

    input_scale = float(metadata["input_quantization"]["scale"])
    hidden_scale = float(fc1["activation_scale_hidden"])
    output_scale = float(fc2["output_logit_scale"])

    lines = [
        "// Auto-generated by sw/model/export_mnist_int8.py",
        "// Source metadata: sw/model/exports/mnist_int8/mnist_mlp_int8.json",
        "#ifndef MNIST_MODEL_DATA_H",
        "#define MNIST_MODEL_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        "#define MNIST_INPUT_DIM   784U",
        "#define MNIST_HIDDEN_DIM  16U",
        "#define MNIST_OUTPUT_DIM  10U",
        "#define MNIST_ARRAY_N     4U",
        "#define MNIST_HIDDEN_TILE_COUNT 4U",
        "#define MNIST_HIDDEN_TILE_LEN   196U",
        "#define MNIST_OUTPUT_K_LEN      16U",
        "#define MNIST_FC1_WEIGHT_WORDS  3136U",
        "#define MNIST_FC2_WEIGHT_WORDS  48U",
        "",
        f"#define MNIST_INPUT_SCALE {input_scale:.10g}F",
        f"#define MNIST_HIDDEN_SHIFT {int(fc1['shift'])}U",
        f"#define MNIST_HIDDEN_SCALE {hidden_scale:.10g}F",
        f"#define MNIST_OUTPUT_SHIFT {int(fc2['shift'])}U",
        f"#define MNIST_OUTPUT_SCALE {output_scale:.10g}F",
        "",
        "static const uint32_t mnist_fc1_weights[MNIST_FC1_WEIGHT_WORDS] = {",
    ]

    for start in range(0, len(fc1_weight_words), 8):
        chunk = fc1_weight_words[start:start + 8]
        lines.append("    " + ", ".join(c_hex(value) for value in chunk) + ("," if start + 8 < len(fc1_weight_words) else ""))

    lines += [
        "};",
        "",
        "static const int32_t mnist_fc1_biases[MNIST_HIDDEN_DIM] = {",
        "    " + ", ".join(c_int32(value) for value in fc1_biases),
        "};",
        "",
        "static const uint32_t mnist_fc2_weights[MNIST_FC2_WEIGHT_WORDS] = {",
    ]

    lines.append("    " + ", ".join(c_hex(value) for value in fc2_weight_words) + ",")

    lines += [
        "};",
        "",
        "static const int32_t mnist_fc2_biases[MNIST_OUTPUT_DIM] = {",
        "    " + ", ".join(c_int32(value) for value in fc2_biases),
        "};",
        "",
        "typedef char mnist_fc1_weight_count_check[(sizeof(mnist_fc1_weights) / sizeof(mnist_fc1_weights[0]) == MNIST_FC1_WEIGHT_WORDS) ? 1 : -1];",
        "typedef char mnist_fc1_bias_count_check[(sizeof(mnist_fc1_biases) / sizeof(mnist_fc1_biases[0]) == MNIST_HIDDEN_DIM) ? 1 : -1];",
        "typedef char mnist_fc2_weight_count_check[(sizeof(mnist_fc2_weights) / sizeof(mnist_fc2_weights[0]) == MNIST_FC2_WEIGHT_WORDS) ? 1 : -1];",
        "typedef char mnist_fc2_bias_count_check[(sizeof(mnist_fc2_biases) / sizeof(mnist_fc2_biases[0]) == MNIST_OUTPUT_DIM) ? 1 : -1];",
        "",
        "#endif // MNIST_MODEL_DATA_H",
        "",
    ]
    return "\n".join(lines)


def header_from_json(json_path: Path, header_path: Path) -> None:
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    header = generate_c_header(metadata)
    header_path.parent.mkdir(parents=True, exist_ok=True)
    header_path.write_text(header, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained MNIST MLP to INT8 hardware JSON")
    parser.add_argument("--checkpoint", type=Path, default=Path("sw/model/checkpoints/mnist_mlp.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("sw/model/exports/mnist_int8"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--header-from-json", type=Path, default=None,
                        help="Generate a C header from an existing exporter JSON metadata file")
    parser.add_argument("--header-output", type=Path,
                        default=Path("sw/model/exports/mnist_int8/mnist_model_data.h"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.header_from_json is not None:
        try:
            header_from_json(args.header_from_json, args.header_output)
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            print(f"[ERROR] Header generation failed: {exc}", file=sys.stderr)
            return 5
        print(f"[HEADER] json={args.header_from_json} header={args.header_output}")
        return 0

    if torch is None:
        print("[ERROR] PyTorch and torchvision are required", file=sys.stderr)
        return 1
    if args.calibration_samples < 16:
        print("[ERROR] --calibration-samples must be at least 16", file=sys.stderr)
        return 2
    if args.test_samples < 1000:
        print("[ERROR] --test-samples must be at least 1000", file=sys.stderr)
        return 2

    set_seed(args.seed)
    device = torch.device("cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    try:
        train_dataset = datasets.MNIST(
            root=args.data_dir,
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.MNIST(
            root=args.data_dir,
            train=False,
            download=True,
            transform=transform,
        )
    except Exception as exc:
        print(f"[ERROR] MNIST dataset access failed: {exc}", file=sys.stderr)
        return 3

    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint.get("architecture") != {
        "input_features": 784,
        "hidden_features": 16,
        "output_features": 10,
    }:
        print("[ERROR] Checkpoint architecture is not 784-16-10", file=sys.stderr)
        return 4

    calibration_count = min(args.calibration_samples, len(train_dataset))
    calibration_generator = torch.Generator().manual_seed(args.seed)
    calibration_loader = DataLoader(
        train_dataset,
        batch_size=min(args.batch_size, calibration_count),
        shuffle=True,
        num_workers=args.num_workers,
        generator=calibration_generator,
    )

    normalized_calibration: List[torch.Tensor] = []
    float_hidden_calibration: List[torch.Tensor] = []
    float_logit_calibration: List[torch.Tensor] = []
    collected = 0

    with torch.no_grad():
        for images, _ in calibration_loader:
            take = min(images.shape[0], calibration_count - collected)
            images = images[:take].to(device)
            normalized_calibration.append(images)
            hidden = model.relu(model.fc1(images.view(take, -1)))
            logits = model.fc2(hidden)
            float_hidden_calibration.append(hidden)
            float_logit_calibration.append(logits)
            collected += take
            if collected >= calibration_count:
                break

    calibration_flat = torch.cat(normalized_calibration, dim=0).view(calibration_count, -1)
    input_scale, _ = symmetric_scale(calibration_flat)

    weight1 = model.fc1.weight.detach().cpu()
    weight2 = model.fc2.weight.detach().cpu()
    bias1 = model.fc1.bias.detach().cpu()
    bias2 = model.fc2.bias.detach().cpu()

    weight1_scale, weight1_q = symmetric_scale(weight1)
    weight2_scale, weight2_q = symmetric_scale(weight2)

    hidden_calibration = torch.cat(float_hidden_calibration, dim=0)
    logit_calibration = torch.cat(float_logit_calibration, dim=0)

    hidden_calibration_scale = float(hidden_calibration.abs().max().item()) / 127.0
    logit_calibration_scale = float(logit_calibration.abs().max().item()) / 127.0

    shift1 = choose_shift(input_scale * weight1_scale, hidden_calibration_scale)
    hidden_activation_scale = input_scale * weight1_scale * (1 << shift1)

    bias1_int32 = [
        round_int(float(bias1[out].item()) / (input_scale * weight1_scale))
        for out in range(16)
    ]

    shift2 = choose_shift(hidden_activation_scale * weight2_scale, logit_calibration_scale)
    output_logit_scale = hidden_activation_scale * weight2_scale * (1 << shift2)

    bias2_int32 = [
        round_int(float(bias2[out].item()) / (hidden_activation_scale * weight2_scale))
        for out in range(10)
    ]

    test_count = min(args.test_samples, len(test_dataset))
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    float_correct = 0
    quantized_correct = 0
    agreement = 0
    float_count = 0
    test_input_q_parts: List[torch.Tensor] = []
    calibration_hidden_q_parts: List[torch.Tensor] = []
    test_hidden_q_parts: List[torch.Tensor] = []
    test_label_parts: List[torch.Tensor] = []
    max_logit_error = 0.0

    hidden_acc_min = 0
    hidden_acc_max = 0
    output_acc_min = 0
    output_acc_max = 0

    with torch.no_grad():
        for images, labels in test_loader:
            take = min(images.shape[0], test_count - float_count)
            if take <= 0:
                break
            images = images[:take].to(device)
            labels = labels[:take].to(device)

            flat = images.view(take, -1)
            float_logits = model(flat)

            input_q = torch.clamp(torch.round(flat / input_scale), -127, 127).to(torch.int8)
            test_input_q_parts.append(input_q.cpu())
            test_label_parts.append(labels.cpu())

            hidden_q_parts: List[torch.Tensor] = []
            layer_hidden_acc_min = 0
            layer_hidden_acc_max = 0
            for group_start in range(0, 16, ARRAY_N):
                group_end = min(16, group_start + ARRAY_N)
                group_weight = weight1_q[group_start:group_end]
                group_bias = bias1_int32[group_start:group_end]

                hidden_part = torch.zeros((take, group_end - group_start), dtype=torch.int8)
                for batch_start in range(0, take, ARRAY_N):
                    batch_end = min(take, batch_start + ARRAY_N)
                    batch_q = input_q[batch_start:batch_end]
                    quantized, acc_min, acc_max = quantized_hidden_batch(
                        batch_q,
                        group_weight,
                        group_bias,
                        shift1,
                    )
                    hidden_part[batch_start:batch_end] = quantized
                    layer_hidden_acc_min = min(layer_hidden_acc_min, acc_min)
                    layer_hidden_acc_max = max(layer_hidden_acc_max, acc_max)

                hidden_q_parts.append(hidden_part)

            hidden_q = torch.cat(hidden_q_parts, dim=1)
            test_hidden_q_parts.append(hidden_q.cpu())

            output_q = torch.zeros((take, 10), dtype=torch.int8)
            layer_output_acc_min = 0
            layer_output_acc_max = 0
            for group_start in range(0, 10, ARRAY_N):
                group_end = min(10, group_start + ARRAY_N)
                group_weight = weight2_q[group_start:group_end]
                padded_weight = torch.zeros((ARRAY_N, 16), dtype=torch.int8)
                padded_weight[:group_end - group_start] = group_weight
                padded_bias = [0] * ARRAY_N
                for local, output in enumerate(range(group_start, group_end)):
                    padded_bias[local] = bias2_int32[output]

                quantized, acc_min, acc_max = quantized_output_batch(
                    hidden_q,
                    padded_weight,
                    padded_bias,
                    shift2,
                )
                output_q[:, group_start:group_end] = quantized[:, :group_end - group_start]
                layer_output_acc_min = min(layer_output_acc_min, acc_min)
                layer_output_acc_max = max(layer_output_acc_max, acc_max)

            hidden_acc_min = min(hidden_acc_min, layer_hidden_acc_min)
            hidden_acc_max = max(hidden_acc_max, layer_hidden_acc_max)
            output_acc_min = min(output_acc_min, layer_output_acc_min)
            output_acc_max = max(output_acc_max, layer_output_acc_max)

            float_predictions = float_logits.argmax(dim=1)
            quantized_predictions = output_q.argmax(dim=1)

            float_correct += int((float_predictions == labels).sum().item())
            quantized_correct += int((quantized_predictions == labels).sum().item())
            agreement += int((float_predictions == quantized_predictions).sum().item())

            dequantized_logits = output_q.to(torch.float32) * output_logit_scale
            batch_error = float((dequantized_logits - float_logits).abs().max().item())
            max_logit_error = max(max_logit_error, batch_error)

            float_count += take

    weight1_po_scales = per_output_scales(weight1)
    weight2_po_scales = per_output_scales(weight2)
    weight1_po_q = [
        symmetric_scale(weight1[out])[1].tolist()
        for out in range(weight1.shape[0])
    ]
    weight2_po_q = [
        symmetric_scale(weight2[out])[1].tolist()
        for out in range(weight2.shape[0])
    ]

    bias1_range = {
        "min": min(bias1_int32),
        "max": max(bias1_int32),
        "fits_int32": all(INT32_MIN <= value <= INT32_MAX for value in bias1_int32),
    }
    bias2_range = {
        "min": min(bias2_int32),
        "max": max(bias2_int32),
        "fits_int32": all(INT32_MIN <= value <= INT32_MAX for value in bias2_int32),
    }

    weight1_values = weight1_q.numpy().tolist()
    weight2_values = weight2_q.numpy().tolist()

    calibration_input_q = torch.clamp(
        torch.round(calibration_flat / input_scale), -127, 127
    ).to(torch.int8)
    packed_calibration_activation = pack_activation_words(calibration_input_q)

    calibration_hidden_parts: List[torch.Tensor] = []
    for batch_start in range(0, calibration_count, ARRAY_N):
        batch_end = min(calibration_count, batch_start + ARRAY_N)
        batch_q = calibration_input_q[batch_start:batch_end]
        batch_hidden_parts: List[torch.Tensor] = []
        for group_start in range(0, 16, ARRAY_N):
            group_end = min(16, group_start + ARRAY_N)
            quantized, _, _ = quantized_hidden_batch(
                batch_q,
                weight1_q[group_start:group_end],
                bias1_int32[group_start:group_end],
                shift1,
            )
            batch_hidden_parts.append(quantized)
        calibration_hidden_parts.append(torch.cat(batch_hidden_parts, dim=1))
    calibration_hidden_q = torch.cat(calibration_hidden_parts, dim=0)
    packed_fc2_calibration_activation = pack_hidden_activation_words(calibration_hidden_q, hidden_activation_scale)

    test_input_q = torch.cat(test_input_q_parts, dim=0)
    packed_test_activation = pack_activation_words(test_input_q)
    test_hidden_q = torch.cat(test_hidden_q_parts, dim=0)
    packed_fc2_test_activation = pack_hidden_activation_words(test_hidden_q, hidden_activation_scale)

    hidden_packed: Dict[str, object] = {}
    for group_start in range(0, 16, ARRAY_N):
        group_end = min(16, group_start + ARRAY_N)
        packed_words: List[int] = []
        for k in range(784):
            lanes = [int(weight1_q[out, k].item()) for out in range(group_start, group_end)]
            lanes += [0] * (ARRAY_N - len(lanes))
            packed_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))
        hidden_packed[f"outputs_{group_start}_{group_end - 1}"] = {
            "k_dimension": 784,
            "packed_words": packed_words,
        }

    output_packed: Dict[str, object] = {}
    for group_start in range(0, 10, ARRAY_N):
        group_end = min(10, group_start + ARRAY_N)
        packed_words: List[int] = []
        for k in range(16):
            lanes = [int(weight2_q[out, k].item()) for out in range(group_start, group_end)]
            lanes += [0] * (ARRAY_N - len(lanes))
            packed_words.append(pack_i8x4(lanes[0], lanes[1], lanes[2], lanes[3]))
        output_packed[f"outputs_{group_start}_{group_end - 1}"] = {
            "k_dimension": 16,
            "packed_words": packed_words,
        }

    hidden_acc_in_range = INT32_MIN <= hidden_acc_min and hidden_acc_max <= INT32_MAX
    output_acc_in_range = INT32_MIN <= output_acc_min and output_acc_max <= INT32_MAX

    metadata = {
        "format_version": 1,
        "exporter": "sw/model/export_mnist_int8.py",
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "model": {
            "architecture": [784, 16, 10],
            "checkpoint_architecture": checkpoint["architecture"],
            "flatten": True,
        },
        "hardware": {
            "ARRAY_N": ARRAY_N,
            "DATA_W": DATA_W,
            "ACC_W": ACC_W,
            "SPAD_DEPTH": SPAD_DEPTH,
            "spad_fits": True,
            "instruction_contract": ["CFG", "LD_W", "LD_A", "EXEC", "READ", "BIAS_WR"],
        },
        "quantization_equations": {
            "symmetric_scale": "s = max(abs(tensor)) / 127 for max(abs(tensor)) > 0, else 1",
            "weight_quantization": "q = clip(round(w / s_w), -127, 127)",
            "input_quantization": "q_x = clip(round(x / s_x), -127, 127), zero_point = 0",
            "accumulator_units_bias": "b_i32 = round(b_float / (s_x * s_w))",
            "hidden_post_process": "q_hidden = clamp(ReLU((acc + b_i32) >> shift1), -128, 127)",
            "output_post_process": "q_output = clamp((acc + b_i32) >> shift2, -128, 127)",
            "dequantized_activation_scale_hidden": "s_hidden = s_x * s_w1 * 2**shift1",
            "dequantized_output_scale": "s_output = s_hidden * s_w2 * 2**shift2",
        },
        "input_quantization": {
            "normalization": {"mean": 0.1307, "std": 0.3081},
            "zero_point": 0,
            "scale": input_scale,
            "range": {"min": -127, "max": 127},
            "calibration_samples": calibration_count,
            "calibration_source": "deterministically shuffled torchvision MNIST train split",
            "packing_order": "{A[3][k],A[2][k],A[1][k],A[0][k]}",
            "packed_calibration": packed_calibration_activation,
            "packed_test": packed_test_activation,
        },
        "layers": {
            "fc1": {
                "dimensions": {"in": 784, "out": 16},
                "weight_scale_common": weight1_scale,
                "per_output_weight_scales": weight1_po_scales,
                "per_output_weight_int8": weight1_po_q,
                "weight_int8": weight1_values,
                "bias_float": [float(value) for value in bias1.tolist()],
                "bias_int32": bias1_int32,
                "activation_scale_hidden": hidden_activation_scale,
                "shift": shift1,
                "relu": True,
                "k_dimension_words": 784,
                "words_per_k_tile": 196,
                "number_of_k_tiles": 4,
                "tile_schedule": make_hidden_output_group_schedule(packed_calibration_activation, packed_test_activation),
                "packed_weight_words": hidden_packed,
            },
            "fc2": {
                "dimensions": {"in": 16, "out": 10},
                "weight_scale_common": weight2_scale,
                "per_output_weight_scales": weight2_po_scales,
                "per_output_weight_int8": weight2_po_q,
                "weight_int8": weight2_values,
                "bias_float": [float(value) for value in bias2.tolist()],
                "bias_int32": bias2_int32,
                "output_logit_scale": output_logit_scale,
                "shift": shift2,
                "relu": False,
                "k_dimension_words": 16,
                "words_per_k_tile": 16,
                "number_of_k_tiles": 1,
                "tile_schedule": make_output_output_group_schedule(packed_fc2_calibration_activation, packed_fc2_test_activation),
                "packed_weight_words": output_packed,
                "packed_hidden_activation_calibration": packed_fc2_calibration_activation,
                "packed_hidden_activation_test": packed_fc2_test_activation,
            },
        },
        "parameter_ranges": {
            "input_q": {"min": -127, "max": 127},
            "fc1_weight_q": tensor_range(weight1_q),
            "fc2_weight_q": tensor_range(weight2_q),
            "bias1_int32": bias1_range,
            "bias2_int32": bias2_range,
        },
        "hardware_limitations": {
            "per_output_weight_scales_not_executable": (
                "The RTL post-process applies one common CFG quantization shift and no per-lane scale. "
                "Per-output weight scales are exported for analysis, while executable weights use common per-tensor scales."
            ),
            "required_future_rtl_change": (
                "Per-output requantization multipliers and channel-specific shifts or a fixed-point scale pipeline "
                "would be required for exact per-output-scale weight quantization."
            ),
            "exact_bit_equivalence_claim": False,
        },
    }

    assert_schedule_contract(metadata)

    report = {
        "format_version": 1,
        "exporter": "sw/model/export_mnist_int8.py",
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "dataset": {
            "name": "MNIST",
            "train_samples": len(train_dataset),
            "test_samples_requested": args.test_samples,
            "test_samples_evaluated": float_count,
            "calibration_samples": calibration_count,
            "test_split": "official torchvision MNIST train=False",
        },
        "reference_results": {
            "floating_point_accuracy": float_correct / float_count,
            "floating_point_correct": float_correct,
            "quantized_accuracy": quantized_correct / float_count,
            "quantized_correct": quantized_correct,
            "prediction_agreement": agreement / float_count,
            "predictions_agreed": agreement,
            "maximum_absolute_logit_error": max_logit_error,
        },
        "quantization_parameters": {
            "input_scale": input_scale,
            "fc1_weight_scale_common": weight1_scale,
            "fc1_shift": shift1,
            "hidden_activation_scale": hidden_activation_scale,
            "fc2_weight_scale_common": weight2_scale,
            "fc2_shift": shift2,
            "output_logit_scale": output_logit_scale,
        },
        "bias_and_overflow": {
            "bias1_int32_range": bias1_range,
            "bias2_int32_range": bias2_range,
            "hidden_accumulator_range": {"min": hidden_acc_min, "max": hidden_acc_max},
            "output_accumulator_range": {"min": output_acc_min, "max": output_acc_max},
            "hidden_accumulator_fits_int32": hidden_acc_in_range,
            "output_accumulator_fits_int32": output_acc_in_range,
        },
        "activation_layout": {
            "calibration": {
                "layout_name": packed_calibration_activation["layout_name"],
                "batch_group_count": packed_calibration_activation["batch_group_count"],
                "words_per_group": packed_calibration_activation["words_per_group"],
                "bytes_per_group": packed_calibration_activation["bytes_per_group"],
                "total_bytes": packed_calibration_activation["total_bytes"],
            },
            "test": {
                "layout_name": packed_test_activation["layout_name"],
                "batch_group_count": packed_test_activation["batch_group_count"],
                "words_per_group": packed_test_activation["words_per_group"],
                "bytes_per_group": packed_test_activation["bytes_per_group"],
                "total_bytes": packed_test_activation["total_bytes"],
            },
        },
            "fc2_hidden_calibration": {
                "layout_name": packed_fc2_calibration_activation["layout_name"],
                "batch_group_count": packed_fc2_calibration_activation["batch_group_count"],
                "words_per_group": packed_fc2_calibration_activation["words_per_group"],
                "bytes_per_group": packed_fc2_calibration_activation["bytes_per_group"],
                "total_bytes": packed_fc2_calibration_activation["total_bytes"],
                "zero_padding_count": packed_fc2_calibration_activation["padding_count"],
            },
            "fc2_hidden_test": {
                "layout_name": packed_fc2_test_activation["layout_name"],
                "batch_group_count": packed_fc2_test_activation["batch_group_count"],
                "words_per_group": packed_fc2_test_activation["words_per_group"],
                "bytes_per_group": packed_fc2_test_activation["bytes_per_group"],
                "total_bytes": packed_fc2_test_activation["total_bytes"],
                "zero_padding_count": packed_fc2_test_activation["padding_count"],
            },
        "hardware_fit": {
            "array_n": ARRAY_N,
            "data_w": DATA_W,
            "acc_w": ACC_W,
            "spad_depth": SPAD_DEPTH,
            "hidden_k_dimension_words": 784,
            "hidden_words_per_k_tile": 196,
            "hidden_k_tile_count": 4,
            "hidden_dma_word_count_per_tile": 196,
            "output_k_dimension_words": 16,
            "output_words_per_k_tile": 16,
            "output_k_tile_count": 1,
            "largest_dma_words_per_transfer": 196,
            "activation_layout_name": "batch-group-major",
            "activation_words_per_batch_group": 784,
            "activation_bytes_per_batch_group": 784 * 4,
            "activation_external_byte_offset_formula": "(batch_group_index * 784 + k_start) * 4",
            "spad_depth_enough": 196 <= SPAD_DEPTH,
            "dma_interface_32_bit": True,
            "incomplete_output_group_count": 1,
            "incomplete_output_group_size": 2,
        },
        "limitation": (
            "Python quantized-reference experiment only. No hardware accuracy result is claimed. "
            "The common-shift model may not exactly reproduce per-output floating-point scales."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "mnist_mlp_int8.json"
    report_path = args.output_dir / "mnist_mlp_int8_report.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[EXPORT] checkpoint={args.checkpoint} "
        f"metadata={metadata_path} report={report_path}"
    )
    print(
        f"[FLOAT] accuracy={float_correct / float_count:.6%} "
        f"quantized_accuracy={quantized_correct / float_count:.6%} "
        f"agreement={agreement / float_count:.6%} "
        f"max_logit_error={max_logit_error:.8f}"
    )
    print(
        f"[PARAM] input_scale={input_scale:.10f} "
        f"shift1={shift1} shift2={shift2} "
        f"bias1_range=[{bias1_range['min']},{bias1_range['max']}] "
        f"bias2_range=[{bias2_range['min']},{bias2_range['max']}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
