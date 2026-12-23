/* ===========================================================================
 * File        : sw/baremetal/mnist_cpu.c
 * Project     : RISC-V RoCC AI Coprocessor
 * Description : Pure scalar RISC-V RV32 software implementation of the
 *               784->16->10 MNIST MLP (INT8), for the CPU-versus-accelerator
 *               cycle comparison (Priority 4). Mirrors the accelerator's
 *               quantization exactly (common shift, per-column INT32 bias,
 *               ReLU on hidden, INT8 saturation).
 *
 *   - Loads packed weights/biases from mnist_model_data.h
 *   - Loads packed test images from mnist_data.h (batch-group-major)
 *   - Computes FC1 then FC2 in scalar INT32 accumulators
 *   - Compares predictions to labels; reports via tohost threshold mode
 *
 * Build (RV32):
 *   riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -static -nostdlib \
 *       -ffreestanding -nostartfiles -T linker.ld crt0.S mnist_cpu.c \
 *       -DMNIST_CYCLE_MODE=1 -DMNIST_CYCLE_THRESHOLD=N \
 *       -I .../mnist_int8 -I .../firmware -lgcc -o mnist_cpu.elf
 * =========================================================================== */

#include <stdint.h>
#include <stddef.h>
#include "rocc.h"
#include "uart.h"
#include "printf.c"

#include "mnist_model_data.h"
#include "mnist_data.h"

#define TO_HOST_ADDR 0x80001000U

static inline void tohost_pass(void) {
    *(volatile uint32_t *)TO_HOST_ADDR = 1U;
}

static inline uint64_t rdcycle32(void) {
    uint32_t lo, hi, hi2;
    do {
        asm volatile("rdcycleh %0" : "=r"(hi));
        asm volatile("rdcycle  %0" : "=r"(lo));
        asm volatile("rdcycleh %0" : "=r"(hi2));
    } while (hi != hi2);
    return ((uint64_t)hi << 32) | lo;
}

static inline int8_t post_hidden(int32_t acc, int32_t bias, uint8_t shift) {
    int32_t v = (acc + bias) >> shift; /* arithmetic shift on RISC-V GCC */
    if (v < 0) v = 0;                 /* ReLU */
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

static inline int8_t post_output(int32_t acc, int32_t bias, uint8_t shift) {
    int32_t v = (acc + bias) >> shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

/* Unpack one activation word: byte lane = sample `lane` at feature k. */
static inline int8_t act_lane(const uint32_t *img_base, int group_index, int k, int lane) {
    uint32_t idx = (uint32_t)group_index * 784U + (uint32_t)k;
    uint32_t w = img_base[idx];
    return (int8_t)((w >> (lane * 8)) & 0xFFu);
}

static inline int8_t w1_lane(const uint32_t *w_base, int gindex, int k, int lane) {
    uint32_t idx = (uint32_t)gindex * 784U + (uint32_t)k;
    uint32_t w = w_base[idx];
    return (int8_t)((w >> (lane * 8)) & 0xFFu);
}

static inline int8_t argmax10(const int8_t l[10]) {
    int8_t b = 0;
    for (int o = 1; o < 10; o++)
        if (l[o] > l[b]) b = o;
    return b;
}

int main(void) {
    int num_samples = (int)MNIST_DATA_SAMPLE_COUNT;
    int padding = (int)MNIST_DATA_PADDING_COUNT;
    int num_groups = (num_samples + padding) / MNIST_ARRAY_N;

    uint64_t t0 = rdcycle32();
    int correct = 0;

    /* Hidden activations for one batch group: [sample][16]. */
    int8_t hidden[MNIST_ARRAY_N][MNIST_HIDDEN_DIM];

    for (int g = 0; g < num_groups; g++) {
        /* ---------- FC1: 784 -> 16 (scalar) ---------- */
        for (int out_group = 0; out_group < MNIST_HIDDEN_DIM; out_group += MNIST_ARRAY_N) {
            int gindex = out_group / 4;
            for (int sample = 0; sample < MNIST_ARRAY_N; sample++) {
                for (int out = 0; out < MNIST_ARRAY_N; out++) {
                    int32_t acc = 0;
                    for (int k = 0; k < 784; k++) {
                        int8_t a = act_lane(mnist_test_images, g, k, sample);
                        int8_t w = w1_lane(mnist_fc1_weights, gindex, k, out);
                        acc += (int32_t)a * (int32_t)w;
                    }
                    hidden[sample][out_group + out] =
                        post_hidden(acc, mnist_fc1_biases[out_group + out], MNIST_HIDDEN_SHIFT);
                }
            }
        }

        /* ---------- FC2: 16 -> 10 (scalar) ---------- */
        int8_t logits[MNIST_ARRAY_N][MNIST_OUTPUT_DIM];
        for (int sample = 0; sample < MNIST_ARRAY_N; sample++)
            for (int o = 0; o < MNIST_OUTPUT_DIM; o++)
                logits[sample][o] = 0;

        for (int out_group = 0; out_group < MNIST_OUTPUT_DIM; out_group += MNIST_ARRAY_N) {
            int gindex = out_group / 4;
            int rc = (out_group + MNIST_ARRAY_N <= MNIST_OUTPUT_DIM)
                         ? MNIST_ARRAY_N
                         : (MNIST_OUTPUT_DIM - out_group);
            for (int sample = 0; sample < rc; sample++) {
                for (int out = 0; out < rc; out++) {
                    int32_t acc = 0;
                    for (int k = 0; k < MNIST_OUTPUT_K_LEN; k++) {
                        int8_t h = hidden[sample][k];
                        uint32_t widx = (uint32_t)gindex * 16U + (uint32_t)k;
                        uint32_t w = mnist_fc2_weights[widx];
                        int8_t wv = (int8_t)((w >> (out * 8)) & 0xFFu);
                        acc += (int32_t)h * (int32_t)wv;
                    }
                    logits[sample][out_group + out] =
                        post_output(acc, mnist_fc2_biases[out_group + out], MNIST_OUTPUT_SHIFT);
                }
            }
        }

        /* ---------- compare ---------- */
        int real_in_group = (g * MNIST_ARRAY_N + MNIST_ARRAY_N <= num_samples)
                                ? MNIST_ARRAY_N
                                : (num_samples - g * MNIST_ARRAY_N);
        for (int s = 0; s < real_in_group; s++) {
            int8_t pred = argmax10(logits[s]);
            int label = (int)mnist_test_labels[g * MNIST_ARRAY_N + s];
            if (pred == label) correct++;
        }
    }
    uint64_t t1 = rdcycle32();
    (void)t1;

#if defined(MNIST_CYCLE_MODE) && MNIST_CYCLE_MODE == 1
#ifndef MNIST_CYCLE_THRESHOLD
#define MNIST_CYCLE_THRESHOLD 0
#endif
    if ((uint64_t)(t1 - t0) >= MNIST_CYCLE_THRESHOLD) {
        tohost_pass();
    }
#else
#ifndef MNIST_THRESHOLD
#define MNIST_THRESHOLD 0
#endif
    if (correct >= MNIST_THRESHOLD) {
        tohost_pass();
    }
#endif
    while (1) {}
    return 0;
}
