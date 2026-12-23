/* ===========================================================================
 * File        : sw/baremetal/tinyml_main.c
 * Project     : RISC-V RoCC AI Coprocessor
 * Description : Generic bare-metal RV32 firmware that runs the real
 *               784->16->10 TinyML network through the Rocket Chip + RoCC
 *               accelerator SoC.  Parameterized by the DATASET compile-time
 *               macro:
 *                 0 = MNIST, 1 = Fashion-MNIST, 2 = KMNIST
 *
 *   - Configures the accelerator (CFG) and per-column biases (BIAS_WR)
 *   - Loads weights and activations via real RoCC LD_W / LD_A (HellaCache DMA)
 *   - Executes FC1 and FC2 via RoCC EXEC
 *   - Reads outputs via RoCC READ
 *   - Compares predictions to true labels and reports correctness through
 *     the tohost interface (tohost = 1 => PASS; correct count is reported
 *     via a binary-search driver over DATASET_THRESHOLD).
 *
 * Build (RV32):
 *   riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -static -nostdlib \
 *       -ffreestanding -nostartfiles -T linker.ld \
 *       -DDATASET=N \
 *       -I <model_exports_dir> -I <firmware_dir> \
 *       crt0.S tinyml_main.c -o tinyml_<dataset>.elf -lgcc
 * =========================================================================== */

#include <stdint.h>
#include "rocc.h"

/* pack four INT8 bytes lane0=byte0 ... lane3=byte3 (little-endian). */
static inline uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t)(uint8_t)b0) |
           ((uint32_t)(uint8_t)b1 << 8) |
           ((uint32_t)(uint8_t)b2 << 16) |
           ((uint32_t)(uint8_t)b3 << 24);
}

/* ---------------------------------------------------------------- dataset selection */
#ifndef DATASET
#define DATASET 0
#endif

#if DATASET == 0
/* MNIST */
#include "mnist_model_data.h"
#include "mnist_data.h"
#define DS_INPUT_DIM        MNIST_INPUT_DIM
#define DS_HIDDEN_DIM       MNIST_HIDDEN_DIM
#define DS_OUTPUT_DIM       MNIST_OUTPUT_DIM
#define DS_ARRAY_N          MNIST_ARRAY_N
#define DS_HIDDEN_TILE_LEN  MNIST_HIDDEN_TILE_LEN
#define DS_OUTPUT_K_LEN     MNIST_OUTPUT_K_LEN
#define DS_HIDDEN_SHIFT     MNIST_HIDDEN_SHIFT
#define DS_OUTPUT_SHIFT     MNIST_OUTPUT_SHIFT
#define DS_FC1_WEIGHTS      mnist_fc1_weights
#define DS_FC1_BIASES       mnist_fc1_biases
#define DS_FC2_WEIGHTS      mnist_fc2_weights
#define DS_FC2_BIASES       mnist_fc2_biases
#define DS_TEST_IMAGES      mnist_test_images
#define DS_TEST_LABELS      mnist_test_labels
#define DS_DATA_SAMPLE_COUNT MNIST_DATA_SAMPLE_COUNT
#define DS_DATA_PADDING_COUNT MNIST_DATA_PADDING_COUNT
#define DS_DATA_BATCH_GROUP_COUNT MNIST_DATA_BATCH_GROUP_COUNT
#define DS_DATA_WORDS_PER_GROUP MNIST_DATA_WORDS_PER_GROUP
#elif DATASET == 1
/* Fashion-MNIST */
#include "fashion-mnist_model_data.h"
#include "fashion-mnist_data.h"
#define DS_INPUT_DIM        FASHION_MNIST_INPUT_DIM
#define DS_HIDDEN_DIM       FASHION_MNIST_HIDDEN_DIM
#define DS_OUTPUT_DIM       FASHION_MNIST_OUTPUT_DIM
#define DS_ARRAY_N          FASHION_MNIST_ARRAY_N
#define DS_HIDDEN_TILE_LEN  FASHION_MNIST_HIDDEN_TILE_LEN
#define DS_OUTPUT_K_LEN     FASHION_MNIST_OUTPUT_K_LEN
#define DS_HIDDEN_SHIFT     FASHION_MNIST_HIDDEN_SHIFT
#define DS_OUTPUT_SHIFT     FASHION_MNIST_OUTPUT_SHIFT
#define DS_FC1_WEIGHTS      fashion_mnist_fc1_weights
#define DS_FC1_BIASES       fashion_mnist_fc1_biases
#define DS_FC2_WEIGHTS      fashion_mnist_fc2_weights
#define DS_FC2_BIASES       fashion_mnist_fc2_biases
#define DS_TEST_IMAGES      fashion_mnist_test_images
#define DS_TEST_LABELS      fashion_mnist_test_labels
#define DS_DATA_SAMPLE_COUNT FASHION_MNIST_DATA_SAMPLE_COUNT
#define DS_DATA_PADDING_COUNT FASHION_MNIST_DATA_PADDING_COUNT
#define DS_DATA_BATCH_GROUP_COUNT FASHION_MNIST_DATA_BATCH_GROUP_COUNT
#define DS_DATA_WORDS_PER_GROUP FASHION_MNIST_DATA_WORDS_PER_GROUP
#elif DATASET == 2
/* KMNIST */
#include "kmnist_model_data.h"
#include "kmnist_data.h"
#define DS_INPUT_DIM        KMNIST_INPUT_DIM
#define DS_HIDDEN_DIM       KMNIST_HIDDEN_DIM
#define DS_OUTPUT_DIM       KMNIST_OUTPUT_DIM
#define DS_ARRAY_N          KMNIST_ARRAY_N
#define DS_HIDDEN_TILE_LEN  KMNIST_HIDDEN_TILE_LEN
#define DS_OUTPUT_K_LEN     KMNIST_OUTPUT_K_LEN
#define DS_HIDDEN_SHIFT     KMNIST_HIDDEN_SHIFT
#define DS_OUTPUT_SHIFT     KMNIST_OUTPUT_SHIFT
#define DS_FC1_WEIGHTS      kmnist_fc1_weights
#define DS_FC1_BIASES       kmnist_fc1_biases
#define DS_FC2_WEIGHTS      kmnist_fc2_weights
#define DS_FC2_BIASES       kmnist_fc2_biases
#define DS_TEST_IMAGES      kmnist_test_images
#define DS_TEST_LABELS      kmnist_test_labels
#define DS_DATA_SAMPLE_COUNT KMNIST_DATA_SAMPLE_COUNT
#define DS_DATA_PADDING_COUNT KMNIST_DATA_PADDING_COUNT
#define DS_DATA_BATCH_GROUP_COUNT KMNIST_DATA_BATCH_GROUP_COUNT
#define DS_DATA_WORDS_PER_GROUP KMNIST_DATA_WORDS_PER_GROUP
#else
#error "Invalid DATASET value (0=MNIST, 1=Fashion-MNIST, 2=KMNIST)"
#endif

/* ---------------------------------------------------------------- addresses */
/* All model / data symbols live in DDR (linked at 0x80000000), so their symbol
 * addresses are the 32-bit physical byte addresses the RoCC DMA reads.        */
#define FC1_W_BASE  ((const void *)&DS_FC1_WEIGHTS[0])
#define FC1_A_BASE  ((const void *)&DS_TEST_IMAGES[0])
#define FC2_W_BASE  ((const void *)&DS_FC2_WEIGHTS[0])

/* FC2 activation buffer in DDR (.bss). One batch group = 4 samples x 16 K. */
#define FC2_MAX_GROUPS 250          /* 1000 samples / 4 */
#define FC2_BUF_WORDS  (FC2_MAX_GROUPS * DS_OUTPUT_K_LEN)
static uint32_t fc2_input_buf[FC2_BUF_WORDS];

/* Hidden activations for one batch group: [sample][16]. */
static int8_t hidden[DS_ARRAY_N][DS_HIDDEN_DIM];

/* ---------------------------------------------------------------- helpers */
static inline void tohost_pass(void) {
    *(volatile uint32_t *)0x80001000U = 1U;
}

static inline uint32_t pack_hidden_word(const int8_t h[DS_ARRAY_N][DS_HIDDEN_DIM],
                                        int sample_offset, int k) {
    /* word k = { sample0[k], sample1[k], sample2[k], sample3[k] }; byte r = row r. */
    return pack_i8x4(
        h[sample_offset + 0][k], h[sample_offset + 1][k],
        h[sample_offset + 2][k], h[sample_offset + 3][k]);
}

static inline void unpack_row(int8_t dst[DS_ARRAY_N], uint32_t packed) {
    for (int lane = 0; lane < DS_ARRAY_N; lane++) {
        dst[lane] = (int8_t)((packed >> (lane * 8)) & 0xFFu);
    }
}

static inline int8_t argmax10(const int8_t logits[DS_OUTPUT_DIM]) {
    int8_t best = 0;
    for (int o = 1; o < DS_OUTPUT_DIM; o++) {
        if (logits[o] > logits[best]) best = (int8_t)o;
    }
    return best;
}

/* ---------------------------------------------------------------- FC1 */
/* FC1: 784 -> 16. Four output groups, four 196-word K tiles per group. */
static void run_fc1(int group_index,          /* batch group index (0,1,2,...) */
                    int out_group)            /* output column group (0,4,8,12) */
{
    int gindex = out_group / 4;              /* 0..3 */

    for (int tile = 0; tile < 4; tile++) {
        uint32_t k_start = (uint32_t)tile * DS_HIDDEN_TILE_LEN;
        int clear = (tile == 0) ? 1 : 0;

        rocc_ai_cfg(DS_HIDDEN_TILE_LEN, 1, (uint8_t)clear, DS_HIDDEN_SHIFT, 0);
        /* Activations are batch-group-major: group g starts at words g*784. */
        rocc_ai_ld_w((const void *)&DS_FC1_WEIGHTS[gindex * DS_INPUT_DIM + k_start], 0U, DS_HIDDEN_TILE_LEN);
        rocc_ai_ld_a((const void *)&DS_TEST_IMAGES[group_index * DS_INPUT_DIM + k_start], 0U, DS_HIDDEN_TILE_LEN);

        if (tile == 3) {
            /* Bias applied exactly once, before the final execution. */
            for (int lane = 0; lane < DS_ARRAY_N; lane++) {
                rocc_bias_write((uint8_t)lane, DS_FC1_BIASES[out_group + lane]);
            }
        }
        rocc_ai_exec(0U, 0U, DS_HIDDEN_TILE_LEN);
    }

    /* Read back the four output columns for each of the four samples. */
    for (int sample = 0; sample < DS_ARRAY_N; sample++) {
        uint32_t packed = rocc_ai_read((uint8_t)sample);
        int8_t row[DS_ARRAY_N];
        unpack_row(row, packed);
        for (int lane = 0; lane < DS_ARRAY_N; lane++) {
            hidden[sample][out_group + lane] = row[lane];
        }
    }
}

/* ---------------------------------------------------------------- FC2 */
/* FC2: 16 -> 10. Three output groups (0-3, 4-7, 8-9). Last group padded. */
static void run_fc2(int8_t logits[DS_ARRAY_N][DS_OUTPUT_DIM], int real_count) {
    /* Pack hidden activations once; reuse across the three output groups. */
    for (int k = 0; k < DS_OUTPUT_K_LEN; k++) {
        fc2_input_buf[k] = pack_hidden_word(hidden, 0, k);
    }
    rocc_ai_ld_a((const void *)&fc2_input_buf[0], 0U, DS_OUTPUT_K_LEN);

    for (int g = 0; g < DS_OUTPUT_DIM; g += DS_ARRAY_N) {
        int gindex = g / 4;
        int rc = (g + DS_ARRAY_N <= DS_OUTPUT_DIM) ? DS_ARRAY_N
                                                   : (DS_OUTPUT_DIM - g);

        rocc_ai_cfg(DS_OUTPUT_K_LEN, 0, 1, DS_OUTPUT_SHIFT, 0);
        rocc_ai_ld_w((const void *)&DS_FC2_WEIGHTS[gindex * DS_OUTPUT_K_LEN], 0U, DS_OUTPUT_K_LEN);
        /* activations already resident in A_BANK scratchpad (reused) */

        for (int lane = 0; lane < DS_ARRAY_N; lane++) {
            int32_t bias = (lane < rc) ? DS_FC2_BIASES[g + lane] : 0;
            rocc_bias_write((uint8_t)lane, bias);
        }
        rocc_ai_exec(0U, 0U, DS_OUTPUT_K_LEN);

        for (int sample = 0; sample < real_count; sample++) {
            uint32_t packed = rocc_ai_read((uint8_t)sample);
            int8_t row[DS_ARRAY_N];
            unpack_row(row, packed);
            for (int lane = 0; lane < rc; lane++) {
                logits[sample][g + lane] = row[lane];
            }
        }
    }
}

/* ---------------------------------------------------------------- main */
int main(void) {
    int num_samples = (int)DS_DATA_SAMPLE_COUNT;
    int padding = (int)DS_DATA_PADDING_COUNT;
    int num_groups = (num_samples + padding) / DS_ARRAY_N;

    uint64_t t_total = rocc_rdcycle();
    int correct = 0;

    for (int g = 0; g < num_groups; g++) {
        int sample_start = g * DS_ARRAY_N;
        int real_in_group = (sample_start + DS_ARRAY_N <= num_samples)
                                ? DS_ARRAY_N
                                : (num_samples - sample_start);

        /* FC1 for this batch group (all 4 output groups). */
        for (int out_group = 0; out_group < DS_HIDDEN_DIM; out_group += DS_ARRAY_N) {
            run_fc1(g, out_group);
        }

        /* FC2 for this batch group. */
        int8_t logits[DS_ARRAY_N][DS_OUTPUT_DIM];
        for (int s = 0; s < DS_ARRAY_N; s++)
            for (int o = 0; o < DS_OUTPUT_DIM; o++)
                logits[s][o] = 0;
        run_fc2(logits, real_in_group);

        /* Predictions vs labels for the real samples in this group. */
        for (int s = 0; s < real_in_group; s++) {
            int8_t pred = argmax10(logits[s]);
            int label = (int)DS_TEST_LABELS[sample_start + s];
            if (pred == label) {
                correct++;
            }
        }
    }
    uint64_t t_total_end = rocc_rdcycle();

    /* Reporting via tohost threshold (binary search driver). */
#ifndef DATASET_THRESHOLD
#define DATASET_THRESHOLD 0
#endif
    if (correct >= DATASET_THRESHOLD) {
        tohost_pass();
    }
    while (1) {}
    return 0;
}
