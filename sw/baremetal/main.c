// =============================================================================
// File        : sw/baremetal/main.c
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [SW] Partner B - Bare-Metal Benchmark Harness
// Description : Compares pure scalar RISC-V CPU INT8 GEMM + post-processing
//               against the tightly coupled RoCC AI coprocessor using rdcycle.
// =============================================================================

#include <stdint.h>
#include <stdio.h>
#include "rocc.h"

#define TILE_N 4
#define K_LEN  4

static const int8_t A_MAT[TILE_N][K_LEN] = {
    { 2,  1, -1,  3},
    {-2,  4,  0,  1},
    { 1,  1,  1,  1},
    {-3, -1,  2,  0}
};

static const int8_t W_MAT[K_LEN][TILE_N] = {
    { 1,  2, -1,  0},
    { 0,  1,  3, -2},
    { 4, -1,  2,  1},
    {-2,  3,  0,  2}
};

static inline uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t)(uint8_t)b0      ) |
           ((uint32_t)(uint8_t)b1 <<  8) |
           ((uint32_t)(uint8_t)b2 << 16) |
           ((uint32_t)(uint8_t)b3 << 24);
}

static void cpu_matmul_int8_baseline(
    const int8_t a[TILE_N][K_LEN],
    const int8_t w[K_LEN][TILE_N],
    int16_t bias,
    uint8_t shift,
    uint8_t relu_en,
    int8_t out[TILE_N][TILE_N]
) {
    for (int r = 0; r < TILE_N; ++r) {
        for (int c = 0; c < TILE_N; ++c) {
            int32_t acc = 0;
            for (int k = 0; k < K_LEN; ++k) {
                acc += (int32_t)a[r][k] * (int32_t)w[k][c];
            }
            int32_t val = (acc + (int32_t)bias) >> shift;
            if (relu_en && val < 0) {
                val = 0;
            }
            if (val > 127) val = 127;
            if (val < -128) val = -128;
            out[r][c] = (int8_t)val;
        }
    }
}

static void rocc_matmul_int8_accel(
    const uint32_t *w_packed,
    const uint32_t *a_packed,
    int16_t bias,
    uint8_t shift,
    uint8_t relu_en,
    int8_t out[TILE_N][TILE_N]
) {
    rocc_ai_cfg(K_LEN, relu_en, 1U, shift, bias);
    rocc_ai_ld_w(w_packed, 0U, K_LEN);
    rocc_ai_ld_a(a_packed, 0U, K_LEN);
    rocc_ai_exec(0U, 0U, K_LEN);

    for (uint8_t r = 0; r < TILE_N; ++r) {
        uint32_t packed = rocc_ai_read(r);
        for (int c = 0; c < TILE_N; ++c) {
            out[r][c] = (int8_t)((packed >> (c * 8)) & 0xFFU);
        }
    }
}

int main(void) {
    uint32_t w_packed[K_LEN];
    uint32_t a_packed[K_LEN];
    int8_t cpu_out[TILE_N][TILE_N];
    int8_t rocc_out[TILE_N][TILE_N];

    const int16_t bias    = 4;
    const uint8_t shift   = 1U;
    const uint8_t relu_en = 1U;

    for (int k = 0; k < K_LEN; ++k) {
        w_packed[k] = pack_i8x4(W_MAT[k][0], W_MAT[k][1], W_MAT[k][2], W_MAT[k][3]);
        a_packed[k] = pack_i8x4(A_MAT[0][k], A_MAT[1][k], A_MAT[2][k], A_MAT[3][k]);
    }

    // 1. CPU-only scalar baseline measurement
    uint64_t t0 = rocc_rdcycle();
    cpu_matmul_int8_baseline(A_MAT, W_MAT, bias, shift, relu_en, cpu_out);
    uint64_t t1 = rocc_rdcycle();
    uint64_t cpu_cycles = t1 - t0;

    // 2. Tightly coupled RoCC coprocessor measurement
    uint64_t t2 = rocc_rdcycle();
    rocc_matmul_int8_accel(w_packed, a_packed, bias, shift, relu_en, rocc_out);
    uint64_t t3 = rocc_rdcycle();
    uint64_t rocc_cycles = t3 - t2;

    // 3. Bit-exact output verification
    int mismatches = 0;
    for (int r = 0; r < TILE_N; ++r) {
        for (int c = 0; c < TILE_N; ++c) {
            if (cpu_out[r][c] != rocc_out[r][c]) {
                ++mismatches;
            }
        }
    }

    printf("CPU Baseline Cycles : %llu\n", (unsigned long long)cpu_cycles);
    printf("RoCC Accel Cycles   : %llu\n", (unsigned long long)rocc_cycles);
    if (rocc_cycles > 0ULL) {
        printf("Speedup (integer)   : %llux\n",
               (unsigned long long)(cpu_cycles / rocc_cycles));
    }
    printf("Verification        : %s (%d mismatches)\n",
           (mismatches == 0) ? "PASS" : "FAIL", mismatches);

    return (mismatches == 0) ? 0 : 1;
}
