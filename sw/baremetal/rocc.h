// =============================================================================
// File        : sw/baremetal/rocc.h
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [SW] Partner B - Bare-Metal RoCC Driver & Inline Assembly
// Description : Custom RISC-V RoCC custom-0 (opcode 0x0B) .insn instruction
//               macros, packing helpers, and rdcycle timing wrappers.
// =============================================================================

#ifndef ROCC_H
#define ROCC_H

#include <stdint.h>

// Standard RISC-V custom-0 opcode (7'b0001011 = 0x0B)
#define ROCC_OPCODE_CUSTOM0 0x0B

// Custom funct7 command encodings (must match rtl/rocc_ai_accel.sv)
#define ROCC_FUNCT7_CFG     0x00
#define ROCC_FUNCT7_LD_W    0x01
#define ROCC_FUNCT7_LD_A    0x02
#define ROCC_FUNCT7_EXEC    0x03
#define ROCC_FUNCT7_READ    0x04
#define ROCC_FUNCT7_BIAS_WR 0x05

// RoCC funct3 = {xd[2], xs1[1], xs2[0]}
#define ROCC_FUNCT3_XS1_XS2     3  // 3'b011: reads rs1 & rs2, no rd writeback
#define ROCC_FUNCT3_XD_XS1      6  // 3'b110: reads rs1, writes rd

#define _ROCC_STR_IMPL(x) #x
#define _ROCC_STR(x)      _ROCC_STR_IMPL(x)

#ifdef __riscv

// Issue R-type custom-0 instruction with no rd writeback (xd = 0)
#define ROCC_CMD_NO_RD(funct7, funct3, rs1_val, rs2_val)                       \
    do {                                                                       \
        uint32_t _rs1 = (uint32_t)(rs1_val);                                   \
        uint32_t _rs2 = (uint32_t)(rs2_val);                                   \
        asm volatile(                                                          \
            ".insn r " _ROCC_STR(ROCC_OPCODE_CUSTOM0) ", "                     \
            _ROCC_STR(funct3) ", " _ROCC_STR(funct7) ", x0, %0, %1\n\t"        \
            :                                                                  \
            : "r"(_rs1), "r"(_rs2)                                             \
            : "memory");                                                       \
    } while (0)

// Issue R-type custom-0 instruction with rd writeback (xd = 1)
#define ROCC_CMD_WITH_RD(funct7, funct3, rd_out, rs1_val)                      \
    do {                                                                       \
        uint32_t _rs1 = (uint32_t)(rs1_val);                                   \
        uint32_t _rd  = 0;                                                     \
        asm volatile(                                                          \
            ".insn r " _ROCC_STR(ROCC_OPCODE_CUSTOM0) ", "                     \
            _ROCC_STR(funct3) ", " _ROCC_STR(funct7) ", %0, %1, x0\n\t"        \
            : "=r"(_rd)                                                        \
            : "r"(_rs1)                                                        \
            : "memory");                                                       \
        (rd_out) = _rd;                                                        \
    } while (0)

static inline uint64_t rocc_rdcycle(void) {
#if __riscv_xlen == 64
    uint64_t cycles;
    asm volatile("rdcycle %0" : "=r"(cycles));
    return cycles;
#else
    uint32_t lo, hi, hi2;
    do {
        asm volatile("rdcycleh %0" : "=r"(hi));
        asm volatile("rdcycle  %0" : "=r"(lo));
        asm volatile("rdcycleh %0" : "=r"(hi2));
    } while (hi != hi2);
    return ((uint64_t)hi << 32) | lo;
#endif
}

#else

// Host lint/fallback stubs when inspecting outside a RISC-V cross-compiler
#define ROCC_CMD_NO_RD(funct7, funct3, rs1_val, rs2_val)                       \
    do { (void)(funct7); (void)(funct3); (void)(rs1_val); (void)(rs2_val); } while (0)

#define ROCC_CMD_WITH_RD(funct7, funct3, rd_out, rs1_val)                      \
    do { (void)(funct7); (void)(funct3); (void)(rs1_val); (rd_out) = 0U; } while (0)

static inline uint64_t rocc_rdcycle(void) {
    return 0ULL;
}

#endif // __riscv

// -----------------------------------------------------------------------------
// High-Level RoCC AI Coprocessor Driver API
// -----------------------------------------------------------------------------

static inline void rocc_ai_cfg(uint8_t k_len, uint8_t relu_en, uint8_t clear_acc,
                               uint8_t shift, int16_t bias) {
    uint32_t rs1 = ((uint32_t)k_len) |
                   (((uint32_t)(relu_en & 0x1U)) << 8) |
                   (((uint32_t)(clear_acc & 0x1U)) << 9);
    uint32_t rs2 = ((uint32_t)(shift & 0x1FU)) |
                   (((uint32_t)(uint16_t)bias) << 16);
    ROCC_CMD_NO_RD(ROCC_FUNCT7_CFG, ROCC_FUNCT3_XS1_XS2, rs1, rs2);
}

static inline void rocc_bias_write(uint8_t column, int32_t bias) {
    uint32_t rs1 = (uint32_t)(column & 0x3U);
    uint32_t rs2 = (uint32_t)bias;
    ROCC_CMD_NO_RD(ROCC_FUNCT7_BIAS_WR, ROCC_FUNCT3_XS1_XS2, rs1, rs2);
}

static inline void rocc_ai_ld_w(const void *mem_addr, uint8_t spad_addr, uint16_t num_words) {
    uint32_t rs1 = (uint32_t)(uintptr_t)mem_addr;
    uint32_t rs2 = (((uint32_t)spad_addr) << 16) | (uint32_t)num_words;
    ROCC_CMD_NO_RD(ROCC_FUNCT7_LD_W, ROCC_FUNCT3_XS1_XS2, rs1, rs2);
}

static inline void rocc_ai_ld_a(const void *mem_addr, uint8_t spad_addr, uint16_t num_words) {
    uint32_t rs1 = (uint32_t)(uintptr_t)mem_addr;
    uint32_t rs2 = (((uint32_t)spad_addr) << 16) | (uint32_t)num_words;
    ROCC_CMD_NO_RD(ROCC_FUNCT7_LD_A, ROCC_FUNCT3_XS1_XS2, rs1, rs2);
}

static inline void rocc_ai_exec(uint8_t w_spad_base, uint8_t a_spad_base, uint8_t k_len) {
    uint32_t rs1 = (((uint32_t)w_spad_base) << 16) | (uint32_t)a_spad_base;
    uint32_t rs2 = (uint32_t)k_len;
    ROCC_CMD_NO_RD(ROCC_FUNCT7_EXEC, ROCC_FUNCT3_XS1_XS2, rs1, rs2);
}

static inline uint32_t rocc_ai_read(uint8_t out_row) {
    uint32_t resp = 0U;
    ROCC_CMD_WITH_RD(ROCC_FUNCT7_READ, ROCC_FUNCT3_XD_XS1, resp, (uint32_t)(out_row & 0x3U));
    return resp;
}

#endif // ROCC_H
