// =============================================================================
// File        : tb_rocc_ai_accel.cpp
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [SW] Partner B - Cycle-Accurate Verification
// Description : Verilator C++ testbench verifying RoCC command/response
//               handshakes, DMA scratchpad loads, 4x4 INT8 MAC computation,
//               scratchpad weight reuse, and fused post-processing.
// =============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <vector>

#include "Vrocc_ai_accel.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

namespace {

constexpr uint8_t FUNCT7_CFG  = 0x00;
constexpr uint8_t FUNCT7_LD_W = 0x01;
constexpr uint8_t FUNCT7_LD_A = 0x02;
constexpr uint8_t FUNCT7_EXEC = 0x03;
constexpr uint8_t FUNCT7_READ = 0x04;

inline uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(b0))      ) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) <<  8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

inline int8_t unpack_i8(uint32_t word, int lane) {
    return static_cast<int8_t>((word >> (lane * 8)) & 0xFF);
}

int8_t golden_post_process(int32_t acc, int32_t bias, uint8_t shift, bool relu_en) {
    int64_t sum = static_cast<int64_t>(acc) + static_cast<int64_t>(bias);
    int64_t shifted = sum >> shift; // Arithmetic right shift
    if (relu_en && shifted < 0) {
        shifted = 0;
    }
    if (shifted > 127) return 127;
    if (shifted < -128) return -128;
    return static_cast<int8_t>(shifted);
}

class RoCCTestbench {
public:
    RoCCTestbench(const char* vcd_path)
        : dut_(new Vrocc_ai_accel), tfp_(new VerilatedVcdC), mem_(4096, 0), cycle_(0) {
        Verilated::traceEverOn(true);
        dut_->trace(tfp_, 99);
        tfp_->open(vcd_path);

        dut_->clk            = 0;
        dut_->rst_n          = 0;
        dut_->cmd_valid      = 0;
        dut_->cmd_funct7     = 0;
        dut_->cmd_funct3     = 0;
        dut_->cmd_rs1_idx    = 0;
        dut_->cmd_rs2_idx    = 0;
        dut_->cmd_rd_idx     = 0;
        dut_->cmd_rs1_data   = 0;
        dut_->cmd_rs2_data   = 0;
        dut_->resp_ready     = 1;
        dut_->mem_req_ready  = 1;
        dut_->mem_resp_valid = 0;
        dut_->mem_resp_data  = 0;
    }

    ~RoCCTestbench() {
        tfp_->close();
        delete tfp_;
        delete dut_;
    }

    void reset(int cycles = 5) {
        dut_->rst_n = 0;
        for (int i = 0; i < cycles; ++i) {
            tick();
        }
        dut_->rst_n = 1;
        tick();
    }

    void write_mem_word(uint32_t byte_addr, uint32_t word) {
        uint32_t word_idx = byte_addr >> 2;
        if (word_idx < mem_.size()) {
            mem_[word_idx] = word;
        }
    }

    void tick() {
        // Falling edge half-cycle: combinational outputs settle before posedge
        dut_->clk = 0;
        dut_->eval();
        tfp_->dump(cycle_ * 10);

        // Sample synchronous memory request valid BEFORE the rising clock edge
        bool     req_fire = (dut_->mem_req_valid && dut_->mem_req_ready);
        uint32_t req_addr = dut_->mem_req_addr;

        // Rising edge half-cycle
        dut_->clk = 1;
        dut_->eval();
        tfp_->dump(cycle_ * 10 + 5);

        // Drive 1-cycle synchronous memory response for the next clock cycle
        if (req_fire) {
            uint32_t word_idx = (req_addr >> 2) % mem_.size();
            dut_->mem_resp_valid = 1;
            dut_->mem_resp_data  = mem_[word_idx];
        } else {
            dut_->mem_resp_valid = 0;
            dut_->mem_resp_data  = 0;
        }

        ++cycle_;
    }

    void wait_idle(int timeout = 500) {
        int waited = 0;
        while ((dut_->busy || !dut_->cmd_ready) && waited < timeout) {
            tick();
            ++waited;
        }
        if (waited >= timeout) {
            std::cerr << "[ERROR] Timeout waiting for RoCC accelerator idle!\n";
            std::exit(1);
        }
    }

    void issue_cmd(uint8_t funct7, uint8_t funct3, uint8_t rd,
                   uint32_t rs1_data, uint32_t rs2_data) {
        wait_idle();
        dut_->cmd_valid    = 1;
        dut_->cmd_funct7   = funct7;
        dut_->cmd_funct3   = funct3;
        dut_->cmd_rs1_idx  = 1;
        dut_->cmd_rs2_idx  = 2;
        dut_->cmd_rd_idx   = rd;
        dut_->cmd_rs1_data = rs1_data;
        dut_->cmd_rs2_data = rs2_data;
        tick();
        dut_->cmd_valid = 0;
    }

    void cfg(uint8_t k_len, bool relu_en, bool clear_acc, uint8_t shift, int16_t bias) {
        uint32_t rs1 = static_cast<uint32_t>(k_len) |
                       (relu_en ? (1u << 8) : 0u) |
                       (clear_acc ? (1u << 9) : 0u);
        uint32_t rs2 = (static_cast<uint32_t>(shift & 0x1F)) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(bias)) << 16);
        issue_cmd(FUNCT7_CFG, 0x3, 0, rs1, rs2);
    }

    void load_weights(uint32_t mem_addr, uint8_t spad_addr, uint16_t num_words) {
        uint32_t rs2 = (static_cast<uint32_t>(spad_addr) << 16) | num_words;
        issue_cmd(FUNCT7_LD_W, 0x3, 0, mem_addr, rs2);
        wait_idle();
    }

    void load_activations(uint32_t mem_addr, uint8_t spad_addr, uint16_t num_words) {
        uint32_t rs2 = (static_cast<uint32_t>(spad_addr) << 16) | num_words;
        issue_cmd(FUNCT7_LD_A, 0x3, 0, mem_addr, rs2);
        wait_idle();
    }

    uint64_t exec(uint8_t w_base, uint8_t a_base, uint8_t k_len) {
        uint64_t start = cycle_;
        uint32_t rs1 = (static_cast<uint32_t>(w_base) << 16) | a_base;
        issue_cmd(FUNCT7_EXEC, 0x3, 0, rs1, k_len);
        wait_idle();
        return cycle_ - start;
    }

    uint32_t read_row(uint8_t row_idx, uint8_t rd = 10) {
        issue_cmd(FUNCT7_READ, 0x6, rd, row_idx & 0x3, 0);
        int waited = 0;
        while (!dut_->resp_valid && waited < 50) {
            tick();
            ++waited;
        }
        if (!dut_->resp_valid) {
            std::cerr << "[ERROR] Timeout waiting for RoCC READ response!\n";
            std::exit(1);
        }
        uint32_t val = dut_->resp_data;
        tick();
        return val;
    }

    uint64_t cycles() const { return cycle_; }

    // Raw command drive (for negative / edge-case contract tests)
    void drive_cmd(uint8_t funct7, uint8_t funct3,
                   uint32_t rs1_data, uint32_t rs2_data) {
        dut_->cmd_valid    = 1;
        dut_->cmd_funct7   = funct7;
        dut_->cmd_funct3   = funct3;
        dut_->cmd_rs1_idx  = 1;
        dut_->cmd_rs2_idx  = 2;
        dut_->cmd_rd_idx   = 0;
        dut_->cmd_rs1_data = rs1_data;
        dut_->cmd_rs2_data = rs2_data;
    }

    void drop_cmd() {
        dut_->cmd_valid = 0;
    }

    bool is_busy() const { return dut_->busy != 0; }
    bool is_resp_valid() const { return dut_->resp_valid != 0; }
    bool is_mem_req_valid() const { return dut_->mem_req_valid != 0; }


public:
    Vrocc_ai_accel* dut_;
private:
    VerilatedVcdC*  tfp_;
    std::vector<uint32_t> mem_;
    uint64_t cycle_;
};

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const char* vcd_path = (argc > 1) ? argv[1] : "build/wave.vcd";

    RoCCTestbench tb(vcd_path);
    tb.reset();

    // -------------------------------------------------------------------------
    // Test 1: 4x4x4 INT8 MatMul + Bias + Shift + ReLU
    // A[4][4] stored column-wise (word k = {A[3][k], A[2][k], A[1][k], A[0][k]})
    // W[4][4] stored row-wise    (word k = {W[k][3], W[k][2], W[k][1], W[k][0]})
    // -------------------------------------------------------------------------
    const int K = 4;
    const int8_t A1[4][4] = {
        { 2,  1, -1,  3},
        {-2,  4,  0,  1},
        { 1,  1,  1,  1},
        {-3, -1,  2,  0}
    };
    const int8_t W[4][4] = {
        { 1,  2, -1,  0},
        { 0,  1,  3, -2},
        { 4, -1,  2,  1},
        {-2,  3,  0,  2}
    };

    const uint32_t W_MEM_BASE  = 0x0000;
    const uint32_t A1_MEM_BASE = 0x0100;
    const uint32_t A2_MEM_BASE = 0x0200;

    for (int k = 0; k < K; ++k) {
        tb.write_mem_word(W_MEM_BASE + k * 4, pack_i8x4(W[k][0], W[k][1], W[k][2], W[k][3]));
        tb.write_mem_word(A1_MEM_BASE + k * 4, pack_i8x4(A1[0][k], A1[1][k], A1[2][k], A1[3][k]));
    }

    int errors = 0;
    const int16_t bias1 = 4;
    const uint8_t shift1 = 1;
    const bool relu1 = true;

    tb.cfg(K, relu1, true, shift1, bias1);
    tb.load_weights(W_MEM_BASE, 0, K);
    tb.load_activations(A1_MEM_BASE, 0, K);
    uint64_t exec_cycles_1 = tb.exec(0, 0, K);

    std::cout << "[TEST 1] 4x4x4 INT8 MatMul + ReLU completed in "
              << exec_cycles_1 << " cycles.\n";

    for (int r = 0; r < 4; ++r) {
        uint32_t packed = tb.read_row(static_cast<uint8_t>(r));
        for (int c = 0; c < 4; ++c) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(A1[r][k]) * static_cast<int32_t>(W[k][c]);
            }
            int8_t expected = golden_post_process(acc, bias1, shift1, relu1);
            int8_t observed = unpack_i8(packed, c);
            if (observed != expected) {
                std::cerr << "[FAIL][Test 1] (" << r << "," << c << ") expected="
                          << static_cast<int>(expected) << " got="
                          << static_cast<int>(observed) << "\n";
                ++errors;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Scratchpad Weight Reuse (No LD_W issued; reuse W_SPAD[0..3])
    // -------------------------------------------------------------------------
    const int8_t A2[4][4] = {
        { 5, -2,  3,  1},
        { 0, -4,  2, -1},
        { 7,  6, -5,  4},
        {-8,  3,  1, -2}
    };
    for (int k = 0; k < K; ++k) {
        tb.write_mem_word(A2_MEM_BASE + k * 4, pack_i8x4(A2[0][k], A2[1][k], A2[2][k], A2[3][k]));
    }

    const int16_t bias2 = -2;
    const uint8_t shift2 = 2;
    const bool relu2 = false;

    tb.cfg(K, relu2, true, shift2, bias2);
    tb.load_activations(A2_MEM_BASE, 4, K);
    uint64_t exec_cycles_2 = tb.exec(0, 4, K);

    std::cout << "[TEST 2] Scratchpad Weight Reuse (ReLU=0) completed in "
              << exec_cycles_2 << " cycles.\n";

    for (int r = 0; r < 4; ++r) {
        uint32_t packed = tb.read_row(static_cast<uint8_t>(r));
        for (int c = 0; c < 4; ++c) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(A2[r][k]) * static_cast<int32_t>(W[k][c]);
            }
            int8_t expected = golden_post_process(acc, bias2, shift2, relu2);
            int8_t observed = unpack_i8(packed, c);
            if (observed != expected) {
                std::cerr << "[FAIL][Test 2] (" << r << "," << c << ") expected="
                          << static_cast<int>(expected) << " got="
                          << static_cast<int>(observed) << "\n";
                ++errors;
            }
        }
    }


    // -------------------------------------------------------------------------
    // Test 3: Negative funct3 - malformed funct3 should be rejected
    // -------------------------------------------------------------------------
    std::cout << "\n[TEST 3] Malformed funct3 (CFG funct3=0x6)...\n";
    tb.reset();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_CFG;
    tb.dut_->cmd_funct3   = 0x6;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x00000404;
    tb.dut_->cmd_rs2_data = 0x00040001;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    
    for (int i = 0; i < 10; ++i) tb.tick();
    
    if (tb.dut_->busy || tb.dut_->resp_valid) {
        std::cerr << "[FAIL][Test 3] DUT should stay idle for malformed funct3 (busy=" 
                  << tb.dut_->busy << ", resp_valid=" << tb.dut_->resp_valid << ")\n";
        ++errors;
    } else {
        std::cout << "[PASS][Test 3] DUT correctly stayed idle for malformed funct3\n";
    }

    // -------------------------------------------------------------------------
    // Test 4: LD_W/LD_A num_words=0 safe no-op
    // -------------------------------------------------------------------------
    std::cout << "\n[TEST 4] LD_W num_words=0 (no-op)...\n";
    tb.reset();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_LD_W;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x0000;
    tb.dut_->cmd_rs2_data = (0 << 16) | 0;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    
    for (int i = 0; i < 10; ++i) tb.tick();
    
    if (tb.dut_->busy || tb.dut_->mem_req_valid) {
        std::cerr << "[FAIL][Test 4] DUT should stay idle for LD_W num_words=0 (busy=" 
                  << tb.dut_->busy << ", mem_req_valid=" << tb.dut_->mem_req_valid << ")\n";
        ++errors;
    } else {
        std::cout << "[PASS][Test 4] DUT correctly stayed idle for LD_W num_words=0\n";
    }

    // -------------------------------------------------------------------------
    // Test 5: LD_A num_words=0 safe no-op
    // -------------------------------------------------------------------------
    std::cout << "\n[TEST 5] LD_A num_words=0 (no-op)...\n";
    tb.reset();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_LD_A;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x0100;
    tb.dut_->cmd_rs2_data = (0 << 16) | 0;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    
    for (int i = 0; i < 10; ++i) tb.tick();
    
    if (tb.dut_->busy || tb.dut_->mem_req_valid) {
        std::cerr << "[FAIL][Test 5] DUT should stay idle for LD_A num_words=0 (busy=" 
                  << tb.dut_->busy << ", mem_req_valid=" << tb.dut_->mem_req_valid << ")\n";
        ++errors;
    } else {
        std::cout << "[PASS][Test 5] DUT correctly stayed idle for LD_A num_words=0\n";
    }

    // -------------------------------------------------------------------------
    // Test 6: CFG k_len=0 clamp to 1
    // -------------------------------------------------------------------------
    std::cout << "\n[TEST 6] CFG k_len=0 clamp to 1...\n";
    tb.reset();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_CFG;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x00000200;  // k_len=0, relu=0, clear_acc=1
    tb.dut_->cmd_rs2_data = 0x00000000;  // shift=0, bias=0
    tb.tick();
    tb.dut_->cmd_valid = 0;
    
    for (int i = 0; i < 5; ++i) tb.tick();
    
    tb.write_mem_word(0x0000, pack_i8x4(1, 0, 0, 0));
    tb.write_mem_word(0x0100, pack_i8x4(1, 0, 0, 0));

    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_LD_W;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x0000;
    tb.dut_->cmd_rs2_data = (0 << 16) | 1;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    tb.wait_idle();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_LD_A;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = 0x0100;
    tb.dut_->cmd_rs2_data = (0 << 16) | 1;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    tb.wait_idle();
    
    tb.dut_->cmd_valid    = 1;
    tb.dut_->cmd_funct7   = FUNCT7_EXEC;
    tb.dut_->cmd_funct3   = 0x3;
    tb.dut_->cmd_rs1_idx  = 1;
    tb.dut_->cmd_rs2_idx  = 2;
    tb.dut_->cmd_rs1_data = (0 << 16) | 0;
    tb.dut_->cmd_rs2_data = 0;
    tb.tick();
    tb.dut_->cmd_valid = 0;
    tb.wait_idle();
    
    uint32_t packed = tb.read_row(0);
    int8_t result = unpack_i8(packed, 0);
    if (result != 1) {
        std::cerr << "[FAIL][Test 6] Expected 1 (1 MAC, 1*1=1), got " << static_cast<int>(result) << "\n";
        ++errors;
    } else {
        std::cout << "[PASS][Test 6] CFG k_len=0 clamped to 1 (exec fallback works)\n";
    }

    if (errors == 0) {
        std::cout << "\n[PASS] All tests passed! Total sim cycles: " << tb.cycles() << "\n";
        return 0;
    }

    std::cerr << "\n[FAIL] " << errors << " mismatches detected.\n";
    return 1;
}
