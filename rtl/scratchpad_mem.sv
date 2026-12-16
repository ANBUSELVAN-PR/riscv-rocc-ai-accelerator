// =============================================================================
// File        : scratchpad_mem.sv
// Module      : scratchpad_mem
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [HW] Partner A - RTL & Synthesis
// Description : Dual-Bank Local SRAM Scratchpad Buffers (W_BANK & A_BANK)
//               for stationary weight and activation tile reuse.
//               Synchronous 1-cycle read latency; 4x INT8 packed per 32-bit word.
// =============================================================================

module scratchpad_mem #(
    parameter int DEPTH  = 256,
    parameter int WORD_W = 32,
    parameter int ADDR_W = $clog2(DEPTH)
) (
    input  logic              clk,
    input  logic              rst_n,

    // Weight Scratchpad Bank (W_BANK)
    input  logic              w_we_i,
    input  logic [ADDR_W-1:0] w_waddr_i,
    input  logic [WORD_W-1:0] w_wdata_i,
    input  logic              w_re_i,
    input  logic [ADDR_W-1:0] w_raddr_i,
    output logic [WORD_W-1:0] w_rdata_o,

    // Activation Scratchpad Bank (A_BANK)
    input  logic              a_we_i,
    input  logic [ADDR_W-1:0] a_waddr_i,
    input  logic [WORD_W-1:0] a_wdata_i,
    input  logic              a_re_i,
    input  logic [ADDR_W-1:0] a_raddr_i,
    output logic [WORD_W-1:0] a_rdata_o
);

    logic [WORD_W-1:0] w_mem [0:DEPTH-1];
    logic [WORD_W-1:0] a_mem [0:DEPTH-1];

    // Weight Bank synchronous write and 1-cycle registered read
    always_ff @(posedge clk) begin
        if (w_we_i) begin
            w_mem[w_waddr_i] <= w_wdata_i;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_rdata_o <= '0;
        end else if (w_re_i) begin
            w_rdata_o <= w_mem[w_raddr_i];
        end
    end

    // Activation Bank synchronous write and 1-cycle registered read
    always_ff @(posedge clk) begin
        if (a_we_i) begin
            a_mem[a_waddr_i] <= a_wdata_i;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_rdata_o <= '0;
        end else if (a_re_i) begin
            a_rdata_o <= a_mem[a_raddr_i];
        end
    end

endmodule
