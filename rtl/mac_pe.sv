// =============================================================================
// File        : mac_pe.sv
// Module      : mac_pe
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [HW] Partner A - RTL & Synthesis
// Description : Signed INT8 x INT8 -> INT32 Multiply-Accumulate (MAC)
//               Processing Element with synchronous clear and enable.
// =============================================================================

module mac_pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     clr_i,     // Synchronous accumulator clear
    input  logic                     en_i,      // MAC accumulation enable
    input  logic signed [DATA_W-1:0] act_i,     // Signed INT8 activation input
    input  logic signed [DATA_W-1:0] weight_i,  // Signed INT8 weight input
    output logic signed [ACC_W-1:0]  acc_o      // Signed INT32 accumulated output
);

    logic signed [2*DATA_W-1:0] prod;
    logic signed [ACC_W-1:0]    prod_ext;

    assign prod     = act_i * weight_i;
    assign prod_ext = {{(ACC_W - 2*DATA_W){prod[2*DATA_W-1]}}, prod};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_o <= '0;
        end else if (clr_i) begin
            acc_o <= '0;
        end else if (en_i) begin
            acc_o <= acc_o + prod_ext;
        end
    end

endmodule
