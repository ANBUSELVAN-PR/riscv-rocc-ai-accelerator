// =============================================================================
// File        : post_process.sv
// Module      : post_process
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [HW] Partner A - RTL & Synthesis
// Description : Fused Post-Processing Unit (Bias Add -> Arithmetic Right Shift
//               -> Optional ReLU -> Signed INT8 Saturation Clamping).
//               Processes 4 lanes (1 tile row) per cycle with 1-cycle latency.
// =============================================================================

module post_process #(
    parameter int LANES = 4,
    parameter int ACC_W = 32,
    parameter int OUT_W = 8
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       valid_i,
    input  logic [LANES*ACC_W-1:0]     acc_vec_i,
    input  logic [LANES*ACC_W-1:0]     bias_vec_i,
    input  logic [4:0]                 shift_i,
    input  logic                       relu_en_i,
    output logic [LANES*OUT_W-1:0]     quant_vec_o,
    output logic                       valid_o
);

    localparam logic signed [ACC_W:0] MAX_INT8 = {{(ACC_W + 1 - OUT_W){1'b0}}, 1'b0, {(OUT_W - 1){1'b1}}};
    localparam logic signed [ACC_W:0] MIN_INT8 = {{(ACC_W + 1 - OUT_W){1'b1}}, 1'b1, {(OUT_W - 1){1'b0}}};

    logic [LANES*OUT_W-1:0] quant_comb;

    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : gen_lane
            logic signed [ACC_W-1:0] lane_acc;
            logic signed [ACC_W-1:0] lane_bias;
            logic signed [ACC_W:0]   sum_biased;
            logic signed [ACC_W:0]   shifted;
            logic signed [ACC_W:0]   activated;
            logic signed [OUT_W-1:0] clamped;

            assign lane_acc   = $signed(acc_vec_i[i*ACC_W +: ACC_W]);
            assign lane_bias  = $signed(bias_vec_i[i*ACC_W +: ACC_W]);
            assign sum_biased = $signed({lane_acc[ACC_W-1], lane_acc}) + $signed({lane_bias[ACC_W-1], lane_bias});
            assign shifted    = sum_biased >>> shift_i;
            assign activated  = (relu_en_i && shifted[ACC_W]) ? '0 : shifted;

            always_comb begin
                if (activated > MAX_INT8) begin
                    clamped = {1'b0, {(OUT_W - 1){1'b1}}};
                end else if (activated < MIN_INT8) begin
                    clamped = {1'b1, {(OUT_W - 1){1'b0}}};
                end else begin
                    clamped = activated[OUT_W-1:0];
                end
            end

            assign quant_comb[i*OUT_W +: OUT_W] = clamped;
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            quant_vec_o <= '0;
            valid_o     <= 1'b0;
        end else begin
            valid_o <= valid_i;
            if (valid_i) begin
                quant_vec_o <= quant_comb;
            end
        end
    end

endmodule
