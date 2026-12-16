// =============================================================================
// File        : mac_array_4x4.sv
// Module      : mac_array_4x4
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [HW] Partner A - RTL & Synthesis
// Description : 4x4 Output-Stationary INT8 MAC Compute Tile Array.
//               Broadcasts 4 row activations across columns and 4 column weights
//               across rows for 4x spatial operand reuse (16 MACs/cycle).
// =============================================================================

module mac_array_4x4 #(
    parameter int ROWS   = 4,
    parameter int COLS   = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       clr_i,
    input  logic                       en_i,
    input  logic [ROWS*DATA_W-1:0]     act_vec_i,    // Packed [row 3 .. row 0]
    input  logic [COLS*DATA_W-1:0]     weight_vec_i, // Packed [col 3 .. col 0]
    output logic [ROWS*COLS*ACC_W-1:0] acc_matrix_o, // Row-major [r*COLS + c]
    output logic                       valid_o
);

    genvar r, c;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : gen_row
            logic signed [DATA_W-1:0] row_act;
            assign row_act = act_vec_i[r*DATA_W +: DATA_W];

            for (c = 0; c < COLS; c = c + 1) begin : gen_col
                logic signed [DATA_W-1:0] col_weight;
                logic signed [ACC_W-1:0]  pe_acc;

                assign col_weight = weight_vec_i[c*DATA_W +: DATA_W];

                mac_pe #(
                    .DATA_W (DATA_W),
                    .ACC_W  (ACC_W)
                ) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .clr_i    (clr_i),
                    .en_i     (en_i),
                    .act_i    (row_act),
                    .weight_i (col_weight),
                    .acc_o    (pe_acc)
                );

                assign acc_matrix_o[((r * COLS) + c)*ACC_W +: ACC_W] = pe_acc;
            end
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
        end else if (clr_i) begin
            valid_o <= 1'b0;
        end else begin
            valid_o <= en_i;
        end
    end

endmodule
