// =============================================================================
// File        : rocc_ai_accel.sv
// Module      : rocc_ai_accel
// Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
// Track       : [HW] Partner A - RTL & Synthesis
// Description : Top-level RoCC Coprocessor Wrapper and Master Control FSM.
//               Integrates RoCC cmd/resp handshakes, DMA memory fetch engine,
//               dual-bank scratchpad, 4x4 MAC tile array, and post-processor.
// =============================================================================

module rocc_ai_accel #(
    parameter int XLEN       = 32,
    parameter int SPAD_DEPTH = 256,
    parameter int ARRAY_N    = 4,
    parameter int DATA_W     = 8,
    parameter int ACC_W      = 32
) (
    input  logic            clk,
    input  logic            rst_n,

    // RoCC Command Channel (CPU -> Coprocessor)
    input  logic            cmd_valid,
    output logic            cmd_ready,
    input  logic [6:0]      cmd_funct7,
    input  logic [2:0]      cmd_funct3,
    input  logic [4:0]      cmd_rs1_idx,
    input  logic [4:0]      cmd_rs2_idx,
    input  logic [4:0]      cmd_rd_idx,
    input  logic [XLEN-1:0] cmd_rs1_data,
    input  logic [XLEN-1:0] cmd_rs2_data,

    // RoCC Response Channel (Coprocessor -> CPU)
    output logic            resp_valid,
    input  logic            resp_ready,
    output logic [4:0]      resp_rd_idx,
    output logic [XLEN-1:0] resp_data,

    // Memory / L1 D-Cache DMA Interface
    output logic            mem_req_valid,
    input  logic            mem_req_ready,
    output logic [XLEN-1:0] mem_req_addr,
    output logic            mem_req_we,
    output logic [XLEN-1:0] mem_req_wdata,
    input  logic            mem_resp_valid,
    input  logic [XLEN-1:0] mem_resp_data,

    // Coprocessor Status
    output logic            busy,
    output logic            irq
);

    localparam int SPAD_ADDR_W = $clog2(SPAD_DEPTH);

    // Custom RoCC funct7 Encodings (custom-0 opcode 0x0B)
    localparam logic [6:0] FUNCT7_CFG  = 7'h00;
    localparam logic [6:0] FUNCT7_LD_W = 7'h01;
    localparam logic [6:0] FUNCT7_LD_A = 7'h02;
    localparam logic [6:0] FUNCT7_EXEC = 7'h03;
    localparam logic [6:0] FUNCT7_READ = 7'h04;
    localparam logic [6:0] FUNCT7_BIAS_WR = 7'h05;

    // RoCC funct3 = {xd[2], xs1[1], xs2[0]}
    localparam logic [2:0] FUNCT3_XS1_XS2 = 3'b011; // CFG, LD_W, LD_A, EXEC, BIAS_WR
    localparam logic [2:0] FUNCT3_XD_XS1  = 3'b110; // READ

    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_DMA_REQ    = 3'd1,
        ST_DMA_WAIT   = 3'd2,
        ST_EXEC_FETCH = 3'd3,
        ST_EXEC_MAC   = 3'd4,
        ST_POST_FEED  = 3'd5,
        ST_POST_DRAIN = 3'd6,
        ST_RESP       = 3'd7
    } fsm_state_t;

    fsm_state_t state_q, state_d;

    // Configuration registers
    logic [7:0]               cfg_k_len_q;
    logic                     cfg_relu_en_q;
    logic                     cfg_clear_acc_q;
    logic [4:0]               cfg_shift_q;
    logic signed [ACC_W-1:0]  bias_reg [0:ARRAY_N-1];

    // DMA engine registers
    logic [XLEN-1:0]          dma_mem_addr_q;
    logic [SPAD_ADDR_W-1:0]   dma_spad_addr_q;
    logic [15:0]              dma_words_rem_q;
    logic                     dma_is_weight_q;

    // Execution control registers
    logic [SPAD_ADDR_W-1:0]   exec_w_ptr_q;
    logic [SPAD_ADDR_W-1:0]   exec_a_ptr_q;
    logic [7:0]               exec_k_rem_q;
    logic                     mac_clr_pending_q;

    // Post-processing and output buffer (4 rows x 32-bit packed 4xINT8)
    logic [1:0]               post_row_idx_q;
    logic [1:0]               post_cap_idx_q;
    logic [XLEN-1:0]          out_buf_q [0:ARRAY_N-1];

    // Response latch
    logic [4:0]               resp_rd_q;
    logic [XLEN-1:0]          resp_data_q;

    // Scratchpad signals
    logic                     w_we, w_re;
    logic [SPAD_ADDR_W-1:0]   w_waddr, w_raddr;
    logic [XLEN-1:0]          w_wdata, w_rdata;
    logic                     a_we, a_re;
    logic [SPAD_ADDR_W-1:0]   a_waddr, a_raddr;
    logic [XLEN-1:0]          a_wdata, a_rdata;

    // MAC array signals
    logic                              mac_clr, mac_en;
    logic [ARRAY_N*ARRAY_N*ACC_W-1:0]  acc_matrix;
    logic                              mac_valid_unused;

    // Post-processor signals
    logic                     post_valid_i;
    logic [ARRAY_N*ACC_W-1:0] post_acc_vec;
    logic [ARRAY_N*ACC_W-1:0] post_bias_vec;
    logic [ARRAY_N*DATA_W-1:0] post_quant_vec;
    logic                     post_valid_o;

    // Keep unused RoCC metadata inputs clean under -Wall
    logic _unused_ok;
    assign _unused_ok = &{1'b0, cmd_rs1_idx, cmd_rs2_idx, mac_valid_unused};

    // -------------------------------------------------------------------------
    // Submodule Instantiations
    // -------------------------------------------------------------------------
    scratchpad_mem #(
        .DEPTH  (SPAD_DEPTH),
        .WORD_W (XLEN)
    ) u_scratchpad (
        .clk       (clk),
        .rst_n     (rst_n),
        .w_we_i    (w_we),
        .w_waddr_i (w_waddr),
        .w_wdata_i (w_wdata),
        .w_re_i    (w_re),
        .w_raddr_i (w_raddr),
        .w_rdata_o (w_rdata),
        .a_we_i    (a_we),
        .a_waddr_i (a_waddr),
        .a_wdata_i (a_wdata),
        .a_re_i    (a_re),
        .a_raddr_i (a_raddr),
        .a_rdata_o (a_rdata)
    );

    mac_array_4x4 #(
        .ROWS   (ARRAY_N),
        .COLS   (ARRAY_N),
        .DATA_W (DATA_W),
        .ACC_W  (ACC_W)
    ) u_mac_array (
        .clk          (clk),
        .rst_n        (rst_n),
        .clr_i        (mac_clr),
        .en_i         (mac_en),
        .act_vec_i    (a_rdata),
        .weight_vec_i (w_rdata),
        .acc_matrix_o (acc_matrix),
        .valid_o      (mac_valid_unused)
    );

    // Select one row (4 x INT32) from the 4x4 accumulator matrix for post-processing
    assign post_acc_vec = acc_matrix[post_row_idx_q*(ARRAY_N*ACC_W) +: (ARRAY_N*ACC_W)];

    always_comb begin
        for (int c = 0; c < ARRAY_N; c = c + 1) begin
            post_bias_vec[c*ACC_W +: ACC_W] = bias_reg[c];
        end
    end

    post_process #(
        .LANES (ARRAY_N),
        .ACC_W (ACC_W),
        .OUT_W (DATA_W)
    ) u_post_process (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid_i     (post_valid_i),
        .acc_vec_i   (post_acc_vec),
        .bias_vec_i  (post_bias_vec),
        .shift_i     (cfg_shift_q),
        .relu_en_i   (cfg_relu_en_q),
        .quant_vec_o (post_quant_vec),
        .valid_o     (post_valid_o)
    );

    // -------------------------------------------------------------------------
    // Combinational Control & Datapath Routing
    // -------------------------------------------------------------------------
    assign cmd_ready     = (state_q == ST_IDLE);
    assign busy          = (state_q != ST_IDLE);
    assign irq           = 1'b0;

    assign resp_valid    = (state_q == ST_RESP);
    assign resp_rd_idx   = resp_rd_q;
    assign resp_data     = resp_data_q;

    assign mem_req_valid = (state_q == ST_DMA_REQ);
    assign mem_req_addr  = dma_mem_addr_q;
    assign mem_req_we    = 1'b0;
    assign mem_req_wdata = '0;

    always_comb begin
        state_d      = state_q;
        w_we         = 1'b0;
        w_waddr      = dma_spad_addr_q;
        w_wdata      = mem_resp_data;
        w_re         = 1'b0;
        w_raddr      = exec_w_ptr_q;

        a_we         = 1'b0;
        a_waddr      = dma_spad_addr_q;
        a_wdata      = mem_resp_data;
        a_re         = 1'b0;
        a_raddr      = exec_a_ptr_q;

        mac_clr      = 1'b0;
        mac_en       = 1'b0;
        post_valid_i = 1'b0;

        case (state_q)
            ST_IDLE: begin
                if (cmd_valid) begin
                    case (cmd_funct7)
                        FUNCT7_CFG: begin
                            state_d = ST_IDLE;
                        end
                        FUNCT7_BIAS_WR: begin
                            state_d = ST_IDLE;
                        end
                        FUNCT7_LD_W,
                        FUNCT7_LD_A: begin
                            if ((cmd_funct3 == FUNCT3_XS1_XS2) && (cmd_rs2_data[15:0] != 16'd0)) begin
                                state_d = ST_DMA_REQ;
                            end
                        end
                        FUNCT7_EXEC: begin
                            if (cmd_funct3 == FUNCT3_XS1_XS2) begin
                                state_d = ST_EXEC_FETCH;
                            end
                        end
                        FUNCT7_READ: begin
                            if (cmd_funct3 == FUNCT3_XD_XS1) begin
                                state_d = ST_RESP;
                            end
                        end
                        default: begin
                            state_d = ST_IDLE;
                        end
                    endcase
                end
            end

            ST_DMA_REQ: begin
                if (mem_req_ready) begin
                    state_d = ST_DMA_WAIT;
                end
            end

            ST_DMA_WAIT: begin
                if (mem_resp_valid) begin
                    if (dma_is_weight_q) begin
                        w_we = 1'b1;
                    end else begin
                        a_we = 1'b1;
                    end

                    if (dma_words_rem_q == 16'd1) begin
                        state_d = ST_IDLE;
                    end else begin
                        state_d = ST_DMA_REQ;
                    end
                end
            end

            ST_EXEC_FETCH: begin
                w_re    = 1'b1;
                a_re    = 1'b1;
                mac_clr = mac_clr_pending_q;
                state_d = ST_EXEC_MAC;
            end

            ST_EXEC_MAC: begin
                mac_en = 1'b1;
                if (exec_k_rem_q != 8'd0) begin
                    w_re    = 1'b1;
                    a_re    = 1'b1;
                    state_d = ST_EXEC_MAC;
                end else begin
                    state_d = ST_POST_FEED;
                end
            end

            ST_POST_FEED: begin
                post_valid_i = 1'b1;
                if (post_row_idx_q == 2'd3) begin
                    state_d = ST_POST_DRAIN;
                end else begin
                    state_d = ST_POST_FEED;
                end
            end

            ST_POST_DRAIN: begin
                state_d = ST_IDLE;
            end

            ST_RESP: begin
                if (resp_ready) begin
                    state_d = ST_IDLE;
                end
            end

            default: begin
                state_d = ST_IDLE;
            end
        endcase
    end

    // -------------------------------------------------------------------------
    // Sequential State & Register Updates
    // -------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q           <= ST_IDLE;
            cfg_k_len_q       <= 8'd4;
            cfg_relu_en_q     <= 1'b1;
            cfg_clear_acc_q   <= 1'b1;
            cfg_shift_q       <= 5'd0;
            dma_mem_addr_q    <= '0;
            dma_spad_addr_q   <= '0;
            dma_words_rem_q   <= '0;
            dma_is_weight_q   <= 1'b0;
            exec_w_ptr_q      <= '0;
            exec_a_ptr_q      <= '0;
            exec_k_rem_q      <= '0;
            mac_clr_pending_q <= 1'b0;
            post_row_idx_q    <= 2'd0;
            post_cap_idx_q    <= 2'd0;
            resp_rd_q         <= 5'd0;
            resp_data_q       <= '0;
            for (int c = 0; c < ARRAY_N; c = c + 1) begin
                bias_reg[c] <= '0;
            end
            for (int r = 0; r < ARRAY_N; r = r + 1) begin
                out_buf_q[r] <= '0;
            end
        end else begin
            state_q <= state_d;

            if (post_valid_o) begin
                out_buf_q[post_cap_idx_q] <= post_quant_vec;
                post_cap_idx_q            <= post_cap_idx_q + 2'd1;
            end

            case (state_q)
                ST_IDLE: begin
                    if (cmd_valid) begin
                        case (cmd_funct7)
                            FUNCT7_CFG: begin
                                if (cmd_funct3 == FUNCT3_XS1_XS2) begin
                                    cfg_k_len_q     <= (cmd_rs1_data[7:0] != 8'd0) ? cmd_rs1_data[7:0] : 8'd1;
                                    cfg_relu_en_q   <= cmd_rs1_data[8];
                                    cfg_clear_acc_q <= cmd_rs1_data[9];
                                    cfg_shift_q     <= cmd_rs2_data[4:0];
                                    for (int c = 0; c < ARRAY_N; c = c + 1) begin
                                        bias_reg[c] <= $signed({{(ACC_W - 16){cmd_rs2_data[31]}}, cmd_rs2_data[31:16]});
                                    end
                                end
                            end

                            FUNCT7_BIAS_WR: begin
                                if (cmd_funct3 == FUNCT3_XS1_XS2) begin
                                    bias_reg[cmd_rs1_data[1:0]] <= $signed(cmd_rs2_data[ACC_W-1:0]);
                                end
                            end

                            FUNCT7_LD_W,
                            FUNCT7_LD_A: begin
                                if ((cmd_funct3 == FUNCT3_XS1_XS2) && (cmd_rs2_data[15:0] != 16'd0)) begin
                                    dma_mem_addr_q  <= cmd_rs1_data;
                                    dma_spad_addr_q <= cmd_rs2_data[16 +: SPAD_ADDR_W];
                                    dma_words_rem_q <= cmd_rs2_data[15:0];
                                    dma_is_weight_q <= (cmd_funct7 == FUNCT7_LD_W);
                                end
                            end

                            FUNCT7_EXEC: begin
                                if (cmd_funct3 == FUNCT3_XS1_XS2) begin
                                    exec_w_ptr_q      <= cmd_rs1_data[16 +: SPAD_ADDR_W];
                                    exec_a_ptr_q      <= cmd_rs1_data[0 +: SPAD_ADDR_W];
                                    exec_k_rem_q      <= (cmd_rs2_data[7:0] != 8'd0) ? cmd_rs2_data[7:0] : cfg_k_len_q;
                                    mac_clr_pending_q <= cfg_clear_acc_q;
                                    post_row_idx_q    <= 2'd0;
                                    post_cap_idx_q    <= 2'd0;
                                end
                            end

                            FUNCT7_READ: begin
                                if (cmd_funct3 == FUNCT3_XD_XS1) begin
                                    resp_rd_q   <= cmd_rd_idx;
                                    resp_data_q <= out_buf_q[cmd_rs1_data[1:0]];
                                end
                            end

                            default: begin
                            end
                        endcase
                    end
                end

                ST_DMA_WAIT: begin
                    if (mem_resp_valid) begin
                        dma_mem_addr_q  <= dma_mem_addr_q + 32'd4;
                        dma_spad_addr_q <= dma_spad_addr_q + {{(SPAD_ADDR_W - 1){1'b0}}, 1'b1};
                        dma_words_rem_q <= dma_words_rem_q - 16'd1;
                    end
                end

                ST_EXEC_FETCH: begin
                    mac_clr_pending_q <= 1'b0;
                    exec_w_ptr_q      <= exec_w_ptr_q + {{(SPAD_ADDR_W - 1){1'b0}}, 1'b1};
                    exec_a_ptr_q      <= exec_a_ptr_q + {{(SPAD_ADDR_W - 1){1'b0}}, 1'b1};
                    exec_k_rem_q      <= exec_k_rem_q - 8'd1;
                end

                ST_EXEC_MAC: begin
                    if (exec_k_rem_q != 8'd0) begin
                        exec_w_ptr_q <= exec_w_ptr_q + {{(SPAD_ADDR_W - 1){1'b0}}, 1'b1};
                        exec_a_ptr_q <= exec_a_ptr_q + {{(SPAD_ADDR_W - 1){1'b0}}, 1'b1};
                        exec_k_rem_q <= exec_k_rem_q - 8'd1;
                    end
                end

                ST_POST_FEED: begin
                    post_row_idx_q <= post_row_idx_q + 2'd1;
                end

                default: begin
                end
            endcase
        end
    end

endmodule
