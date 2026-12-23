# Microarchitecture & Custom RoCC ISA Specification

**Project:** Design and Microarchitectural Evaluation of a Tightly Coupled RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse for Edge Inference

---

## 1. Top-to-Bottom Block Diagram

```text
+-----------------------------------------------------------------------------+
|                         RISC-V Host Processor Core                          |
|                 (Scalar ALU, Register File, rdcycle CSR)                    |
+--------------------------------------+--------------------------------------+
                                       |
         RoCC Command (custom-0: 0x0B) | RoCC Response (rd writeback)
         cmd_valid / cmd_ready         | resp_valid / resp_ready
         funct7, funct3, rs1, rs2, rd  | resp_rd_idx, resp_data[31:0]
                                       v
+-----------------------------------------------------------------------------+
|                        rocc_ai_accel (Top Wrapper)                          |
|                                                                             |
|  +---------------------------------+    +--------------------------------+  |
|  |       Master Control FSM        |    |   Configuration Registers      |  |
|  | IDLE -> DMA_REQ/WAIT ->         |<-->| k_len, relu_en, clear_acc,     |  |
|  | EXEC_FETCH/MAC -> POST -> RESP  |    | quant_shift[4:0], sext(bias16) |  |
|  +---------+-------------+---------+    +--------------------------------+  |
|            |             |                                                  |
|            v             v                                                  |
|  +-------------------+  +------------------------------------------------+  |
|  | DMA Fetch Engine  |  |        scratchpad_mem (Dual-Bank SRAM)         |  |
|  | mem_req_* /       |->|  +-------------------+  +-------------------+  |  |
|  | mem_resp_*        |  |  |  W_BANK (256x32b) |  |  A_BANK (256x32b) |  |  |
|  +---------+---------+  |  |  4x INT8 Weights  |  |  4x INT8 Activs   |  |  |
|            ^            |  +---------+---------+  +---------+---------+  |  |
|            |            +------------|----------------------|------------+  |
|     Host L1/L2 Mem                   | w_rdata[31:0]        | a_rdata[31:0] |
|                                      v                      v               |
|                         +------------------------------------------------+  |
|                         |        mac_array_4x4 (16x mac_pe Tiles)        |  |
|                         |   4x Spatial Weight & Activation Reuse         |  |
|                         |   16 INT8xINT8 -> INT32 MACs / Cycle           |  |
|                         +-----------------------+------------------------+  |
|                                                 | acc_matrix[511:0]         |
|                                                 | (Row-muxed 4x INT32/cyc)  |
|                                                 v                           |
|                         +------------------------------------------------+  |
|                         |          post_process (4-Lane Fused)           |  |
|                         |  +Bias -> Arithmetic Shift -> ReLU -> Clamp I8 |  |
|                         +-----------------------+------------------------+  |
|                                                 | quant_vec[31:0]           |
|                                                 v                           |
|                         +------------------------------------------------+  |
|                         |     Output Buffer (4 x 32-bit Packed Rows)     |  |
|                         +-----------------------+------------------------+  |
|                                                 | AI_READ -> resp_data      |
+-------------------------------------------------+---------------------------+
```

---

## 2. Custom RISC-V RoCC Instruction Encoding

All custom instructions use the standard RISC-V **R-type `custom-0` opcode (`0x0B` = `7'b0001011`)**:

```text
 31       25 24   20 19   15 14 12 11    7 6        0
+-----------+-------+-------+-----+-------+----------+
|  funct7   |  rs2  |  rs1  | f3  |  rd   |  0001011 |
+-----------+-------+-------+-----+-------+----------+
                             | | |
                             | | +-- xs2 (rs2 valid)
                             | +---- xs1 (rs1 valid)
                             +------ xd  (rd writeback)
```

| Mnemonic | `funct7` | `funct3` (`{xd,xs1,xs2}`) | `rs1` Payload | `rs2` Payload | `rd` Result | Microarchitectural Operation |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **`CFG`** | `0x00` | `3'b011` (`3`) | `[7:0]` `k_len`<br>`[8]` `relu_en`<br>`[9]` `clear_acc` | `[4:0]` `quant_shift`<br>`[31:16]` `bias_i16` (signed) | `x0` | Latches tile depth, ReLU enable, accumulator clear mode, and quantization shift; sign-extends `bias_i16` and broadcasts it to all four output-column bias registers. |
| **`LD_W`** | `0x01` | `3'b011` (`3`) | `mem_addr[31:0]` (word-aligned base byte address) | `[23:16]` `w_spad_addr`<br>`[15:0]` `num_words` | `x0` | Streams `num_words` 32-bit packed weight words (`4x INT8/word`) from memory into `W_BANK`. |
| **`LD_A`** | `0x02` | `3'b011` (`3`) | `mem_addr[31:0]` (word-aligned base byte address) | `[23:16]` `a_spad_addr`<br>`[15:0]` `num_words` | `x0` | Streams `num_words` 32-bit packed activation words (`4x INT8/word`) from memory into `A_BANK`. |
| **`EXEC`** | `0x03` | `3'b011` (`3`) | `[23:16]` `w_spad_base`<br>`[7:0]` `a_spad_base` | `[7:0]` `k_len` override (`0` uses `CFG.k_len`) | `x0` | Streams $K$ pairs from `W_BANK`/`A_BANK` into `mac_array_4x4`, then runs 4-cycle `post_process` into `out_buf`. |
| **`READ`** | `0x04` | `3'b110` (`6`) | `[1:0]` `out_row_idx` (`0..3`) | `x0` | `C[row][3:0]` | Returns 4 packed INT8 outputs for row `out_row_idx` from `out_buf` via `resp_data`. |
| **`BIAS_WR`** | `0x05` | `3'b011` (`3`) | `[1:0]` `output_col` (`0..3`) | `[31:0]` signed `bias_i32` | `x0` | Writes one signed INT32 bias register indexed by output column. Each column bias is reused for that column in all four output rows. |

**Interface Freeze Notes (Sprint 1):**
- `CFG.bias_i16` (`rs2[31:16]`) is sign-extended to 32 bits and broadcast to all four bias registers; a later `BIAS_WR` updates only the selected register. Reset initializes all four biases to zero.
- `BIAS_WR` uses `rs1[1:0]` as the output-column index and signed `rs2[31:0]` as the bias value. The post-process lane index is the output column, not the selected matrix row.
- `cmd_funct3` (`{xd, xs1, xs2}`) is validated at runtime in `rocc_ai_accel.sv` (`3'b011` for `CFG`/`LD_W`/`LD_A`/`EXEC`/`BIAS_WR`; `3'b110` for `READ`); `custom-0` opcode (`0x0B`) filtering occurs in the upstream host core decode.
- `LD_W` and `LD_A` treat `num_words == 0` as a safe 1-cycle no-op in `ST_IDLE`.

---

## 3. Data Packing & Scratchpad Reuse Strategy

To maximize bandwidth across the 32-bit scratchpad ports (`16 MACs/cycle` from two `32-bit` reads):

- **Activation Matrix $A_{4 \times K}$ (Column-Major Words in `A_BANK`):**
  Word $k$ stores column $k$: `{ A[3][k], A[2][k], A[1][k], A[0][k] }` (lane 0 in `[7:0]`).
- **Weight Matrix $W_{K \times 4}$ (Row-Major Words in `W_BANK`):**
  Word $k$ stores row $k$: `{ W[k][3], W[k][2], W[k][1], W[k][0] }` (lane 0 in `[7:0]`).
- **Output Matrix $C_{4 \times 4}$ (Row-Major Words in `out_buf`):**
  Row $r$ read by `READ(r)` returns `{ C[r][3], C[r][2], C[r][1], C[r][0] }`.

### Two-Level Data Reuse
1. **Intra-Tile Spatial Reuse ($4\times$):** Every byte fetched from `W_BANK` is broadcast across 4 PE rows, and every byte from `A_BANK` is broadcast across 4 PE columns simultaneously (`16` MACs from `8` INT8 operand reads/cycle).
2. **Inter-Tile Stationary Reuse:** Weights resident in `W_BANK` persist across consecutive `LD_A` + `EXEC` cycles (batched inference / multi-tile feature maps), eliminating redundant off-chip weight traffic.
