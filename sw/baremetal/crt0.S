# =============================================================================
# File        : sw/baremetal/crt0.S
# Project     : RISC-V RoCC AI Coprocessor
# Description : Minimal RV32 bare-metal startup.
#               Sets the stack pointer and branches to main.
#               Entry point _start is linked at 0x80000000 (DDR base).
# =============================================================================

.section .text.init
.global _start
_start:
    /* Initialize the stack pointer to the top of the stack region. */
    la sp, _stack_top

    /* Jump to the C entry point. */
    j main

    /* Unreachable. */
1:  j 1b

.size _start, . - _start
