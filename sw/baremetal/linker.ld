/* ===========================================================================
 * File        : sw/baremetal/linker.ld
 * Project     : RISC-V RoCC AI Coprocessor
 * Description : Linker script for the RV32 bare-metal MNIST firmware.
 *               DDR is at 0x80000000 (256 MiB). The entry point _start is
 *               linked at 0x80000000 so the Chipyard boot ROM / +loadmem can
 *               branch straight to it. `tohost` is placed at a fixed DDR
 *               address; writing 1 to it tells the simulator to report PASS.
 * =========================================================================== */

ENTRY(_start)

MEMORY
{
    ddr : ORIGIN = 0x80000000, LEN = 0x10000000
}

SECTIONS
{
    /* Code */
    .text : {
        _stext = .;
        KEEP(*(.text.init))
        *(.text)
        *(.text.*)
        _etext = .;
    } > ddr

    /* Read-only constants (model weights/biases/images go here) */
    .rodata : {
        _srodata = .;
        *(.rodata)
        *(.rodata.*)
        _erodata = .;
    } > ddr

    /* Initialized data */
    .data : {
        _sdata = .;
        *(.data)
        *(.data.*)
        _edata = .;
    } > ddr

    /* Zero-initialized data */
    .bss : {
        _sbss = .;
        *(.bss)
        *(.bss.*)
        *(COMMON)
        _ebss = .;
    } > ddr

    _end = .;

    /* Stack grows down from a fixed DDR address. */
    . = 0x80080000;
    _stack_top = .;

    /* tohost / fromhost: fixed DDR address monitored by the SimTSI harness.
     * Writing 1  -> *** PASSED ***
     * Writing >=2 -> *** FAILED *** (exit code = value >> 1) */
    . = 0x80001000;
    tohost = .;
    fromhost = . + 4;

    /DISCARD/ : {
        *(.eh_frame)
        *(.comment)
    }
}
