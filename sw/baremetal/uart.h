#ifndef UART_H
#define UART_H

#include <stdint.h>

/*
 * Sifive UART0 (sifive,uart0) base address from the Chipyard device tree
 * (serial@10020000, 0x1000 bytes). UART0 is wired to stdin/stdout by the
 * Verilator test harness, so bytes written to TXDATA appear in the sim log.
 *
 * Register offsets (sifive UART):
 *   0x00 TXDATA  [31] txready, [0] txfull, [7:0] data
 *   0x04 RXDATA  [31] rxempty, [0] rxfull,  [7:0] data
 *   0x08 TXCTRL  [0] txen
 *   0x0c RXCTRL  [0] rxen
 */
#define UART0_BASE 0x10020000U

#define UART_REG_TXDATA 0x00U
#define UART_REG_RXDATA 0x04U
#define UART_REG_TXCTRL 0x08U
#define UART_REG_RXCTRL 0x0CU

#define UART_TXDATA_TXREADY (1U << 31)
#define UART_TXDATA_TXFULL  (1U << 0)

static inline volatile uint32_t *uart_reg(uint32_t offset) {
    return (volatile uint32_t *)(UART0_BASE + offset);
}

/* Enable the UART transmitter (txen) so TXREADY asserts. */
static inline void uart_init(void) {
    volatile uint32_t *txctrl = uart_reg(UART_REG_TXCTRL);
    *txctrl = 1U; /* txen = 1 */
}

/* Transmit a byte. The simulated UART asserts out_ready (txready) whenever it
 * can accept data, so a direct write is sufficient; we spin briefly only to
 * pace the transmitter and avoid dropping characters. */
/* Transmit a byte, waiting for txready (TXDATA[31]) before writing so the
 * sifive UART TX FIFO never overflows. txready asserts once uart_init() has
 * enabled the transmitter (TXCTRL.txen = 1). */
static inline void uart_putchar(char c) {
    volatile uint32_t *txdata = uart_reg(UART_REG_TXDATA);
    /* Wait until the TX FIFO can accept data. */
    while (((*txdata >> 31) & 1U) == 0U) {
        asm volatile("");
    }
    *txdata = (uint32_t)(unsigned char)c;
}

static inline void uart_flush(void) {
    /* Ensure the last store reaches the device before any tohost write. */
    asm volatile("fence" ::: "memory");
}

/* Transmit a NUL-terminated string. */
static inline void uart_puts(const char *s) {
    while (*s) {
        uart_putchar(*s++);
    }
}

#endif /* UART_H */
