/* ===========================================================================
 * File        : sw/baremetal/printf.c
 * Project     : RISC-V RoCC AI Coprocessor
 * Description : Tiny freestanding printf. Output goes to UART0 stdout.
 *               Supports %c %s %d %u %x %X %p %llu %lx. No libc dependency.
 * =========================================================================== */

#include <stdarg.h>
#include <stdint.h>
#include "uart.h"

static void putc_fd(char c) {
    uart_putchar(c);
}

static unsigned int udiv(unsigned int n, unsigned int d) {
    return n / d;
}

static unsigned int umod(unsigned int n, unsigned int d) {
    return n % d;
}

static void print_unsigned(unsigned long long val, int base, int is_neg, char sign) {
    char buf[24];
    int i = 0;
    if (val == 0) {
        buf[i++] = '0';
    } else {
        while (val > 0) {
            int d = (int)(val % (unsigned long long)base);
            buf[i++] = (d < 10) ? (char)('0' + d) : (char)('a' + d - 10);
            val /= (unsigned long long)base;
        }
    }
    if (is_neg) {
        putc_fd(sign);
    }
    while (i > 0) {
        putc_fd(buf[--i]);
    }
}

static void print_long(long val, int base) {
    int is_neg = 0;
    unsigned long long mag;
    char sign = '-';
    if (val < 0) {
        is_neg = 1;
        mag = (unsigned long long)(-(val + 1)) + 1ULL;
    } else {
        mag = (unsigned long long)val;
    }
    print_unsigned(mag, base, is_neg, sign);
}

int printf(const char *fmt, ...) {
    int is_long = 0;
    const char *p = fmt;
    va_list ap;
    va_start(ap, fmt);

    for (; *p; p++) {
        if (*p != '%') {
            putc_fd(*p);
            continue;
        }
        p++; /* skip '%' */
        if (*p == '%') {
            putc_fd('%');
            continue;
        }
        is_long = 0;
        if (*p == 'l') {
            is_long = 1;
            p++;
            if (*p == 'l') { /* %llu */
                is_long = 2;
                p++;
            }
        }
        switch (*p) {
        case 'c': {
            char c = (char)va_arg(ap, int);
            putc_fd(c);
            break;
        }
        case 's': {
            const char *s = va_arg(ap, const char *);
            while (*s) putc_fd(*s++);
            break;
        }
        case 'd':
        case 'i': {
            if (is_long == 2) {
                print_long((long)va_arg(ap, long long), 10);
            } else if (is_long == 1) {
                print_long(va_arg(ap, long), 10);
            } else {
                print_long((long)va_arg(ap, int), 10);
            }
            break;
        }
        case 'u': {
            unsigned long long mag;
            if (is_long == 2) {
                mag = va_arg(ap, unsigned long long);
            } else if (is_long == 1) {
                mag = (unsigned long long)va_arg(ap, unsigned long);
            } else {
                mag = (unsigned long long)va_arg(ap, unsigned int);
            }
            print_unsigned(mag, 10, 0, '-');
            break;
        }
        case 'x':
        case 'X': {
            unsigned long long mag;
            if (is_long == 2) {
                mag = va_arg(ap, unsigned long long);
            } else if (is_long == 1) {
                mag = (unsigned long long)va_arg(ap, unsigned long);
            } else {
                mag = (unsigned long long)va_arg(ap, unsigned int);
            }
            print_unsigned(mag, 16, 0, '-');
            break;
        }
        case 'p': {
            unsigned long long mag = (unsigned long long)(uintptr_t)va_arg(ap, void *);
            putc_fd('0'); putc_fd('x');
            print_unsigned(mag, 16, 0, '-');
            break;
        }
        default:
            putc_fd('?');
            break;
        }
    }

    va_end(ap);
    return 0;
}
