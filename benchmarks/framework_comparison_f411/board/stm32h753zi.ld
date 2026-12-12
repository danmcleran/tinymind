/*
 * Copyright (c) 2026 Dan McLeran
 *
 * Linker script for the STM32H753ZI: 2 MB flash (two contiguous 1 MB banks),
 * and the Cortex-M7's 128 KB DTCM for .data, .bss and the stack. DTCM is the
 * core's zero-wait-state data RAM and the same size as the F411's SRAM; the
 * larger AXI SRAM at 0x24000000 is left unused, so the two boards run every
 * image in the same RAM budget. The stack starts at the top of DTCM and grows
 * down toward .bss; there is no heap.
 */

ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 2048K
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}

_estack = ORIGIN(RAM) + LENGTH(RAM);

INCLUDE sections.ld
