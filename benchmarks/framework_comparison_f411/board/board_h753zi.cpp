/**
* Copyright (c) 2026 Dan McLeran
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

// Bare-metal NUCLEO-H753ZI support: vector table, reset handler, 400 MHz
// clock tree, USART3 on the ST-LINK virtual COM port, DWT cycle counter, L1
// caches and stack painting. No vendor HAL or CMSIS device headers; register
// addresses are from RM0433 (STM32H742/743/753/750) and, for the cache
// maintenance registers, the ARMv7-M Architecture Reference Manual.
//
// Supply: the board's LDO, then voltage scale 1 (VOS1), which allows a 400
// MHz core. Clock: HSI 64 MHz -> PLL1 (M=4, N=50, P=2) -> 400 MHz core; the
// AXI and AHB buses at 200 MHz and every APB at 100 MHz, the limits at VOS1.
// Flash: two wait states with WRHIGHFREQ = 2, RM0433's setting for a 200 MHz
// AXI clock at VOS1. The instruction and data caches are on, so weights read
// from flash go through the data cache. .data, .bss and the stack are in the
// 128 KB DTCM (see stm32h753zi.ld).

#include "board.hpp"

extern "C"
{
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;
extern uint32_t _estack;

void __libc_init_array();
void Reset_Handler();
void Default_Handler();

// __libc_init_array calls _init; with -nostartfiles nothing else defines it.
void _init()
{
}
}

namespace
{

inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

inline void barrier()
{
    __asm volatile ("dsb\n\tisb" ::: "memory");
}

constexpr uint32_t RCC_CR        = 0x58024400u;
constexpr uint32_t RCC_CFGR      = 0x58024410u;
constexpr uint32_t RCC_D1CFGR    = 0x58024418u;
constexpr uint32_t RCC_D2CFGR    = 0x5802441Cu;
constexpr uint32_t RCC_D3CFGR    = 0x58024420u;
constexpr uint32_t RCC_PLLCKSELR = 0x58024428u;
constexpr uint32_t RCC_PLLCFGR   = 0x5802442Cu;
constexpr uint32_t RCC_PLL1DIVR  = 0x58024430u;
constexpr uint32_t RCC_AHB4ENR   = 0x580244E0u;
constexpr uint32_t RCC_APB1LENR  = 0x580244E8u;
constexpr uint32_t PWR_CSR1      = 0x58024804u;
constexpr uint32_t PWR_CR3       = 0x5802480Cu;
constexpr uint32_t PWR_D3CR      = 0x58024818u;
constexpr uint32_t FLASH_ACR     = 0x52002000u;
constexpr uint32_t GPIOD_MODER   = 0x58020C00u;
constexpr uint32_t GPIOD_AFRH    = 0x58020C24u;
constexpr uint32_t USART3_CR1    = 0x40004800u;
constexpr uint32_t USART3_BRR    = 0x4000480Cu;
constexpr uint32_t USART3_ISR    = 0x4000481Cu;
constexpr uint32_t USART3_TDR    = 0x40004828u;
constexpr uint32_t SCB_CCR       = 0xE000ED14u;
constexpr uint32_t SCB_CCSIDR    = 0xE000ED80u;
constexpr uint32_t SCB_CSSELR    = 0xE000ED84u;
constexpr uint32_t SCB_CPACR     = 0xE000ED88u;
constexpr uint32_t SCB_ICIALLU   = 0xE000EF50u;
constexpr uint32_t SCB_DCISW     = 0xE000EF60u;
constexpr uint32_t DEMCR         = 0xE000EDFCu;
constexpr uint32_t DWT_CTRL      = 0xE0001000u;
constexpr uint32_t DWT_CYCCNT    = 0xE0001004u;
constexpr uint32_t DWT_LAR       = 0xE0001FB0u;
constexpr uint32_t kPaint        = 0xA5A5A5A5u;

void clockInit()
{
    // LDO supply (LDOEN, BYPASS clear). The supply configuration can be
    // written once per power-on; wait until the supply is ready.
    reg(PWR_CR3) = (reg(PWR_CR3) & ~1u) | (1u << 1);
    while ((reg(PWR_CSR1) & (1u << 13)) == 0u) // ACTVOSRDY
    {
    }
    // Voltage scale 1.
    reg(PWR_D3CR) |= (3u << 14);
    while ((reg(PWR_D3CR) & (1u << 13)) == 0u) // VOSRDY
    {
    }

    // Two wait states and WRHIGHFREQ = 2, before raising the clock.
    reg(FLASH_ACR) = 2u | (2u << 4);
    while ((reg(FLASH_ACR) & 0x3Fu) != 0x22u)
    {
    }

    // PLL1 from the HSI: DIVM1 = 4 gives a 16 MHz input (range 8 to 16 MHz),
    // DIVN1 = 50 a VCO of 800 MHz (wide range), DIVP1 = 2 a 400 MHz output.
    reg(RCC_PLLCKSELR) = (reg(RCC_PLLCKSELR) & ~((0x3Fu << 4) | 3u)) | (4u << 4);
    reg(RCC_PLLCFGR) = (3u << 2) | (1u << 16);                 // PLL1RGE = 8-16 MHz, DIVP1EN
    reg(RCC_PLL1DIVR) = 49u | (1u << 9) | (3u << 16) | (1u << 24); // N=50, P=2, Q=4, R=2
    reg(RCC_CR) |= (1u << 24);                                  // PLL1ON
    while ((reg(RCC_CR) & (1u << 25)) == 0u)                    // PLL1RDY
    {
    }

    // Core /1, AXI/AHB /2 (HPRE), every APB /2, then switch the system clock to PLL1.
    reg(RCC_D1CFGR) = 0x8u | (0x4u << 4);
    reg(RCC_D2CFGR) = (0x4u << 4) | (0x4u << 8);
    reg(RCC_D3CFGR) = (0x4u << 4);
    reg(RCC_CFGR) = (reg(RCC_CFGR) & ~7u) | 3u;
    while (((reg(RCC_CFGR) >> 3) & 7u) != 3u)
    {
    }
}

void uartInit()
{
    reg(RCC_AHB4ENR) |= (1u << 3);    // GPIODEN
    reg(RCC_APB1LENR) |= (1u << 18);  // USART3EN
    const uint32_t enabled = reg(RCC_APB1LENR); // read back: the enable takes effect before the first access
    (void)enabled;

    // PD8 = USART3_TX: alternate function 7.
    reg(GPIOD_MODER) = (reg(GPIOD_MODER) & ~(3u << 16)) | (2u << 16);
    reg(GPIOD_AFRH) = (reg(GPIOD_AFRH) & ~0xFu) | 7u;

    // 115200 baud from the default kernel clock, PCLK1 = 100 MHz, oversampling by 16.
    reg(USART3_BRR) = 868u;
    reg(USART3_CR1) = (1u << 3) | 1u; // TE, UE
}

void cacheInit()
{
    // Instruction cache: invalidate, then enable.
    barrier();
    reg(SCB_ICIALLU) = 0u;
    barrier();
    reg(SCB_CCR) |= (1u << 17); // IC
    barrier();

    // Data cache: invalidate every line of the L1 data cache by set and way,
    // then enable. The Cortex-M7's DCISW takes the set at bit 5 and the way
    // at bit 30 (32-byte lines, four ways).
    reg(SCB_CSSELR) = 0u;
    barrier();
    const uint32_t ccsidr = reg(SCB_CCSIDR);
    const uint32_t sets = (ccsidr >> 13) & 0x7FFFu;
    const uint32_t ways = (ccsidr >> 3) & 0x3FFu;
    for (uint32_t s = 0; s <= sets; ++s)
    {
        for (uint32_t w = 0; w <= ways; ++w)
        {
            reg(SCB_DCISW) = (s << 5) | (w << 30);
        }
    }
    barrier();
    reg(SCB_CCR) |= (1u << 16); // DC
    barrier();
}

void putChar(char c)
{
    if (c == '\n')
    {
        putChar('\r');
    }
    while ((reg(USART3_ISR) & (1u << 7)) == 0u) // TXE
    {
    }
    reg(USART3_TDR) = static_cast<uint8_t>(c);
}

} // namespace

extern "C"
{

void board_init(void)
{
    clockInit();
    uartInit();
    cacheInit();
    reg(DEMCR) |= (1u << 24);   // TRCENA
    reg(DWT_LAR) = 0xC5ACCE55u; // the Cortex-M7's DWT ignores writes while locked
    reg(DWT_CYCCNT) = 0;
    reg(DWT_CTRL) |= 1u;        // CYCCNTENA
}

uint32_t board_cycles(void)
{
    return reg(DWT_CYCCNT);
}

void board_puts(const char* s)
{
    while (*s)
    {
        putChar(*s++);
    }
}

void board_put_u32(uint32_t v)
{
    char buffer[11];
    int i = 10;
    buffer[i] = 0;
    do
    {
        buffer[--i] = static_cast<char>('0' + v % 10u);
        v /= 10u;
    }
    while (v);
    board_puts(buffer + i);
}

void board_put_i32(int32_t v)
{
    if (v < 0)
    {
        putChar('-');
        board_put_u32(static_cast<uint32_t>(-(v + 1)) + 1u);
    }
    else
    {
        board_put_u32(static_cast<uint32_t>(v));
    }
}

void board_put_hex(uint32_t v)
{
    board_puts("0x");
    for (int s = 28; s >= 0; s -= 4)
    {
        putChar("0123456789ABCDEF"[(v >> s) & 0xFu]);
    }
}

void board_flush(void)
{
    while ((reg(USART3_ISR) & (1u << 6)) == 0u) // TC
    {
    }
}

__attribute__((noinline)) void board_stack_paint(void)
{
    uint32_t sp;
    __asm volatile ("mov %0, sp" : "=r"(sp));
    for (uint32_t* p = &_ebss; p < reinterpret_cast<uint32_t*>(sp - 64u); ++p)
    {
        *p = kPaint;
    }
}

uint32_t board_stack_used(void)
{
    const uint32_t* p = &_ebss;
    while (p < &_estack && *p == kPaint)
    {
        ++p;
    }
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&_estack) - reinterpret_cast<uintptr_t>(p));
}

uint32_t board_static_ram(void)
{
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&_ebss) - reinterpret_cast<uintptr_t>(&_sdata));
}

void Reset_Handler()
{
    // Full access to CP10/CP11 before any floating-point instruction runs.
    reg(SCB_CPACR) |= (0xFu << 20);
    __asm volatile ("dsb\n\tisb" ::: "memory");

    uint32_t* src = &_sidata;
    for (uint32_t* dst = &_sdata; dst < &_edata;)
    {
        *dst++ = *src++;
    }
    for (uint32_t* dst = &_sbss; dst < &_ebss;)
    {
        *dst++ = 0u;
    }

    __libc_init_array();

    // ISO C++ forbids calling main from the program, so branch to it the way
    // a C runtime's crt0 would.
    __asm volatile ("bl main" ::: "r0", "r1", "r2", "r3", "r12", "lr", "memory", "cc");

    for (;;)
    {
        // An infinite loop with no side effects is undefined behaviour in
        // C++ (forward progress), and clang deletes it: execution then falls
        // through into whatever function the linker placed next.
        __asm volatile ("" ::: "memory");
    }
}

void Default_Handler()
{
    board_puts("\n# FAULT\n");
    for (;;)
    {
        // An infinite loop with no side effects is undefined behaviour in
        // C++ (forward progress), and clang deletes it: execution then falls
        // through into whatever function the linker placed next.
        __asm volatile ("" ::: "memory");
    }
}

} // extern "C"

// The core exceptions only; no peripheral interrupts are enabled.
__attribute__((section(".isr_vector"), used))
void (* const gVectorTable[16])() =
{
    reinterpret_cast<void (*)()>(&_estack),
    Reset_Handler,
    Default_Handler, // NMI
    Default_Handler, // HardFault
    Default_Handler, // MemManage
    Default_Handler, // BusFault
    Default_Handler, // UsageFault
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    Default_Handler, // SVCall
    Default_Handler, // DebugMonitor
    nullptr,
    Default_Handler, // PendSV
    Default_Handler, // SysTick
};
