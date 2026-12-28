// Read the CPUID and XCR0 inputs relevant to MLAS dispatch, under the same
// launcher as the inference process. Linux x86-64, GCC or Clang.
#include <cpuid.h>
#include <stdio.h>

int main(void) {
    unsigned a, b, c, d, xcr0;
    __cpuid(1, a, b, c, d);
    const unsigned need = bit_FMA | bit_AVX | bit_OSXSAVE;
    if ((c & need) != need) return 1;
    __asm__("xgetbv" : "=a"(xcr0), "=d"(d) : "c"(0));
    __cpuid_count(7, 0, a, b, c, d);
    if ((xcr0 & 6) != 6 || !(b & bit_AVX2)) return 1;
    const unsigned core = bit_AVX512F | bit_AVX512BW | bit_AVX512DQ | bit_AVX512VL;
    const unsigned vnni512 = (b & core) == core && (xcr0 & 0xe0) == 0xe0 && (c & (1u << 11));
    const unsigned avx512f = !!(b & bit_AVX512F);
    const unsigned amx = !!(d & (1u << 24));
    __cpuid_count(7, 1, a, b, c, d);
    printf("avx2=1 fma=1 xcr0=0x%x avx512f=%u avx512vnni=%u avxvnni=%u "
           "avxvnniint8=%u amxtile=%u\n",
           xcr0, avx512f, vnni512, (a >> 4) & 1, (d >> 4) & 1, amx);
    return 0;
}
