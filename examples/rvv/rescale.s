# Assemble in a temporary directory containing a case.bin built by check.py.
# Standalone RV64 Linux probe. No libc or target sysroot required.
# Each pass emits the sticky saturation flag followed by COUNT signed bytes.
    .ifndef COUNT
    .equ COUNT, 256
    .endif

    .section .rodata
    .balign 8
case:
    .incbin "case.bin"           # m, shift, input_zp, output_zp (4 x i64), input (COUNT x i8)
    .section .bss
result:
    .space COUNT + 1

    .section .text
    .global _start
    .option norelax
_start:
    la      a0, case
    ld      s0, 0(a0)           # m
    ld      s1, 8(a0)           # d = shift, 2 <= d <= 62
    ld      s2, 16(a0)          # input zero point
    ld      s3, 24(a0)          # output zero point
    li      s4, 2
    sll     s4, s4, s1
    addi    s4, s4, -1          # low d+1 bits, also for d = 62
    li      s5, 1
    sll     s5, s5, s1
    srli    s5, s5, 1           # half a step
    li      s6, 0               # pass 0 = RNE, 1 = RNU, 2 = RNU with tie correction
pass:
    seqz    t0, s6
    csrw    vxrm, t0
    csrwi   vxsat, 0
    la      t1, case
    addi    t1, t1, 32
    la      t2, result
    addi    t2, t2, 1
    li      t3, COUNT
chunk:
    # Cap AVL at 29 to exercise a partial tail even at larger VLEN.
    li      t4, 29
    bgtu    t3, t4, 1f
    mv      t4, t3
1:
    # The masked decrement feeds an unmasked add. Preserve inactive body
    # elements of v16. Tail elements are never read in this chunk.
    vsetvli t0, t4, e64, m8, ta, mu
    vle8.v  v4, (t1)
    vsext.vf8 v8, v4
    vsub.vx v8, v8, s2
    vmul.vx v8, v8, s0          # p = (x - input_zp) * m
    vssra.vx v16, v8, s1
    li      t5, 2
    bne     s6, t5, 2f
    # Correct only ties with an even lower neighbour, before narrowing.
    vand.vx v24, v8, s4
    vmseq.vx v0, v24, s5
    vadd.vi v16, v16, -1, v0.t
2:
    vadd.vx v16, v16, s3
    # Keep VLMAX constant. vnclip with shift zero narrows without re-rounding.
    vsetvli zero, zero, e32, m4, ta, ma
    vnclip.wi v24, v16, 0
    vsetvli zero, zero, e16, m2, ta, ma
    vnclip.wi v16, v24, 0
    vsetvli zero, zero, e8, m1, ta, ma
    vnclip.wi v24, v16, 0
    vse8.v  v24, (t2)
    add     t1, t1, t0
    add     t2, t2, t0
    sub     t3, t3, t0
    bnez    t3, chunk

    li      a0, 1
    la      a1, result
    csrr    t0, vxsat
    sb      t0, 0(a1)
    li      a2, COUNT + 1
    li      a7, 64              # write(1, result, COUNT + 1)
    ecall
    li      t0, COUNT + 1
    bne     a0, t0, failed
    addi    s6, s6, 1
    li      t0, 3
    bltu    s6, t0, pass
    li      a0, 0
    j       exit
failed:
    li      a0, 1
exit:
    li      a7, 93              # exit(status)
    ecall
