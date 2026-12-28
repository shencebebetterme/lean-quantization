import Quantization.ScoreCohort

open Quantization.Score

-- Exact values in least-subnormal units.
example : decode 1 = 1 ∧ decode (sign + 1) = -1 := by decide +kernel
example : decode (bin - 1) = bin - 1 ∧ decode bin = bin := by decide +kernel
example : decode 0x3ff0000000000000 = 2^1074 := by decide +kernel
example : decode 0xbfe0000000000000 = -(2^1073) := by decide +kernel
example : finite 0x7fefffffffffffff ∧ finite 0xffefffffffffffff := by decide +kernel
example : ¬finite 0x7ff0000000000000 ∧ ¬finite 0xfff0000000000000 ∧
    ¬finite 0x7ff8000000000001 ∧ ¬finite 0xfff0000000000001 ∧ ¬finite (2^64) := by
  decide +kernel

#print axioms decode_le_iff

-- Lanes are listed in little-endian order from least to most significant.
private def pair (a b : Nat) := a + (b <<< 64)
private def minusTwo := 0xc000000000000000
private def minusOne := 0xbff0000000000000
private def one := 0x3ff0000000000000

-- All negative. The signed comparison accepts the larger exact value.
example : accept 2 (pair minusTwo minusOne) 1 = true ∧
    accept 2 (pair minusTwo minusOne) 0 = false := by decide +kernel
-- The earlier negative lane has greater magnitude than the positive winner.
example : accept 2 (pair minusTwo one) 1 = true := by decide +kernel
-- Opposite signed zeros tie both ways. The saved winner must be first.
example : accept 2 (pair sign 0) 0 = true ∧ accept 2 (pair sign 0) 1 = false ∧
    accept 2 (pair 0 sign) 0 = true ∧ accept 2 (pair 0 sign) 1 = false := by decide +kernel
example : accept 2 (pair one one) 0 = true ∧ accept 2 (pair one one) 1 = false ∧
    accept 2 (pair minusOne minusOne) 1 = false := by decide +kernel
-- Largest finite positive candidate, smallest positive subnormal competitor.
example : accept 2 (pair 1 (limit-1)) 1 = true := by decide +kernel
-- First and last values in the finite negative range.
example : accept 2 (pair (sign + limit - 1) (sign + limit - 2)) 1 = true ∧
    accept 2 (pair (sign + 1) sign) 1 = true ∧
    accept 2 (pair (sign + 1) 0) 0 = false := by decide +kernel
-- Nonfinite losers, including negative infinity, still invalidate the row.
example : accept 2 (pair one (sign + limit)) 0 = false ∧
    accept 2 (pair 0xfff8000000000000 one) 1 = false ∧
    accept 2 (pair one limit) 1 = false := by decide +kernel
-- Empty input, out-of-range indices, stray high bits and invalid labels.
example : accept 0 0 0 = false ∧ accept 1 one 1 = false ∧
    Row.check 1 ⟨0, radix, 0, 0, 0⟩ = false ∧
    Row.check 1 ⟨0, 0, 0, 0, 1⟩ = false := by decide +kernel

private def exRows : List Row :=
  [⟨pair sign 0, pair minusTwo one, 0, 1, 0⟩, ⟨pair 1 0, pair 0 1, 0, 1, 1⟩]
private theorem counted : Checked 2 0 exRows ⟨2,1,1,[0,1],[0],[1],[]⟩ :=
  verify_iff.mp (by decide +kernel)
example : summarize 0 (exRows.map (Row.recomputed 1)) = ⟨2,1,1,[0,1],[0],[1],[]⟩ :=
  counted.from_bytes
-- A plausible count with the transition IDs reversed must fail.
example : verify 2 0 exRows ⟨2,1,1,[0,1],[1],[0],[]⟩ = false := by decide +kernel

#print axioms Checked.from_bytes
#print axioms Checked.change_iff
