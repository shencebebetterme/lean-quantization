import Quantization.Pair.CensusInput

/-!
# Replaying recorded i32 probe responses without loading the weights

A packed row stores two u32 coordinates, u8 probe length, u16 static count
and little-endian signed 32-bit outputs. Word zero is the -255 anchor.
Word one is the all-zero real input. The remaining words are the tiles.
-/

namespace Quantization.Pair.Census.Records

def site (r : Nat) := r % 2^32
def column (r : Nat) := (r >>> 32) % 2^32
def size (r : Nat) := (r >>> 64) % 256
def target (r : Nat) := (r >>> 72) % 65536

def read (r j : Nat) : Int :=
  let bits : Nat := (r >>> (88 + j*32)) % 2^32
  if bits < 2147483648 then bits else (bits : Int) - 4294967296

def scan (r : Nat) : Nat :=
  ((List.range (size r - 2)).map fun j => (decode (read r (j+2))).toNat).sum

def Agrees (r : Nat) : Prop :=
  3 ≤ size r ∧ size r ≤ 35 ∧ r < 1 <<< (88 + 32*size r) ∧
    0 < target r ∧ scan r = target r ∧
    decode (read r 0) = 0 ∧ decode (read r 1) = (target r : Int) % 255

instance (r : Nat) : Decidable (Agrees r) := by unfold Agrees; infer_instance

structure Stats where
  columns : Nat
  pairs : Nat
  nonzero : Nat
  peak : Nat
  maxCount : Nat
  deriving DecidableEq

def merge (a b : Stats) : Stats :=
  ⟨a.columns + b.columns, a.pairs + b.pairs, a.nonzero + b.nonzero,
   max a.peak b.peak, max a.maxCount b.maxCount⟩

def obs (r : Nat) : Stats :=
  ⟨1, target r, if read r 1 = 0 then 0 else 1, (read r 1).natAbs, target r⟩

def stats : List Nat → Stats
  | [] => ⟨0,0,0,0,0⟩
  | r :: rs => merge (obs r) (stats rs)

theorem merge_assoc (a b c : Stats) : merge (merge a b) c = merge a (merge b c) := by
  simp [merge, Nat.add_assoc, Nat.max_assoc]

theorem stats_append (xs ys : List Nat) :
    stats (xs ++ ys) = merge (stats xs) (stats ys) := by
  induction xs with
  | nil => simp [stats, merge]
  | cons x xs ih =>
    rw [List.cons_append, stats, stats, ih, merge_assoc]

def Report (xs : List Nat) (s : Stats) : Prop :=
  (∀ r ∈ xs, Agrees r) ∧ stats xs = s

theorem checked {xs : List Nat} {s : Stats}
    (h : xs.all (fun r => decide (Agrees r)) = true ∧ stats xs = s) : Report xs s := by
  simpa only [Report, List.all_eq_true, decide_eq_true_eq] using h

theorem combine {xs ys : List Nat} {a b : Stats}
    (hx : Report xs a) (hy : Report ys b) :
    Report (xs ++ ys) (merge a b) := by
  refine ⟨?_, by rw [stats_append, hx.2, hy.2]⟩
  intro r hr
  exact (List.mem_append.mp hr).elim (hx.1 r) (hy.1 r)

theorem total (xs : List Nat) (s : Stats) (h : Report xs s) :
    s.columns = xs.length ∧ s.pairs = (xs.map scan).sum ∧
      ∀ r ∈ xs, scan r = target r ∧ (read r 1).natAbs ≤ s.peak := by
  rw [← h.2]
  have ok := h.1
  clear h
  induction xs with
  | nil => simp [stats]
  | cons r rs ih =>
    have hit := (ok r (by simp)).2.2.2.2.1
    have tail := ih (fun x hx => ok x (by simp [hx]))
    rw [stats, List.length_cons, List.map_cons, List.sum_cons, List.forall_mem_cons]
    simp only [merge, obs, tail.1, tail.2.1, hit]
    refine ⟨by omega, trivial, ⟨trivial, Nat.le_max_left _ _⟩, ?_⟩
    intro x hx
    obtain ⟨eq, le⟩ := tail.2.2 x hx
    exact ⟨eq, Nat.le_trans le (Nat.le_max_right _ _)⟩

end Quantization.Pair.Census.Records
