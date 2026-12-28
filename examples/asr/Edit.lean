import Std

/-!
# Minimum word errors for variable-length ASR trajectories

Word identity is the only structure used. A path consumes a reference word,
a hypothesis word, or both. Insertions, deletions and substitutions cost one.
An alignment cannot borrow words from the next utterance.
-/

namespace ASR

variable {α : Type} [DecidableEq α]

inductive Align : List α → List α → Nat → Prop where
  | done : Align [] [] 0
  | del : Align xs ys n → Align (x :: xs) ys (n+1)
  | ins : Align xs ys n → Align xs (y :: ys) (n+1)
  | emit : Align xs ys n → Align (x :: xs) (y :: ys) (n + if x = y then 0 else 1)

structure Optimal (xs ys : List α) (n : Nat) : Prop where
  path : Align xs ys n
  lower : ∀ m, Align xs ys m → n ≤ m

variable {xs ys : List α} {n : Nat} {x y : α}

theorem Optimal.unique {m : Nat} (h : Optimal xs ys m) (k : Optimal xs ys n) : m = n :=
  Nat.le_antisymm (h.lower _ k.path) (k.lower _ h.path)

theorem Optimal.del (h : Optimal xs [] n) : Optimal (x :: xs) [] (n+1) := by
  refine ⟨.del h.path, ?_⟩
  intro m a
  cases a with
  | del h' => exact Nat.succ_le_succ (h.lower _ h')

theorem Optimal.ins (h : Optimal [] ys n) : Optimal [] (y :: ys) (n+1) := by
  refine ⟨.ins h.path, ?_⟩
  intro m a
  cases a with
  | ins h' => exact Nat.succ_le_succ (h.lower _ h')

def best (d i e : Nat) := min (d+1) (min (i+1) e)

theorem Optimal.next {d i e : Nat} (hd : Optimal xs (y :: ys) d)
    (hi : Optimal (x :: xs) ys i) (he : Optimal xs ys e) :
    Optimal (x :: xs) (y :: ys) (best d i (e + if x = y then 0 else 1)) := by
  unfold best
  constructor
  · have choice (a b : Nat) : min a b = a ∨ min a b = b := by omega
    rcases choice (d+1) (min (i+1) (e + if x = y then 0 else 1)) with h|h
    · rw [h]
      exact .del hd.path
    rw [h]
    rcases choice (i+1) (e + if x = y then 0 else 1) with h|h
    · rw [h]
      exact .ins hi.path
    rw [h]
    exact .emit he.path
  · intro m a
    cases a with
    | del h => have := hd.lower _ h; omega
    | ins h => have := hi.lower _ h; omega
    | emit h => have := he.lower _ h; omega

/- Rows start at the cost for the entire hypothesis. Each subsequent entry
   gives the optimum after dropping one more word from its front. -/
structure Row where
  now : Nat
  rest : List Nat

def empty : List α → Row
  | [] => ⟨0, []⟩
  | _ :: ys =>
    let tail := empty ys
    ⟨tail.now + 1, tail.now :: tail.rest⟩

def advance (x : α) : List α → Row → Row
  | [], row => ⟨row.now + 1, []⟩
  | y :: ys, ⟨d, e :: es⟩ =>
    let tail := advance x ys ⟨e, es⟩
    ⟨best d tail.now (e + if x = y then 0 else 1), tail.now :: tail.rest⟩
  | _ :: _, ⟨_, []⟩ => ⟨0, []⟩  -- impossible for a row satisfying Suffixes

def matrix : List α → List α → Row
  | [], ys => empty ys
  | x :: xs, ys => advance x ys (matrix xs ys)

inductive Suffixes (xs : List α) : List α → Row → Prop where
  | nil : Optimal xs [] d → Suffixes xs [] ⟨d, []⟩
  | cons {y : α} {ys : List α} : Optimal xs (y :: ys) d → Suffixes xs ys ⟨e, es⟩ →
      Suffixes xs (y :: ys) ⟨d, e :: es⟩

theorem Suffixes.head {r : Row} (h : Suffixes xs ys r) : Optimal xs ys r.now := by
  cases h <;> assumption

theorem empty_ok (ys : List α) : Suffixes [] ys (empty ys) := by
  induction ys with
  | nil => exact .nil ⟨.done, fun _ _ => Nat.zero_le _⟩
  | cons y ys ih => exact .cons ih.head.ins ih

theorem Suffixes.next (x : α) {r : Row} (h : Suffixes xs ys r) :
    Suffixes (x :: xs) ys (advance x ys r) := by
  induction h with
  | nil hd => exact .nil hd.del
  | cons hd he ih => exact .cons (hd.next ih.head he.head) ih

theorem matrix_ok (xs ys : List α) : Suffixes xs ys (matrix xs ys) := by
  induction xs with
  | nil => exact empty_ok ys
  | cons x xs ih => exact ih.next x

def cost (xs ys : List α) := (matrix xs ys).now

theorem minimum (xs ys : List α) : Optimal xs ys (cost xs ys) :=
  (matrix_ok xs ys).head

/-- Relabeling each utterance separately is sufficient. Labels for words that
    never occur together need not be globally consistent. -/
theorem relabel {β : Type} [DecidableEq β] (f : α → β)
    (same : ∀ a ∈ xs, ∀ b ∈ ys, f a = f b ↔ a = b) :
    cost (xs.map f) (ys.map f) = cost xs ys := by
  have empty_eq (zs : List α) : empty (zs.map f) = empty zs := by
    induction zs with
    | nil => rfl
    | cons z zs ih => simp only [List.map_cons, empty, ih]
  have step (a : α) (zs : List α) (eq : ∀ b ∈ zs, f a = f b ↔ a = b) (r : Row) :
      advance (f a) (zs.map f) r = advance a zs r := by
    induction zs generalizing r with
    | nil => rfl
    | cons z zs ih =>
      obtain ⟨d, _|⟨e, es⟩⟩ := r
      · rfl
      simp only [List.map_cons, advance, eq z (by simp),
                 ih (fun b hb => eq b (by simp [hb]))]
  unfold cost
  congr 1
  induction xs with
  | nil => exact empty_eq ys
  | cons x xs ih =>
    rw [List.map_cons, matrix, matrix, ih (fun a ha => same a (by simp [ha])),
        step x ys (same x (by simp))]

theorem Align.flip (a : Align xs ys n) : Align ys xs n := by
  induction a with
  | done => exact .done
  | del _ ih => exact .ins ih
  | ins _ ih => exact .del ih
  | @emit _ _ _ u v _ ih =>
    simp only [eq_comm (a := u) (b := v)]
    exact .emit ih

/-- Erasing the first reference word from an alignment costs at most one. -/
theorem Align.shorten (a : Align xs ys n) :
    ∀ z zs, xs = z :: zs → ∃ m, Align zs ys m ∧ m ≤ n + 1 := by
  induction a with
  | done => simp
  | del h _ =>
    rintro _ _ eq
    cases eq
    exact ⟨_, h, by omega⟩
  | ins _ ih =>
    intro z zs eq
    obtain ⟨m, hm, bound⟩ := ih z zs eq
    exact ⟨_, hm.ins, by omega⟩
  | emit h _ =>
    rintro _ _ eq
    cases eq
    exact ⟨_, h.ins, by omega⟩

theorem Optimal.prepend (h : Optimal xs ys n) :
    Optimal (x :: xs) (x :: ys) n := by
  constructor
  · simpa using (h.path.emit (x := x) (y := x))
  · intro m a
    cases a with
    | del h' =>
      obtain ⟨_, hp, hb⟩ := h'.flip.shorten x ys rfl
      exact Nat.le_trans (h.lower _ hp.flip) hb
    | ins h' =>
      obtain ⟨_, hp, hb⟩ := h'.shorten x xs rfl
      exact Nat.le_trans (h.lower _ hp) hb
    | emit h' => simpa using h.lower _ h'

theorem Align.append {us vs : List α} {m : Nat} (a : Align xs ys n) (b : Align us vs m) :
    Align (xs ++ us) (ys ++ vs) (m+n) := by
  induction a with
  | done => exact b
  | del _ ih => exact ih.del
  | ins _ ih => exact ih.ins
  | emit _ ih => rw [← Nat.add_assoc]; exact ih.emit

theorem Align.reverse (a : Align xs ys n) : Align xs.reverse ys.reverse n := by
  induction a with
  | done => exact .done
  | del _ ih =>
    rw [List.reverse_cons, Nat.add_comm]
    simpa using ih.append (Align.done.del (x := _))
  | ins _ ih =>
    rw [List.reverse_cons, Nat.add_comm]
    simpa using ih.append (Align.done.ins (y := _))
  | emit _ ih =>
    rw [List.reverse_cons, List.reverse_cons, Nat.add_comm]
    exact ih.append (by simpa using (Align.done.emit (x := _) (y := _)))

theorem Optimal.reverse (h : Optimal xs ys n) : Optimal xs.reverse ys.reverse n :=
  ⟨h.path.reverse, fun _ a => h.lower _ (by simpa using a.reverse)⟩

/-- Strip common prefixes, then repeat from the other end. Only mismatched
    spans require evaluating the dynamic program inside the kernel. -/
def strip (next : List α → List α → Nat) : List α → List α → Nat
  | x :: xs, y :: ys => if x = y then strip next xs ys else next (x :: xs) (y :: ys)
  | xs, ys => next xs ys

theorem strip_ok {next : List α → List α → Nat}
    (hn : ∀ xs ys, Optimal xs ys (next xs ys)) (xs ys : List α) :
    Optimal xs ys (strip next xs ys) := by
  induction xs generalizing ys with
  | nil => exact hn [] ys
  | cons x xs ih =>
    cases ys with
    | nil => exact hn _ _
    | cons y ys =>
      rw [strip]
      split
      · subst y
        exact (ih ys).prepend
      · exact hn _ _

def errors (xs ys : List α) :=
  strip (fun a b => strip cost a.reverse b.reverse) xs ys

theorem errors_ok (xs ys : List α) : Optimal xs ys (errors xs ys) := by
  apply strip_ok _ xs ys
  intro a b
  simpa using (strip_ok minimum a.reverse b.reverse).reverse

theorem optimal_of_aliases {β : Type} [DecidableEq β] (f : α → β)
    (same : ∀ a ∈ xs, ∀ b ∈ ys, f a = f b ↔ a = b)
    (h : Optimal (xs.map f) (ys.map f) n) : Optimal xs ys n := by
  have e := (minimum _ _).unique h
  rw [relabel f same] at e
  rw [← e]
  exact minimum _ _

/-- One row per utterance, even when the emitted word sequence is empty. -/
structure Utterance where
  reference : List Nat
  output : List Nat
  tokens : List Nat

/-- Zero is the end marker in the relabeled token stream. -/
def Utterance.stopped (u : Utterance) (limit : Nat) : Bool :=
  match u.tokens.reverse with
  | [] => false
  | last :: earlier =>
    !earlier.contains 0 && decide (u.tokens.length ≤ limit) &&
      decide (last = 0 ∨ u.tokens.length = limit)

def Ended (u : Utterance) (limit : Nat) : Prop :=
  ∃ prior last, u.tokens = prior ++ [last] ∧ 0 ∉ prior ∧ u.tokens.length ≤ limit ∧
    (last = 0 ∨ u.tokens.length = limit)

theorem stopped_ok (u : Utterance) (limit : Nat) (h : u.stopped limit = true) : Ended u limit := by
  unfold Utterance.stopped at h
  cases eq : u.tokens.reverse with
  | nil => simp [eq] at h
  | cons last prior =>
    simp [eq] at h
    have e : u.tokens = prior.reverse ++ [last] := by
      simpa using congrArg List.reverse eq
    exact ⟨_, _, e, by simpa using h.1.1, h.1.2, h.2⟩

inductive Corpus : List Utterance → Nat → Prop where
  | done : Corpus [] 0
  | cons {u : Utterance} {m k : Nat} {us : List Utterance} :
      Align u.reference u.output m → Corpus us k → Corpus (u :: us) (m+k)

def total : List Utterance → Nat
  | [] => 0
  | u :: us => errors u.reference u.output + total us

theorem corpus_minimum (us : List Utterance) :
    Corpus us (total us) ∧ ∀ k, Corpus us k → total us ≤ k := by
  induction us with
  | nil => exact ⟨.done, fun _ _ => Nat.zero_le _⟩
  | cons u us ih =>
    have h := errors_ok u.reference u.output
    refine ⟨.cons h.path ih.1, ?_⟩
    intro k a
    cases a with
    | cons p ps => exact Nat.add_le_add (h.lower _ p) (ih.2 _ ps)

def refs (us : List Utterance) := (us.map fun u => u.reference.length).sum
def steps (us : List Utterance) := (us.map fun u => u.tokens.length).sum

structure Verified (us : List Utterance) (limit n words decisions edits : Nat) : Prop where
  count : us.length = n
  reference : refs us = words
  tokens : steps us = decisions
  stop : ∀ u ∈ us, Ended u limit
  attainable : Corpus us edits
  lower : ∀ k, Corpus us k → edits ≤ k

theorem certify (us : List Utterance) (limit n words decisions edits : Nat)
    (h : us.length = n ∧ refs us = words ∧ steps us = decisions ∧
         us.all (·.stopped limit) = true ∧ total us = edits) :
    Verified us limit n words decisions edits := by
  obtain ⟨hn, hw, hd, hs, rfl⟩ := h
  have hc := corpus_minimum us
  exact ⟨hn, hw, hd, fun u hu => stopped_ok u limit (List.all_eq_true.mp hs u hu), hc.1, hc.2⟩

/-- The first generation step that sees a shared prefix but different winners.
    An ended sequence is compared with a missing next item. -/
def divergence : List Nat → List Nat → Option Nat
  | [], [] => none
  | x :: xs, y :: ys =>
    if x = y then (divergence xs ys).map Nat.succ else some 0
  | _, _ => some 0

theorem divergence_none (a b : List Nat) : divergence a b = none ↔ a = b := by
  induction a generalizing b with
  | nil => cases b <;> simp [divergence]
  | cons x xs ih =>
    cases b with
    | nil => simp [divergence]
    | cons y ys =>
      by_cases same : x = y <;> simp [divergence, same, ih]

theorem divergence_some {a b : List Nat} {i : Nat} (h : divergence a b = some i) :
    a.take i = b.take i ∧ a[i]? ≠ b[i]? := by
  induction a generalizing b i with
  | nil =>
    cases b with
    | nil => contradiction
    | cons => cases h; simp
  | cons x xs ih =>
    cases b with
    | nil => cases h; simp
    | cons y ys =>
      rw [divergence] at h
      split at h
      · subst y
        obtain ⟨j, e, rfl⟩ := Option.map_eq_some_iff.mp h
        simpa using ih e
      · cases h
        simp_all

def events (xs ys : List Utterance) :=
  (xs.zip ys).map fun p => divergence p.1.tokens p.2.tokens

def differentTexts (xs ys : List Utterance) :=
  (xs.zip ys).countP fun p => p.1.output != p.2.output

def textEdits (xs ys : List Utterance) :=
  total ((xs.zip ys).map fun p => ⟨p.2.output, p.1.output, p.1.tokens⟩)

def Compared (xs ys : List Utterance) (diff : List (Option Nat))
    (tokenChanges texts edits : Nat) : Prop :=
  xs.map Utterance.reference = ys.map Utterance.reference ∧ events xs ys = diff ∧
  (events xs ys).countP Option.isSome = tokenChanges ∧
  differentTexts xs ys = texts ∧ textEdits xs ys = edits

#print axioms certify
#print axioms optimal_of_aliases
#print axioms divergence_some

end ASR
