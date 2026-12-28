import Quantization.Pair.OrderGraph

/-!
# Turning sparse sharing witnesses into an explicit forbidden graph

Unpack the records used by each kind of lower bound and by the pointwise
routing bound. Every member of the resulting list names one edge at one
site. Repetition and both orientations of the same edge are harmless.
-/

namespace Quantization.Order.Cover.Graph

open Witness

structure Edge where
  i : Nat
  j : Nat
  token : Nat

def pair (label token : Nat) : Edge := ⟨2*label, 2*label+1, token⟩

def baseEdges (m : Nat) (data : Stream) : List Edge :=
  (List.range m).filterMap fun i =>
    if record data i = 0 then none else some (pair i (record data i))

def traceEdges (trace : Route.Trace) : List Edge :=
  (List.range trace.length).filterMap fun i =>
    if Route.token trace i = 0 then none else some (pair (Route.label trace i) (Route.token trace i))

def tie (e : Link) := [pair e.label e.a, pair e.label e.b]

def starEdges (m : Nat) (w : Witness.Star) : List Edge :=
  (w.ties.flatMap fun e => tie e.1 ++ tie e.2) ++
  (w.active.map fun e => pair e.1 e.2) ++
  (List.range (2*m)).filterMap fun j =>
    if w.row = j then none else some ⟨w.row, j, record w.blocked j⟩

def familyEdges (m : Nat) (data : Stream) (f : Family) : List Edge :=
  f.links.flatMap tie ++ (List.range (2*m)).filterMap fun j =>
    if f.clause.row = j ∨ f.permits data j = true then none
    else some ⟨f.clause.row, j, record f.blocked j⟩

def plain (m : Nat) (data : Stream) (trace : Route.Trace) :=
  baseEdges m data ++ traceEdges trace

def star (m : Nat) (data : Stream) (trace : Route.Trace) (w : Witness.Star) :=
  plain m data trace ++ starEdges m w

def families (m : Nat) (data : Stream) (trace : Route.Trace) (fs : List Family) :=
  plain m data trace ++ fs.flatMap (familyEdges m data)

def Seen (sites : List Site) (edges : List Edge) : Prop :=
  ∀ e ∈ edges, Binds sites e.i e.j e.token

def Sufficient (binding : List Site → Prop) (trace : Route.Trace) (edges : List Edge) : Prop :=
  ∀ sites, sites.length = trace.length → Seen sites edges → binding sites ∧ Route.BoundTo trace sites

variable {m : Nat} {data : Stream} {trace : Route.Trace} {sites : List Site} {a b : List Edge}

private theorem Seen.split (all : Seen sites (a ++ b)) : Seen sites a ∧ Seen sites b :=
  ⟨fun e h => all e (List.mem_append_left _ h), fun e h => all e (List.mem_append_right _ h)⟩

private theorem Seen.link {e : Link} (all : Seen sites (tie e)) : e.BoundTo sites :=
  ⟨all (pair e.label e.a) (by simp [tie]), all (pair e.label e.b) (by simp [tie])⟩

theorem plain_sufficient : Sufficient (Demands m data) trace (plain m data trace) := by
  intro sites length all
  obtain ⟨base, routes⟩ := all.split
  refine ⟨?_, length, ?_⟩
  · intro i hi nonzero
    exact base (pair i (record data i))
      (List.mem_filterMap.mpr ⟨i, List.mem_range.mpr hi, by simp [nonzero]⟩)
  · intro i hi nonzero
    exact routes (pair (Route.label trace i) (Route.token trace i))
      (List.mem_filterMap.mpr ⟨i, List.mem_range.mpr hi, by simp [nonzero]⟩)

theorem star_sufficient {w : Witness.Star} (small : w.center < trace.length) :
    Sufficient (w.BoundTo m data) trace (star m data trace w) := by
  intro sites length all
  obtain ⟨basic, rest⟩ := all.split
  obtain ⟨demands, routes⟩ := plain_sufficient sites length basic
  obtain ⟨both, blocked⟩ := rest.split
  obtain ⟨ties, active⟩ := both.split
  refine ⟨⟨by rwa [length], demands, ?_, ?_, ?_⟩, routes⟩
  · intro e he
    have h : Seen sites (tie e.1 ++ tie e.2) :=
      fun _ h => ties _ (List.mem_flatMap.mpr ⟨e, he, h⟩)
    exact ⟨h.split.1.link, h.split.2.link⟩
  · intro e he
    exact active (pair e.1 e.2) (List.mem_map.mpr ⟨e, he, rfl⟩)
  · intro j hj ne
    exact blocked ⟨w.row, j, record w.blocked j⟩
      (List.mem_filterMap.mpr ⟨j, List.mem_range.mpr hj, by simp [ne]⟩)

theorem families_sufficient {fs : List Family}
    (small : (fs.all fun f => f.clause.chain.all fun x => decide (x < trace.length)) = true) :
    Sufficient (Family.BindsAll m data fs) trace (families m data trace fs) := by
  intro sites length all
  obtain ⟨basic, rest⟩ := all.split
  obtain ⟨demands, routes⟩ := plain_sufficient sites length basic
  refine ⟨⟨demands, ?_⟩, routes⟩
  intro f hf
  have edges : Seen sites (familyEdges m data f) :=
    fun _ h => rest _ (List.mem_flatMap.mpr ⟨f, hf, h⟩)
  obtain ⟨ties, blocked⟩ := edges.split
  simp only [List.all_eq_true, decide_eq_true_eq] at small
  refine ⟨by rw [length]; exact small f hf, ?_, ?_⟩
  · intro e he
    apply Seen.link
    exact fun _ h => ties _ (List.mem_flatMap.mpr ⟨e, he, h⟩)
  · intro j hj ne needed
    exact blocked ⟨f.clause.row, j, record f.blocked j⟩
      (List.mem_filterMap.mpr ⟨j, List.mem_range.mpr hj, by simp [ne, needed]⟩)

end Quantization.Order.Cover.Graph
