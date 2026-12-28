import Threshold

/-! Per-channel parameters from the pinned MobileNetV2 input convolution.
    Matched with evidence/stem/channels.json by the certificate runner. -/

namespace MobileNet.ImageNetV2.Threshold

def channels : List Channel := [
  ⟨3422843, 1073741824, 1752495685, 39⟩,
  ⟨9749437, 1073741824, 1247928028, 37⟩,
  ⟨14113989, 2147483648, 1806590706, 38⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨10052035, 8589934592, 1286660403, 40⟩,
  ⟨14417145, 8589934592, 1845394505, 40⟩,
  ⟨6219511, 1073741824, 1592194794, 38⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨4269045, 536870912, 1092875478, 37⟩,
  ⟨14484465, 4294967296, 1854011465, 39⟩,
  ⟨15074019, 2147483648, 1929474466, 38⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨6680141, 4294967296, 1710116078, 40⟩,
  ⟨6124175, 2147483648, 1567788777, 39⟩,
  ⟨10702475, 2199023255552, 1369916726, 48⟩,
  ⟨6687517, 2147483648, 1712004334, 39⟩,
  ⟨11868473, 4294967296, 1519164476, 39⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨8699049, 8589934592, 1113478273, 40⟩,
  ⟨9774959, 8589934592, 1251194759, 40⟩,
  ⟨9823129, 2147483648, 1257360519, 38⟩,
  ⟨6447967, 2147483648, 1650679532, 39⟩,
  ⟨2395087, 2147483648, 1226284507, 40⟩,
  ⟨7501693, 2147483648, 1920433399, 39⟩,
  ⟨14818387, 274877906944, 1896753568, 45⟩,
  ⟨5113687, 536870912, 1309103924, 37⟩,
  ⟨2932031, 8796093022208, 1501199931, 52⟩,
  ⟨15949167, 17179869184, 2041493414, 41⟩,
  ⟨10169781, 1073741824, 1301731977, 37⟩,
  ⟨4552945, 8589934592, 1165553881, 41⟩
  ]

theorem channel_count : channels.length = 32 := by decide

set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem checked : channels.all calibrated = true := by decide +kernel

theorem every_channel {c : Channel} (hc : c ∈ channels) : calibrated c = true :=
  (List.all_eq_true.mp checked) c hc

theorem mobileNet {c : Channel} {x : Int} (hc : c ∈ channels)
    (lo : -1073741824 ≤ x) (hi : x < 1073741824) {j : Nat} (hl : 1 ≤ j) (hu : j ≤ 255) :
    (j : Int) ≤ corrected c x ↔ reaches c x j :=
  corrected_iff (every_channel hc) lo hi hl hu

/-- Row 2676 of MatchedFrequency, cut position (38, 40, 4). The labels and
    downstream scores are measured. These are the integer facts at that site. -/
theorem muzzle_case :
    let c := channels[4]'(by decide)
    let x : Int := 114082
    candidate c x = 133 ∧ fixed c 134 = 114083 ∧
      target c 134 = 114082 ∧ corrected c x = 134 ∧
      (midpoint 134 - radius 134) * c.den < x * (c.num * 67108864) ∧
      x * (c.num * 67108864) < (midpoint 134 + radius 134) * c.den := by
  decide +kernel

structure Observation where
  channel : Nat
  acc : Int
  original : Int
  alternative : Int

/-- The single differing byte and its repaired value, both in signed int8 space. -/
def agrees (w : Observation) : Bool :=
  match channels[w.channel]? with
  | none => false
  | some c => decide (
      -1073741824 ≤ w.acc ∧ w.acc ≤ 16777216 ∧
      (candidate c w.acc : Int) - 128 = w.alternative ∧
      corrected c w.acc - 128 = w.original ∧
      (w.original = w.alternative + 1 ∨ w.original = w.alternative - 1))

theorem observed {w : Observation} (h : agrees w = true) :
    ∃ c, channels[w.channel]? = some c ∧
      (candidate c w.acc : Int) - 128 = w.alternative ∧
      (search (target c) w.acc 255 : Int) - 128 = w.original ∧
      (w.original = w.alternative + 1 ∨ w.original = w.alternative - 1) := by
  unfold agrees at h
  cases he : channels[w.channel]? with
  | none => simp [he] at h
  | some c =>
    simp only [he, decide_eq_true_eq] at h
    obtain ⟨lo, hi, code, fixed, delta⟩ := h
    have hc := every_channel (List.mem_of_getElem? he)
    rw [corrected_eq hc lo (by omega)] at fixed
    exact ⟨c, rfl, code, fixed, delta⟩

theorem observed_all {ws : List Observation} (h : ws.all agrees = true) (w : Observation)
    (hw : w ∈ ws) :
    ∃ c, channels[w.channel]? = some c ∧
      (candidate c w.acc : Int) - 128 = w.alternative ∧
      (search (target c) w.acc 255 : Int) - 128 = w.original ∧
      (w.original = w.alternative + 1 ∨ w.original = w.alternative - 1) :=
  observed (List.all_eq_true.mp h w hw)

end MobileNet.ImageNetV2.Threshold
