import Quantization.Serving

/-!
An activation equal to its zero point can still overflow the first
uncentered pair. The error changes the input of the second projection.
-/

open Quantization.Deployment

namespace ServingTest

def bytes (xs : Array UInt8) : ByteArray := ⟨xs⟩

def first : Site :=
  ⟨1, 2, 1, bytes #[249,129,4,0], bytes #[249,0,4,129],
    bytes #[0], bytes #[0], .signed #[0,3,2,1]⟩

def second : Site :=
  ⟨2, 2, 1, bytes #[127,127,128,0], bytes #[255,255,0,128],
    bytes #[0], bytes #[128], .unsigned⟩

def program : List Node := [.project 1 "Q", .opaqueOp "nonlinear", .project 2 "V"]
def good : Plan := ⟨program, program, [first, second]⟩

def broken : Site := { first with v := first.w, route := .signed #[0,1,2,3] }
def bad : Plan := { good with catalog := [broken, second] }

def ctx : Context Int :=
  ⟨fun _ state => if state == 0 then 1 else 0,
   fun name state => if name == "Q" then [⟨bytes #[253,253,253,253], 253⟩]
    else [⟨bytes #[if state == 1 then 255 else 0,1,0,0], 1⟩],
   fun _ result _ => match result with
    | some [[out]] => out
    | _ => -1⟩

def run : Scheduler := fun _ _ => sequential
def token (v : Int) : Option (Nat × Int) := if v == 32386 then some (7,v) else none

example : good.check = true := by decide +kernel
example : bad.check = false := by decide +kernel

example : generate (good.targetStep ctx run) token 2 0 = ([7,7],32386) := by decide +kernel
example : generate (bad.targetStep ctx run) token 2 0 = ([],1) := by decide +kernel

example (n : Nat) (state : Int) (policy : Scheduler) :
    generate (good.targetStep ctx policy) token n state =
      generate (good.referenceStep ctx) token n state :=
  generate_eq good (by decide +kernel) ctx policy token n state

end ServingTest
