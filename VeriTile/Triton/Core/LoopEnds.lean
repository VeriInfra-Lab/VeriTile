/-
VeriTile.Triton.Core.LoopEnds

When a `range` loop ends at its bound, in each integer mode. Shared by the
real-valued and the structural execution semantics.
-/

import VeriTile.Triton.Core.Ast

namespace VeriTile.Triton.IntMode

/-- Whether `for i in range(start, stop, step)` ends at `stop`. Triton 3.7.1
lowers the loop to `scf.for`, whose LLVM form adds the step to the int32
index with a wrapping `add`, unchecked even with `debug=True`, and goes on
while the sum is below `stop`. A loop whose last index plus the step passes
2^31 - 1 does not end at `stop`, and the machine modes give it no value. The
exact mode always ends it at `stop`. A loop with int64 bounds has an int64
index in Triton; the condition is stronger than it needs to be there. -/
def LoopEnds (m : IntMode) (start stop : Int) (step : Nat) : Prop :=
  m = .exact ∨ stop ≤ start ∨ start + step * ((stop - start - 1) / step + 1) < 2 ^ 31

instance (m : IntMode) (start stop : Int) (step : Nat) : Decidable (m.LoopEnds start stop step) := by
  unfold LoopEnds; infer_instance

@[simp] theorem loopEnds_exact (start stop : Int) (step : Nat) :
    IntMode.exact.LoopEnds start stop step := Or.inl rfl

/-- A loop that ends in the strict mode ends in every mode. -/
theorem LoopEnds.of_strict {start stop : Int} {step : Nat}
    (h : IntMode.strict.LoopEnds start stop step) (m : IntMode) : m.LoopEnds start stop step := by
  rcases h with h | h
  · cases h
  · exact Or.inr h

end VeriTile.Triton.IntMode
