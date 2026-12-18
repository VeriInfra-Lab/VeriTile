/-
VeriTile.Triton.Float.MachineModel

The machine model of the parametric evaluators: a rounding model for
floating-point values and an integer mode for integer results.

A `RoundingModel` is a machine model with exact integers, by coercion, so
`⊨[R]` keeps its meaning. Triton 3.7.1's integer arithmetic is
`MachineModel.triton R` (written `triton R`): integer results keep their low
bits, as in its default configuration. `MachineModel.tritonDebug R` is its
`debug=True` configuration, in which an overflowing `+`, `-` or `*` below 64
bits stops the program. `MachineModel.strict R` gives a value only when every
integer result lies in its type; under it all modes agree
(`VeriTile.Triton.Float.IntSimulation`).
-/

import VeriTile.Triton.Float.RoundingModel
import VeriTile.Triton.Core.Ast

namespace VeriTile.Triton

/-- A rounding model for floating-point values and an integer mode. -/
structure MachineModel where
  round : RoundingModel
  int : IntMode := .exact

/-- A rounding model computes integers exactly. -/
instance : Coe RoundingModel MachineModel := ⟨fun R => { round := R }⟩

namespace MachineModel

/-- Triton 3.7.1's default configuration: integer results keep their low bits. -/
def triton (R : RoundingModel) : MachineModel := { round := R, int := .wrap }

/-- Triton 3.7.1 with `debug=True`: an integer `+`, `-` or `*` below 64 bits
outside its type stops the program. -/
def tritonDebug (R : RoundingModel) : MachineModel := { round := R, int := .trap }

/-- Every integer result must lie in its type. -/
def strict (R : RoundingModel) : MachineModel := { round := R, int := .strict }

/-- The same rounding with another integer mode. -/
def withInt (M : MachineModel) (m : IntMode) : MachineModel := { M with int := m }

@[simp] theorem coe_round (R : RoundingModel) : (R : MachineModel).round = R := rfl
@[simp] theorem coe_int (R : RoundingModel) : (R : MachineModel).int = .exact := rfl
@[simp] theorem triton_round (R : RoundingModel) : (triton R).round = R := rfl
@[simp] theorem triton_int (R : RoundingModel) : (triton R).int = .wrap := rfl
@[simp] theorem tritonDebug_round (R : RoundingModel) : (tritonDebug R).round = R := rfl
@[simp] theorem tritonDebug_int (R : RoundingModel) : (tritonDebug R).int = .trap := rfl
@[simp] theorem strict_round (R : RoundingModel) : (strict R).round = R := rfl
@[simp] theorem strict_int (R : RoundingModel) : (strict R).int = .strict := rfl
@[simp] theorem withInt_round (M : MachineModel) (m : IntMode) : (M.withInt m).round = M.round := rfl
@[simp] theorem withInt_int (M : MachineModel) (m : IntMode) : (M.withInt m).int = m := rfl

/-- Whether `for i in range(start, stop, step)` ends at `stop`. Triton 3.7.1
lowers the loop to `scf.for`, whose LLVM form adds the step to the int32
index with a wrapping `add`, unchecked even with `debug=True`, and goes on
while the sum is below `stop`. A loop whose last index plus the step passes
2^31 - 1 does not end at `stop`, and the machine modes give it no value. The
exact mode always ends it at `stop`. A loop with int64 bounds has an int64
index in Triton; the condition is stronger than it needs to be there. -/
def LoopEnds (M : MachineModel) (start stop : Int) (step : Nat) : Prop :=
  M.int = .exact ∨ stop ≤ start ∨ start + step * ((stop - start - 1) / step + 1) < 2 ^ 31

instance (M : MachineModel) (start stop : Int) (step : Nat) :
    Decidable (M.LoopEnds start stop step) := by
  unfold LoopEnds; infer_instance

@[simp] theorem loopEnds_coe (R : RoundingModel) (start stop : Int) (step : Nat) :
    (R : MachineModel).LoopEnds start stop step := Or.inl rfl

/-- A loop that ends in the strict mode ends in every mode. -/
theorem loopEnds_of_strict {R : RoundingModel} {start stop : Int} {step : Nat}
    (h : (strict R).LoopEnds start stop step) (m : IntMode) :
    (⟨R, m⟩ : MachineModel).LoopEnds start stop step := by
  rcases h with h | h
  · simp [strict] at h
  · exact Or.inr h

end MachineModel

/-- `triton R`: Triton 3.7.1's machine model with rounding `R`. -/
syntax:max "triton " ident : term
macro_rules
  | `(triton $R:ident) => `(MachineModel.triton $R)

end VeriTile.Triton
