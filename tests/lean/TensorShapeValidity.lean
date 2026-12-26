import VeriTile.Triton.DSL
import VeriTile.Triton.Semantics.Step
import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit

/-! Triton 3.7.1 compiles a kernel only when every tensor it builds has
power-of-2 dimensions and at most 2^20 elements ("arange's range must be a
power of 2", "numel exceeds triton maximum tensor numel"). The check covers
the whole function, including both arms of a runtime `if`; a constexpr-false
arm is not compiled. A program violating it has no execution. -/

namespace VeriTile.Tests.TensorShapeValidity
open VeriTile.Triton
noncomputable section

/-- `x = tl.arange(0, N)` at an arbitrary `N`. -/
def arangeOf (N : Nat) : ComputeKernel :=
  .mk [] [] [.assign .nat [N] "x" (.alg (.arange N))]

/-- `x = tl.zeros([A, B], dtype=tl.float32)`. -/
def zerosOf (A B : Nat) : ComputeKernel :=
  .mk [] [] [.assign .real [A, B] "x" (.alg (.full [A, B] (.const 0)))]

/-- The same arange in an arm selected by `cond`. -/
def guarded (cond : Op .bool []) : ComputeKernel :=
  .mk [] [] [.ifThen cond [.assign .nat [6] "x" (.alg (.arange 6))]]

theorem power_of_two_executes {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (s : FP.Structural.State α) :
    (FP.Structural.exec M (arangeOf 8) s).isSome := by
  simp [arangeOf, FP.Structural.exec, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp_unfold,
    Option.bind]

theorem non_power_of_two_has_no_execution {α : Type} [Inhabited α]
    (M : FP.Structural.Algebra α) (s : FP.Structural.State α) :
    FP.Structural.exec M (arangeOf 6) s = none := by
  simp [arangeOf, FP.Structural.exec]

theorem zero_range_has_no_execution {α : Type} [Inhabited α]
    (M : FP.Structural.Algebra α) (s : FP.Structural.State α) :
    FP.Structural.exec M (arangeOf 0) s = none := by
  simp [arangeOf, FP.Structural.exec]

/-- 2048 × 1024 = 2^21 elements exceeds the limit although each dimension is
a power of 2; 1024 × 1024 does not. -/
theorem oversized_has_no_execution {α : Type} [Inhabited α]
    (M : FP.Structural.Algebra α) (s : FP.Structural.State α) :
    FP.Structural.exec M (zerosOf 2048 1024) s = none := by
  simp [zerosOf, FP.Structural.exec]

theorem largest_is_valid : (zerosOf 1024 1024).ShapesValid := by
  simp [zerosOf]

/-- A symbolic size is valid exactly when it is a power of 2 within the limit. -/
theorem symbolic_valid (N : Nat) :
    (arangeOf N).ShapesValid ↔ N.isPowerOfTwo ∧ N ≤ 1048576 := by
  simp [arangeOf]

/-- A constexpr-false arm is not compiled, so its shapes are not checked. -/
theorem constexpr_false_arm_unchecked : (guarded (.constBool Bool.false)).ShapesValid := by
  simp [guarded]

theorem constexpr_true_arm_checked : ¬ (guarded (.constBool Bool.true)).ShapesValid := by
  simp [guarded]

/-- A runtime condition compiles both arms: the invalid arm is rejected even
when it would not be taken. -/
theorem runtime_arm_checked : ¬ (guarded (.ref .bool [] "c")).ShapesValid := by
  simp [guarded]

/-- The exact-real semantics applies the same rule. -/
theorem exact_non_power_of_two_has_no_execution (s : BlockState) :
    VeriTile.Triton.exec ⟨[], [], [.assign .nat [6] "x" (.arange 6)]⟩ s = none := by
  simp [VeriTile.Triton.exec]

#axiomsClean power_of_two_executes
#axiomsClean non_power_of_two_has_no_execution
#axiomsClean zero_range_has_no_execution
#axiomsClean oversized_has_no_execution
#axiomsClean largest_is_valid
#axiomsClean symbolic_valid
#axiomsClean constexpr_false_arm_unchecked
#axiomsClean constexpr_true_arm_checked
#axiomsClean runtime_arm_checked
#axiomsClean exact_non_power_of_two_has_no_execution

end
end VeriTile.Tests.TensorShapeValidity
