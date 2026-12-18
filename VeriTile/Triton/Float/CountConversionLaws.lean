import VeriTile.Triton.Float.CountConversion
import VeriTile.Triton.Float.WelfordInduction

/-! The bounded count recurrence in the software model.
The integer bound remains explicit. -/
namespace VeriTile.Triton.FP.CountConversion
open Structural Guarded ScalarArithmetic

set_option maxHeartbeats 1600000 in
/-- The concrete profile satisfies the complete bounded count recurrence
directly. This is a fact about that one model: the rounding axioms do not
imply it, so it certifies no step of a derivation. -/
theorem conversion_strict (rest : Algebra (FP.Value .fp32))
    (N : Nat) (hN : N ≤ limit) :
    WelfordInduction.CountConversion (Software.strictFP32 rest) N := by
  constructor
  · simp only [ScalarArithmetic.zero, Software.strictFP32_fromNat]
    have hZero : (Software.strictFP32 rest).literal (some .fp32) .real 0 =
        FP.Value.zero .fp32 := by
      simp [Software.strictFP32, Software.scalarFP32, Software.fp32Context]
    rw [hZero]
    exact Exact.count_zero
  · intro i hi
    simp only [ScalarArithmetic.add, ScalarArithmetic.one, Software.strictFP32_fromNat]
    have hOne : (Software.strictFP32 rest).literal (some .fp32) .real 1 =
        FP.Value.ofBits .fp32 0x3f800000 := by
      simp [Software.strictFP32, Software.scalarFP32, Software.fp32Context]
    rw [hOne, Software.strictFP32_add rest (some .fp32) .real _ _ rfl]
    have hc := Exact.count_successor i (lt_of_lt_of_le hi hN)
    rw [Exact.fromNat_one] at hc
    exact hc

#axiomsClean conversion_strict

end VeriTile.Triton.FP.CountConversion
