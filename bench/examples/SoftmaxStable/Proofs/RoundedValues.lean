import VeriTile.Triton.Float.Rounded.SingleExponential
import Mathlib.Analysis.Complex.ExponentialBounds

namespace VeriTile.Bench.Examples.SoftmaxStable.RoundedFP.Numbers
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
open VeriTile.Bench.RoundedExt.Single
noncomputable section

theorem exp128_overflow : back.unary (some .fp32) .libdeviceExp (.fin 128)=.posInf := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  change nearestIn f24 (Real.exp 128)=.posInf
  apply single_overflow
  have h : (2 : ℝ) ^ (128 : ℕ) ≤ Real.exp 1 ^ (128 : ℕ) :=
    pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le _
  rw [← Real.exp_natCast_mul] at h
  norm_num at h ⊢
  exact h

theorem load128 : back.fp32Load (.fin 128)=.fin 128 := by
  rw [back_load]
  have h := nearestIn_rep f24 (by decide) 128 0 (by decide) (by decide) (by norm_num)
  simpa using h

theorem bf16_one : back.cast none .real .bf16 (.fin 1)=.fin 1 := by
  rw [back_store]
  have h := nearestIn_rep f8 (by decide) 1 0 (by decide) (by decide) (by norm_num)
  simpa using h

#axiomsClean exp128_overflow
#axiomsClean load128
#axiomsClean bf16_one
end
end VeriTile.Bench.Examples.SoftmaxStable.RoundedFP.Numbers
