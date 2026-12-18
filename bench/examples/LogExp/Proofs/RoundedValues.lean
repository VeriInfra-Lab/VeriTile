import VeriTile.Triton.Float.Rounded.NearestBinade
import Mathlib.Analysis.Complex.ExponentialBounds

namespace VeriTile.Bench.Examples.LogExp.RoundedFP.Numbers
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
open VeriTile.Bench.RoundedExt.Single
noncomputable section

def roundedE : ℝ := 2850325 / 1048576

theorem exp1_nearest : back.unary (some .fp32) .libdeviceExp (.fin 1) = .fin roundedE := by
  have h := nearestIn_binade f24 1 11401300 (Real.exp 1)
  have lo := Real.exp_one_gt_d9
  have hi := Real.exp_one_lt_d9
  have hr := h (by norm_num; linarith) (by norm_num;linarith) (by norm_num [Format.jmin])
    (by norm_num; rw [abs_lt]; constructor <;> linarith)
    (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  change nearestIn f24 (Real.exp 1) = .fin roundedE
  convert hr using 2 <;> norm_num [roundedE]

theorem log_roundedE_bounds : 1 - 3/(2:ℝ)^25 < Real.log roundedE ∧
    Real.log roundedE < 1 - 1/(2:ℝ)^25 := by
  have pos : 0 < roundedE := by norm_num [roundedE]
  have ep := Real.exp_pos 1
  have hp : 0 < roundedE / Real.exp 1 := div_pos pos ep
  have lo := Real.one_sub_inv_le_log_of_pos hp
  have hi := Real.log_le_sub_one_of_pos hp
  have e : Real.log (roundedE / Real.exp 1) = Real.log roundedE - 1 := by
    rw [Real.log_div pos.ne' ep.ne',Real.log_exp]
  rw [e] at lo hi
  have up : roundedE / Real.exp 1 < 1 - 1/(2:ℝ)^25 := by
    apply (div_lt_iff₀ ep).2
    norm_num [roundedE]
    linarith [Real.exp_one_gt_d9]
  have down : (roundedE / Real.exp 1)⁻¹ < 1 + 3/(2:ℝ)^25 := by
    rw [inv_div]
    apply (div_lt_iff₀ pos).2
    norm_num [roundedE]
    linarith [Real.exp_one_lt_d9]
  constructor <;> linarith

theorem log_exp1_nearest : back.unary (some .fp32) .libdeviceLog
    (back.unary (some .fp32) .libdeviceExp (.fin 1)) = .fin (1 - 1/(2:ℝ)^24) := by
  rw [exp1_nearest]
  have pos : 0 < roundedE := by norm_num [roundedE]
  have h := log_roundedE_bounds
  have g : 1/2 ≤ Real.log roundedE := by linarith [h.1]
  have g' : Real.log roundedE < 1 := by linarith [h.2]
  have n := nearestIn_binade f24 (-1) 16777215 (Real.log roundedE)
    (by norm_num;exact g) (by norm_num;exact g') (by norm_num [Format.jmin])
    (by norm_num; rw [abs_lt]; constructor <;> linarith [h.1,h.2]) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,pos.ne',not_lt.mpr pos.le]
  convert n using 2 <;> norm_num

#axiomsClean exp1_nearest
#axiomsClean log_exp1_nearest
end
end VeriTile.Bench.Examples.LogExp.RoundedFP.Numbers
