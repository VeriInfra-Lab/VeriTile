import VeriTile.Triton.Float.Rounded.SingleRows

namespace VeriTile.Bench.RoundedExt.Single
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
noncomputable section

/-- Monotonic nearest-even quantization keeps or exceeds the representable
overflow boundary. This uses the actual spacing, not a replacement rounding. -/
theorem single_overflow {x : ℝ} (hx : (2 : ℝ) ^ (128 : ℤ) ≤ x) : nearestIn f24 x = .posInf := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos _) hx
  have keep : roundQ 24 f24.jmin ((1 : ℤ) * (2 : ℝ) ^ (128 : ℤ)) = (1 : ℤ) * (2 : ℝ) ^ (128 : ℤ) :=
    roundQ_of_int_mul (p := 24) (by norm_num) f24.jmin 1 128 (by norm_num) (by norm_num [Format.jmin])
  have mono := roundQ_mono (p := 24) (by norm_num) f24.jmin
    (show ((1 : ℤ) : ℝ) * (2 : ℝ) ^ (128 : ℤ) ≤ x by simpa using hx)
  rw [keep] at mono
  have big : ¬ |roundQ f24.prec f24.jmin x| < (2 : ℝ) ^ (f24.emax + 1) := by
    have : (2 : ℝ) ^ (128 : ℤ) ≤ |roundQ 24 f24.jmin x| :=
      le_trans (by simpa using mono) (le_abs_self _)
    simpa using not_lt.mpr this
  unfold nearestIn
  rw [ite_eq_right big,ite_eq_left pos]

theorem exp0_exact : back.unary (some .fp32) .libdeviceExp (.fin 0)=.fin 1 := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  change nearestIn f24 1=.fin 1
  have h := nearestIn_rep f24 (by decide) 1 0 (by decide) (by decide) (by norm_num)
  simpa using h

#axiomsClean single_overflow
#axiomsClean exp0_exact
end
end VeriTile.Bench.RoundedExt.Single
