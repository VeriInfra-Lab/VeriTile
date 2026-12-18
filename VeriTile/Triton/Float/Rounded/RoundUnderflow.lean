import VeriTile.Triton.Float.Rounded.Roundings
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.RoundedExt
open VeriTile.Bench.Nearest
noncomputable section

/-- Strictly below half the minimum subnormal spacing, nearest-even
rounding underflows to zero. The proof uses the actual minimum spacing
of the selected format, rather than replacing all rounding with zero. -/
theorem nearestIn_eq_zero_of_half_spacing (f : Format) (x : ℝ)
    (small : |x| < (2:ℝ)^f.jmin / 2) : nearestIn f x = .fin 0 := by
  let j:=lastBitQ f.prec f.jmin x
  have positive : 0 < (2:ℝ)^j := by positivity
  have spacing : (2:ℝ)^f.jmin ≤ (2:ℝ)^j := by
    apply zpow_le_zpow_right₀ (by norm_num)
    exact le_max_right _ _
  have distance : |x / (2:ℝ)^j - (0:ℤ)| < 1/2 := by
    simp only [Int.cast_zero,sub_zero,abs_div,abs_of_pos positive]
    apply (div_lt_iff₀ positive).mpr
    linarith
  have zero : rne (x / (2:ℝ)^j)=0 := rne_unique _ _ (Or.inl (by simpa only [abs_sub_comm] using distance))
  have value : roundQ f.prec f.jmin x=0 := by
    change (rne (x / (2:ℝ)^j) : ℝ) * (2:ℝ)^j = 0
    simp [zero]
  simp [nearestIn,value,show 0 < (2:ℝ)^(f.emax+1) by positivity]

#axiomsClean nearestIn_eq_zero_of_half_spacing
end
end VeriTile.Bench.RoundedExt
