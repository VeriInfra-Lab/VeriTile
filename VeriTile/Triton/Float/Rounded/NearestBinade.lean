import VeriTile.Triton.Float.Rounded.SingleRows

namespace VeriTile.Bench.RoundedExt.Single
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
noncomputable section

/-- Quantization within a normal binary binade, with the rounded integer
determined by the nearest-even specification. -/
theorem nearestIn_binade (f : Format) (k m : ℤ) (x : ℝ)
    (lo : (2:ℝ)^k ≤ x) (hi : x < (2:ℝ)^(k+1))
    (space : f.jmin ≤ k - (f.prec - 1 : ℤ))
    (close : |(m:ℝ) - x / (2:ℝ)^(k - (f.prec - 1 : ℤ))| < 1/2)
    (finite : |(m:ℝ) * (2:ℝ)^(k - (f.prec - 1 : ℤ))| < (2:ℝ)^(f.emax+1)) :
    nearestIn f x = .fin ((m:ℝ)*(2:ℝ)^(k - (f.prec - 1 : ℤ))) := by
  have hx : 0 < x := (two_zpow_pos k).trans_le lo
  have l : Int.log 2 |x| = k := by
    rw [abs_of_pos hx]
    have l0 : k ≤ Int.log 2 x := (Int.zpow_le_iff_le_log (by norm_num) hx).mp lo
    have l1 : Int.log 2 x < k+1 := (Int.lt_zpow_iff_log_lt (by norm_num) hx).mp hi
    omega
  have j : lastBit f.prec x = k - (f.prec - 1 : ℤ) := by simp [lastBit,l]
  have q : roundQ f.prec f.jmin x = (m:ℝ)*(2:ℝ)^(k - (f.prec - 1 : ℤ)) := by
    rw [roundQ_eq_roundP (j.symm ▸ space),roundP,j,rne_unique _ _ (Or.inl close)]
  simp only [nearestIn,q,finite,ite_true]

#axiomsClean nearestIn_binade
end
end VeriTile.Bench.RoundedExt.Single
