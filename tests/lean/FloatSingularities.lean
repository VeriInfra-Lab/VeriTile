import VeriTile.Triton.Semantics.TileOps

/-! Finite operands at a singularity give the IEEE-754 special value, the
same way an infinite or NaN operand does: division by zero, the logarithm
and square root outside their domain, and zero to a negative power. -/
namespace VeriTile.Tests.FloatSingularities
open VeriTile.Triton

example : Ext.realDiv (.fin 1) (.fin 0) = .posInf := by simp [Ext.realDiv]
example : Ext.realDiv (.fin (-1)) (.fin 0) = .negInf := by
  norm_num [Ext.realDiv]
example : Ext.realDiv (.fin 0) (.fin 0) = .nan := by simp [Ext.realDiv]
example (a b : ℝ) (h : b ≠ 0) : Ext.realDiv (.fin a) (.fin b) = .fin (a / b) :=
  Ext.realDiv_fin_fin a b h

example : Ext.realLog (.fin 0) = .negInf := by simp [Ext.realLog]
example : Ext.realLog (.fin (-1)) = .nan := by norm_num [Ext.realLog]
example (r : ℝ) (h : 0 < r) : Ext.realLog (.fin r) = .fin (Real.log r) :=
  Ext.realLog_some r h
example : Ext.realLog2 (.fin 0) = .negInf := by simp [Ext.realLog2]
example : Ext.realLog1p (.fin (-1)) = .negInf := by simp [Ext.realLog1p]
example : Ext.realLog1p (.fin (-2)) = .nan := by norm_num [Ext.realLog1p]

example : Ext.realSqrt (.fin (-1)) = .nan := by norm_num [Ext.realSqrt]
example (r : ℝ) (h : 0 ≤ r) : Ext.realSqrt (.fin r) = .fin (Real.sqrt r) :=
  Ext.realSqrt_some r h
example : Ext.realRsqrt (.fin 0) = .posInf := by simp [Ext.realRsqrt]
example : Ext.realRsqrt (.fin (-1)) = .nan := by norm_num [Ext.realRsqrt]

example : Ext.realPowi (.fin 0) (-1) = .posInf := by simp [Ext.realPowi]
example (x : ℝ) : Ext.realPowi (.fin x) 2 = .fin (x ^ (2 : Int)) :=
  Ext.realPowi_some x 2 (Or.inr (by decide))
example : Ext.realPow (.fin 0) (.fin (-1)) = .posInf := by
  norm_num [Ext.realPow]
example : Ext.realPow (.fin (-8)) (.fin (1 / 3)) = .nan := by
  have h : ¬ ∃ n : Int, (n : ℝ) = 1 / 3 := by
    rintro ⟨n, hn⟩
    have h3 : ((3 * n : Int) : ℝ) = ((1 : Int) : ℝ) := by push_cast; linarith
    have := Int.cast_injective h3
    omega
  simp only [Ext.realPow]
  rw [if_pos ⟨by norm_num, h⟩]
example (a b : ℝ) (h : 0 < a) : Ext.realPow (.fin a) (.fin b) = .fin (Real.rpow a b) :=
  Ext.realPow_some a b (Or.inl h)

end VeriTile.Tests.FloatSingularities
