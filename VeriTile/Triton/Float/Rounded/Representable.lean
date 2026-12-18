import VeriTile.Triton.Float.Rounded.StrictLaunches
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
open FP.Equational FP.ScalarArithmetic
noncomputable section
set_option maxHeartbeats 4000000

def gridOk (r : Rounding) (x : Ext) : Prop := ∀ y,x = .fin y → y∈r.grid (some .fp32) .real

theorem rounded_grid (r : Rounding) (k : RoundedExt.Kind) (x : ℝ) :
    gridOk r (r.round k (some .fp32) .real x) := fun y h=>r.into _ _ _ _ _ h

theorem zero_grid (r : Rounding) : gridOk r (.fin 0) := by
  rw [←r.round_none_zero (some .fp32) .real]
  exact rounded_grid r none 0

theorem apply_grid (r : Rounding) (k : RoundedExt.Kind) (x : Ext) :
    gridOk r (r.apply k (some .fp32) .real x) := by
  cases x
  · exact rounded_grid r _ _
  all_goals simp [gridOk,Rounding.apply]

theorem exp_grid (r : Rounding) (x : Ext) :
    gridOk r (expOf r (some .fp32) x) := by
  change gridOk r (expSingle r (some .fp32) x)
  unfold expSingle
  dsimp only
  split
  · exact rounded_grid r _ _
  · simp [gridOk]
  · exact zero_grid r
  · simp [gridOk]

theorem tree_grid (r : Rounding) (plans : Plans) (xs : Fin n → Ext) (h : ∀ i,gridOk r (xs i))
    (tree : ReductionTree n) :
    gridOk r (FP.ScalarReduction.value (algebraOf r plans) xs
      (FP.ScalarArithmetic.zero (algebraOf r plans)) tree) := by
  induction tree with
  | input i=>exact h i
  | zero=>exact rounded_grid r none 0
  | add a b _ _=>exact apply_grid r none _

theorem finite_guard (r : Rounding) (x : Ext) (h : gridOk r x) (fin : x.isFin=Bool.true) : guards r .finite x := by
  cases x
  · exact ⟨_,h _ rfl,rfl⟩
  all_goals simp [Ext.isFin] at fin

theorem one_positive (r : Rounding) : ∃ y : ℝ,r.round none none .real 1=.fin y ∧ 0<y := by
  obtain ⟨v,hv⟩ := r.finite none none .real 1 (by norm_num [safeMax,format])
  have h := r.near none none .real 1 v hv
  have hs : |v-1| < 1 := by
    apply lt_of_le_of_lt h
    norm_num [slack,roundoff,tiny,format]
  exact ⟨v,hv,by have := (abs_lt.mp hs).1;linarith⟩

theorem den_nonzero (r : Rounding) (x : Ext) (h : (r.round none none .real 1).le x=Bool.true) :
    guards r .nonzero x := by
  intro no
  obtain ⟨v,hv,hpos⟩ := one_positive r
  rw [no,hv] at h
  simp [Ext.le,Ext.lt,Ext.eq,ne_of_gt hpos] at h
  linarith

theorem rewrite_at (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (a b : Ext)
    (fa : guards r .finite a) (fb : guards r .finite b) (nz : guards r .nonzero b) :
    (RoundedKernelPair.backend r plans).binary (some .fp32) .real .div a b =
    (RoundedKernelPair.backend r plans).binary (some .fp32) .real .mul a
      ((RoundedKernelPair.backend r plans).binary (some .fp32) .real .div ((RoundedKernelPair.backend r plans).literal (some .fp32) .real 1) b) := by
  have eq:=ok.1 .divMulRcp (by decide) a b a ⟨fa,fb,nz⟩ plans
  exact eq

#axiomsClean exp_grid
#axiomsClean tree_grid
#axiomsClean finite_guard
#axiomsClean one_positive
#axiomsClean den_nonzero
#axiomsClean rewrite_at
end
end VeriTile.Bench.RoundedExt
