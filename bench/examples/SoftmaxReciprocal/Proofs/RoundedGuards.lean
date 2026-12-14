import bench.examples.SoftmaxReciprocal.Proofs.FPProblem
import bench.examples.SoftmaxReciprocal.IO
import bench.examples.SoftmaxReciprocal.Contract
import bench.examples.SoftmaxReciprocal.Kernels
import bench.examples.SoftmaxReciprocal.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Reciprocal
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.Representable

namespace VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SoftmaxReciprocalFPEquiv
noncomputable section
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

private theorem bound_abs (x y : ℝ) : |y|≤|y-x|+|x| := by
  calc |y|=|(y-x)+x| := by ring_nf
       _ ≤ _ := abs_add_le _ _

private theorem load_bounded (r : Rounding) (plans : Plans) (a : Ext) (ha : Bounded a) :
    ∃ y, (algebraOf r plans).fp32Load a=.fin y ∧ |y|≤32769 := by
  obtain ⟨x,rfl,hx⟩:=ha
  obtain ⟨y,hy⟩:=r.finite none (some .fp32) .fp32 x (by
    norm_num [safeMax,format] at ⊢
    norm_num [standardBound] at hx
    linarith)
  have near:=r.near none (some .fp32) .fp32 x y hy
  norm_num [slack,roundoff,tiny,format] at near
  norm_num [standardBound] at hx
  refine ⟨y,hy,?_⟩
  have h:=bound_abs x y
  linarith

private theorem loaded_bounded (r : Rounding) (plans : Plans) (a : Ext) (ha : Bounded a) :
    ∃ y, (RoundedKernelPair.backend r plans).fp32Load a=.fin y ∧ |y|≤32769 := by
  obtain ⟨y,h,b⟩:=load_bounded r plans a ha
  exact ⟨y,h,b⟩

private theorem maxFin (x y : ℝ) : Ext.maxNum (.fin x) (.fin y) = .fin (max x y) := by
  by_cases h:x<y
  · simp [Ext.maxNum,Ext.lt,h,max_eq_right h.le]
  · simp [Ext.maxNum,Ext.lt,h,max_eq_left (le_of_not_gt h)]

private theorem fold_max (l : List ℝ) (a : ℝ) (ha : |a|≤32769) (h : ∀ x∈l,|x|≤32769) :
    ∃ m : ℝ, (l.map Ext.fin).foldl Ext.maxNum (.fin a) = Ext.fin m ∧
      (|m| ≤ 32769) ∧ a ≤ m ∧ (∀ x, x ∈ l → x ≤ m) := by
  induction l generalizing a with
  | nil => exact ⟨a,rfl,ha,le_rfl,by simp⟩
  | cons x xs ih =>
    have hx:=h x (by simp)
    have hm : |max a x|≤32769 := by
      rcases le_total a x with h'|h'
      · rwa [max_eq_right h']
      · rwa [max_eq_left h']
    obtain ⟨m,he,hb,hm',rest⟩:=ih (max a x) hm (fun y hy=>h y (by simp [hy]))
    refine ⟨m,?_,hb,(le_max_left _ _).trans hm',?_⟩
    · simp only [List.map_cons,List.foldl_cons,maxFin];exact he
    · intro y hy
      rcases List.mem_cons.mp hy with rfl|hy
      · exact (le_max_right _ _).trans hm'
      · exact rest _ hy

private theorem maximum_bounded (r : Rounding) (plans : Plans) (B : Nat) (pos : 0<B)
    (xs : Fin B→ℝ) (h : ∀ i, |xs i|≤32769) :
    ∃ m : ℝ, (RoundedKernelPair.backend r plans).reduceMax (some .fp32) (shape:=[B])
      ⟨0,by simp⟩ Bool.false (fun i=>Ext.fin (xs i.1)) PUnit.unit = Ext.fin m ∧
      (|m| ≤ 32769) ∧ (∀ i, xs i ≤ m) := by
  cases B with
  | zero=>omega
  | succ B =>
    let l:List ℝ := (List.finRange B).map (fun i=>xs i.succ)
    have hl : ∀ x∈l,|x|≤32769 := by
      intro x hx
      obtain ⟨i,_,rfl⟩:=List.mem_map.mp hx
      exact h _
    obtain ⟨m,hm,mb,ma,rest⟩:=fold_max l (xs 0) (h 0) hl
    refine ⟨m,?_,mb,?_⟩
    · change pickFold Ext.maxNum .negInf ((List.finRange (B+1)).map (fun i=>Ext.fin (xs i)))=_
      rw [List.finRange_succ]
      simp only [List.map_cons,List.map_map,pickFold,Function.comp_def]
      change ((List.finRange B).map (fun i=>Ext.fin (xs i.succ))).foldl Ext.maxNum (.fin (xs 0))=_
      simpa [l,List.map_map,Function.comp_def] using hm
    · intro i
      cases i using Fin.cases with
      | zero=>exact ma
      | succ i=>exact rest _ (List.mem_map.mpr ⟨i,List.mem_finRange _,rfl⟩)

private theorem round_nonpos (r : Rounding) (x : ℝ) (hx : x≤0) (bound : |x|≤1048576) :
    ∃ y, r.round none (some .fp32) .real x=.fin y ∧ y≤0 ∧ |y|≤|x|+1 := by
  obtain ⟨y,hy⟩:=r.finite none (some .fp32) .real x (by norm_num [safeMax,format];linarith)
  have h:=r.near none (some .fp32) .real x y hy
  norm_num [slack,roundoff,tiny,format] at h
  have hy0:=r.mono (some .fp32) .real x 0 y 0 hx hy (r.round_none_zero _ _)
  exact ⟨y,hy,hy0,by linarith [bound_abs x y]⟩

private theorem exp_finite (r : Rounding) (a : ℝ) (ha : a≤0) (habs : |a|≤131073) :
    ∃ y, expOf r (some .fp32) (.fin a)=.fin y := by
  obtain ⟨c,hc⟩:=r.finite none (some .fp32) .real 1.4426950408889634 (by norm_num [safeMax,format])
  have near:=r.near none (some .fp32) .real 1.4426950408889634 c hc
  rw [abs_le] at near
  norm_num [slack,roundoff,tiny,format] at near
  have cpos : 0<c := by linarith [near.1]
  have cb : c≤2 := by linarith [near.2]
  have nonpos : a*c≤0 := mul_nonpos_of_nonpos_of_nonneg ha cpos.le
  have absprod : |a*c|≤1048576 := by
    rw [abs_mul,abs_of_pos cpos]
    have h:=mul_le_mul habs cb cpos.le (by norm_num : (0:ℝ)≤131073)
    linarith
  obtain ⟨t,ht,tn,_⟩:=round_nonpos r (a*c) nonpos absprod
  have upper : (2:ℝ)^t≤1 := Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) tn
  obtain ⟨v,hv⟩:=r.finite (some (.lib .exp)) (some .fp32) .real ((2:ℝ)^t) (by
    rw [abs_of_nonneg (Real.rpow_nonneg (by norm_num) _)]
    norm_num [safeMax,format];linarith)
  refine ⟨v,?_⟩
  simp [expOf,format,expSingle,hc,Rounding.apply,Ext.mul,ht,hv]

/-- The normalizer's actual numerator is always finite representable.
This bound is independent of the reduction tree size. -/
theorem numerator_finite (r : Rounding) (plans : Plans) (B : Nat) (pos : 0<B)
    (x : Fin B→Ext) (h : ∀ i,Bounded (x i)) :
    ∀ i, guards r .finite (exponentials (RoundedKernelPair.backend r plans) B x i) := by
  let M:=RoundedKernelPair.backend r plans
  choose y hy hyb using fun i=>loaded_bounded r plans (x i) (h i)
  have loads : (fun j : TileIndex [B]=>loaded M (x j.1)) = fun j=>Ext.fin (y j.1) :=
    funext fun j=>hy j.1
  obtain ⟨m,hm,mb,upper⟩:=maximum_bounded r plans B pos y hyb
  intro i
  have ni : y i-m≤0 := sub_nonpos.mpr (upper i)
  have nb : |y i-m|≤131072 := by
    have e:=abs_sub_le (y i) 0 m
    simp only [sub_zero,zero_sub,abs_neg] at e
    linarith [hyb i,mb]
  obtain ⟨t,ht,tn,tb⟩:=round_nonpos r (y i-m) ni (by linarith)
  obtain ⟨v,hv⟩:=exp_finite r t tn (by linarith)
  have e : exponentials M B x i = .fin v := by
    unfold exponentials
    rw [loads,hm]
    have li : loaded M (x i)=.fin (y i) := hy i
    rw [li]
    have sub : M.binary (some .fp32) .real .sub (.fin (y i)) (.fin m)=.fin t := by
      simpa [M,RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,binaryExact,Ext.add,Ext.neg,sub_eq_add_neg] using ht
    rw [sub]
    exact hv
  have gr : gridOk r (exponentials M B x i) := exp_grid r _
  exact ⟨v,gr v e,e⟩

/-- Sum results in the grid when finite, irrespective of shape and overflow. -/
theorem denominator_grid (r : Rounding) (plans : Plans) (B : Nat) (x : Fin B→Ext) :
    gridOk r (denominator (RoundedKernelPair.backend r plans) B x) := by
  let M:=RoundedKernelPair.backend r plans
  change gridOk r (FP.ScalarReduction.value (algebraOf r plans)
    (fun i=>exponentials M B x i) (FP.ScalarArithmetic.zero (algebraOf r plans)) _)
  apply tree_grid
  intro i
  exact exp_grid r _

#axiomsClean numerator_finite
#axiomsClean denominator_grid
end
end VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
