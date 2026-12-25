import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixPrefix
namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def dotValue (r : Rounding) (plans : Plans) {S T D : Nat} (a : Values Ext .real [S,T]) (b : Values Ext .real [T,D]) :=
  dotValues r (some .fp32) ⟨id,none,none,.real⟩ plans.dots [] a b none

theorem dot_actual (r : Rounding) (plans : Plans) {S T D : Nat} (a : Values Ext .real [S,T]) (b : Values Ext .real [T,D]) :
    (model r plans).dotWithOptions (some .fp32) {inputPrecision:=some "ieee"} (batch:=[]) a b =
      some (dotValue r plans a b) := rfl

theorem tail_complete (r : Rounding) (plans : Plans) (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) :
    ∃ a b,run (model r plans) (suffix Bool.false S T D I tau) s=some a ∧
      run (model r plans) (suffix Bool.true S T D I tau) s=some b ∧ a.mem=b.mem ∧
      (∀ (rg : RegionName) (off : Nat),(rg≠"out" ∨ ∀ i : TileIndex [S,D],
        off≠initial.pids 0*(S*D)+i.1.val*D+i.2.1.val) → a.mem rg off=initial.mem rg off) := by
  obtain ⟨rv,hres⟩:=h.res
  obtain ⟨bv,hbranch⟩:=h.branch
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨v,hv⟩:=h.v
  simp [suffix,source,matrixOriginal,matrixKernel,matrixOptimizedKernel,ComputeKernel.surfaceBody,List.drop,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,Region.cast,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType,h.b,h.os,h.od,h.mem,hres,hbranch,hz,hu,hv,dot_actual,store]
  constructor
  · rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
    congr 1
    funext mem i rg off
    have good : ∀ p d a b,(model r plans).binary p d .add a b=(model r plans).binary p d .add b a := MaskedBinaryAdd.roundedGood r plans
    split_ifs <;> first | rw [good] | rfl
  · intro rg off hmiss
    apply State.scatter_frame
    rcases hmiss with m|m
    · exact Or.inl m
    · right;intro i _;exact m i.1 i.2.1

theorem tail_safe (r : Rounding) (plans : Plans) (cand : Bool) (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) (bounds : RegionName→Nat)
    (write : ∀ i : TileIndex [S,D],initial.pids 0*(S*D)+i.1.val*D+i.2.1.val<bounds "out") :
    Safety.traceSafeList (model r plans) bounds (suffix cand S T D I tau) s := by
  obtain ⟨rv,hres⟩:=h.res
  obtain ⟨bv,hbranch⟩:=h.branch
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨v,hv⟩:=h.v
  cases cand <;>
    simp [suffix,source,matrixOriginal,matrixKernel,matrixOptimizedKernel,ComputeKernel.surfaceBody,List.drop,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,Region.cast,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,ComputeDType.eraseDType,
      h.b,h.os,h.od,h.mem,hres,hbranch,hz,hu,hv,dot_actual,store]
  all_goals intro i j; exact write (i,j,())

/-- The statements after the loop compute no integer outside its type. -/
theorem tail_strict (r : Rounding) (plans : Plans) (cand : Bool) (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) (w : Window (initial.pids 0) S T D) :
    ∃ t, run ((model r plans).withInt .strict) (suffix cand S T D I tau) s=some t := by
  obtain ⟨rv,hres⟩:=h.res
  obtain ⟨bv,hbranch⟩:=h.branch
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨v,hv⟩:=h.v
  have dot (a : Values Ext .real [S,T]) (b : Values Ext .real [T,D]) :
      ((model r plans).withInt .strict).dotWithOptions (some .fp32) {inputPrecision:=some "ieee"} (batch:=[]) a b =
        some (dotValue r plans a b) := rfl
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := w
  cases cand <;>
    matrix_no_overflow [suffix, source, matrixOriginal, matrixKernel, matrixOptimizedKernel,
      ComputeKernel.surfaceBody, List.drop, h.b, h.os, h.od, hres, hbranch, hz, hu, hv, dot]
      using h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12

#axiomsClean tail_strict
#axiomsClean tail_complete
#axiomsClean tail_safe
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
