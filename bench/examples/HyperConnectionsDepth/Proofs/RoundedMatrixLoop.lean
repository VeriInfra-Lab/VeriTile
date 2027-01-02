import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixPrefix
namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem body_run (M : Algebra Ext) [M.ExactInt] (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) (idx : Nat) :
    ∃ t,run M (loopCode S T D I tau) (s.setReg "iter" .nat [] (fun _=>idx))=some t ∧ Ready S T D initial t := by
  obtain ⟨rv,hres⟩:=h.res
  obtain ⟨bv,hbranch⟩:=h.branch
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨v,hv⟩:=h.v
  simp [loopCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,Region.cast,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType,h.b,h.os,h.od,h.mem,hres,hbranch,hz,hu,hv]
  constructor <;> simp [State.setReg,h.b,h.os,h.od,h.mem,hres,hbranch,hz,hu,hv]

theorem body_safe (M : Algebra Ext) [M.ExactInt] (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) (idx : Nat) (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (loopCode S T D I tau) (s.setReg "iter" .nat [] (fun _=>idx)) := by
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨v,hv⟩:=h.v
  simp [loopCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    State.setReg,hz,hu,hv]

theorem loop_complete (M : Algebra Ext) [M.ExactInt] (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) (idx remaining : Nat) (bounds : RegionName→Nat) :
    ∃ t, loop M "iter" idx (idx+remaining) (loopCode S T D I tau) s=some t ∧
      Safety.loopSafe M bounds "iter" idx (idx+remaining) (loopCode S T D I tau) s ∧ Ready S T D initial t := by
  induction remaining generalizing idx s with
  | zero =>
    refine ⟨s,?_,?_,h⟩
    · rw [loop];simp
    · rw [Safety.loopSafe_unfold];simp
  | succ rem ih =>
    obtain ⟨u,ru,ready⟩:=body_run M S T D I tau initial s h idx
    obtain ⟨t,rt,st,ht⟩:=ih u ready (idx+1)
    have lt : idx < idx+rem.succ := by omega
    have eq : idx+rem.succ=idx+1+rem := by omega
    have lt' : idx < idx+1+rem := by omega
    refine ⟨t,?_,?_,ht⟩
    · rw [loop];simp only [lt,lt',ite_true,ru,bind,Option.bind_some,eq];exact rt
    · rw [Safety.loopSafe_unfold];simp only [lt,lt',ite_true,ru,eq]
      exact ⟨body_safe M S T D I tau initial s h idx bounds,st⟩

/-- The loop computes no integer. -/
theorem loop_strict (M : Algebra Ext) (S T D I : Nat) (tau : ℝ) (initial s : State Ext)
    (h : Ready S T D initial s) :
    ∃ t, loop (M.withInt .strict) "iter" 0 I (loopCode S T D I tau) s=some t ∧ Ready S T D initial t := by
  refine loop_noOverflow M "iter" I (loopCode S T D I tau) (fun _ => Ready S T D initial)
    (fun i v _ h => ?_) I 0 s (by simp) h
  obtain ⟨rv,hres⟩:=h.res
  obtain ⟨bv,hbranch⟩:=h.branch
  obtain ⟨z,hz⟩:=h.z
  obtain ⟨u,hu⟩:=h.u
  obtain ⟨w,hw⟩:=h.v
  simp [loopCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Region.cast,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType,hz,hu,hw]
  constructor <;> simp [h.b,h.os,h.od,h.mem,hres,hbranch,hz]

#axiomsClean loop_strict
#axiomsClean body_run
#axiomsClean loop_complete
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
