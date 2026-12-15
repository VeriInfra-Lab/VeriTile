import bench.examples.HyperConnectionsWidth.Proofs.FPProblem
import bench.examples.HyperConnectionsWidth.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.ReciprocalExceptional
namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private def source (cand : Bool) (S T D I : Nat) (tau : ℝ) : ComputeKernel :=
  if cand then matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D I tau
  else matrixOriginal S T D I tau

private def siteCode (cand : Bool) (S T D I : Nat) (tau : ℝ) (second : Bool) : List ComputeStmt :=
  ((source cand S T D I tau).surfaceBody.drop (if second then 17 else 9)).take 1

/-- All other instructions, including both original full Sinkhorn loops and
the two dot products, are unchanged between the actual sources. -/
theorem source_parts (cand : Bool) (S T D I : Nat) (tau : ℝ) :
    (source cand S T D I tau).surfaceBody =
      (source Bool.false S T D I tau).surfaceBody.take 9 ++
      siteCode cand S T D I tau Bool.false ++
      ((source Bool.false S T D I tau).surfaceBody.drop 10).take 7 ++
      siteCode cand S T D I tau Bool.true ++ (source Bool.false S T D I tau).surfaceBody.drop 18 := by
  cases cand <;> rfl

theorem first_site_agrees (r : Rounding) (ok : AdmitsTable r) (plans : Plans)
    (S T D I : Nat) (tau : ℝ) (s : State Ext) (x : Values Ext .real [S,S])
    (reg : s.regs .real [S,S] "h_res_logits" = some x)
    (finite : ∀ i, guards r .finite (x i)) :
    run (RoundedKernelPair.backend r plans) (siteCode Bool.false S T D I tau Bool.false) s =
      run (RoundedKernelPair.backend r plans) (siteCode Bool.true S T D I tau Bool.false) s := by
  let M:=RoundedKernelPair.backend r plans
  change run M _ _=run M _ _
  simp [siteCode,source,matrixOriginal,matrixKernel,matrixOptimizedKernel,ComputeKernel.surfaceBody,List.drop,List.take,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,reg,
    Region.cast,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType]
  have eq : bop (M.binary (some .fp32) .real .div) Broadcast.scalarR x (fun _=>M.literal (some .fp32) .real tau) =
      bop (M.binary (some .fp32) .real .mul) Broadcast.scalarR x
        (bop (M.binary (some .fp32) .real .div) Broadcast.nil
          (fun _=>M.literal (some .fp32) .real 1) (fun _=>M.literal (some .fp32) .real tau)) := by
    funext i
    exact reciprocal_all_denominators r plans ok (x i) (M.literal (some .fp32) .real tau) (finite i) (rounded_grid r none tau)
  rw [eq]

theorem second_site_agrees (r : Rounding) (ok : AdmitsTable r) (plans : Plans)
    (S T D I : Nat) (tau : ℝ) (s : State Ext) (x : Values Ext .real [S,T])
    (reg : s.regs .real [S,T] "h_pre_logits" = some x)
    (finite : ∀ i, guards r .finite (x i)) :
    run (RoundedKernelPair.backend r plans) (siteCode Bool.false S T D I tau Bool.true) s =
      run (RoundedKernelPair.backend r plans) (siteCode Bool.true S T D I tau Bool.true) s := by
  let M:=RoundedKernelPair.backend r plans
  change run M _ _=run M _ _
  simp [siteCode,source,matrixOriginal,matrixKernel,matrixOptimizedKernel,ComputeKernel.surfaceBody,List.drop,List.take,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,reg,
    Region.cast,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType]
  have eq : bop (M.binary (some .fp32) .real .div) Broadcast.scalarR x (fun _=>M.literal (some .fp32) .real tau) =
      bop (M.binary (some .fp32) .real .mul) Broadcast.scalarR x
        (bop (M.binary (some .fp32) .real .div) Broadcast.nil
          (fun _=>M.literal (some .fp32) .real 1) (fun _=>M.literal (some .fp32) .real tau)) := by
    funext i
    exact reciprocal_all_denominators r plans ok (x i) (M.literal (some .fp32) .real tau) (finite i) (rounded_grid r none tau)
  rw [eq]

/-- Conditional equality of the complete actual kernel executions, not
merely of a scalar formula. Both loops and both matrix products occur in the
unchanged segments. The reached-register guards still need to be discharged. -/
theorem conditional_run_agrees (r : Rounding) (ok : AdmitsTable r) (plans : Plans)
    (S T D I : Nat) (tau : ℝ) (initial : State Ext)
    (firstReady : ∀ t, run (RoundedKernelPair.backend r plans)
      ((source Bool.false S T D I tau).surfaceBody.take 9) initial = some t →
        ∃ x : Values Ext .real [S,S], t.regs .real [S,S] "h_res_logits"=some x ∧ ∀ i, guards r .finite (x i))
    (secondReady : ∀ t u v, run (RoundedKernelPair.backend r plans)
      ((source Bool.false S T D I tau).surfaceBody.take 9) initial = some t →
      run (RoundedKernelPair.backend r plans) (siteCode Bool.true S T D I tau Bool.false) t=some u →
      run (RoundedKernelPair.backend r plans) (((source Bool.false S T D I tau).surfaceBody.drop 10).take 7) u=some v →
        ∃ x : Values Ext .real [S,T], v.regs .real [S,T] "h_pre_logits"=some x ∧ ∀ i, guards r .finite (x i)) :
    exec (RoundedKernelPair.backend r plans) (source Bool.false S T D I tau) initial =
    exec (RoundedKernelPair.backend r plans) (source Bool.true S T D I tau) initial := by
  -- The two sources differ in two statements of the same shapes.
  apply exec_congr_of_run
  · have hsite (second : Bool) :
        ComputeStmt.ShapesValidList (siteCode Bool.false S T D I tau second) ↔
          ComputeStmt.ShapesValidList (siteCode Bool.true S T D I tau second) := by
      cases second <;> simp [siteCode, source, matrixOriginal, matrixOptimizedKernel, ComputeKernel.surfaceBody, matrixKernel]
    unfold ComputeKernel.ShapesValid
    rw [source_parts Bool.false,source_parts Bool.true]
    simp only [ComputeStmt.shapesValidList_append, hsite]
  rw [source_parts Bool.false,source_parts Bool.true]
  simp only [run_append]
  cases h : run (RoundedKernelPair.backend r plans) ((source Bool.false S T D I tau).surfaceBody.take 9) initial with
  | none => rfl
  | some t =>
    simp only [Option.bind_some]
    obtain ⟨x,hx,fx⟩:=firstReady t h
    rw [first_site_agrees r ok plans S T D I tau t x hx fx]
    cases h1 : run (RoundedKernelPair.backend r plans) (siteCode Bool.true S T D I tau Bool.false) t with
    | none => rfl
    | some u =>
      simp only [Option.bind_some]
      cases h2 : run (RoundedKernelPair.backend r plans) (((source Bool.false S T D I tau).surfaceBody.drop 10).take 7) u with
      | none => rfl
      | some v =>
        simp only [Option.bind_some]
        obtain ⟨y,hy,fy⟩:=secondReady t u v h h1 h2
        rw [second_site_agrees r ok plans S T D I tau v y hy fy]

#axiomsClean source_parts
#axiomsClean first_site_agrees
#axiomsClean second_site_agrees
#axiomsClean conditional_run_agrees
end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
