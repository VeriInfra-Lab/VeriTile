import bench.examples.HyperConnectionsDepth.Proofs.FPProblem
import bench.examples.HyperConnectionsDepth.IO
import bench.examples.HyperConnectionsDepth.Contract
import bench.examples.HyperConnectionsDepth.Kernels
import VeriTile.Triton.Float.GuardedRewrite
import VeriTile.Triton.Float.RewriteTactics
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.StrictLaunches
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.ScatterMemory
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend
def source (cand : Bool) (S T D I : Nat) (tau : ℝ) : ComputeKernel :=
  if cand then matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D I tau
  else matrixOriginal S T D I tau
def beforeCode (S T D I : Nat) (tau : ℝ) := (source Bool.false S T D I tau).surfaceBody.take 14
def loopCode (S T D I : Nat) (tau : ℝ) : List ComputeStmt :=
  match (source Bool.false S T D I tau).surfaceBody[14]? with
  | some (ComputeStmt.forLoop _ _ code) => code
  | _ => []
def suffix (cand : Bool) (S T D I : Nat) (tau : ℝ) :=
  (source cand S T D I tau).surfaceBody.drop 15

theorem source_split (cand : Bool) (S T D I : Nat) (tau : ℝ) :
    (source cand S T D I tau).surfaceBody=
      beforeCode S T D I tau ++ [.forLoop "iter" I (loopCode S T D I tau)] ++ suffix cand S T D I tau := by
  cases cand <;> rfl

structure Ready (S T D : Nat) (initial s : State Ext) : Prop where
  mem : s.mem=initial.mem
  b : s.regs .nat [] "b"=some (fun _=>initial.pids 0)
  os : s.regs .nat [S] "offs_s"=some (fun i=>i.1.val)
  od : s.regs .nat [D] "offs_d"=some (fun i=>i.1.val)
  res : ∃ x,s.regs .real [S,D] "res_mix"=some x
  branch : ∃ x,s.regs .real [T,D] "branch_out"=some x
  z : ∃ x,s.regs .real [T,S] "z"=some x
  u : ∃ x,s.regs .real [T] "u"=some x
  v : ∃ x,s.regs .real [S] "v"=some x

theorem prefix_run (M : Algebra Ext) (S T D I : Nat) (tau : ℝ) (s : State Ext) :
    ∃ t,run M (beforeCode S T D I tau) s=some t ∧ Ready S T D s t := by
  simp [beforeCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,List.take,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,Region.cast,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType]
  constructor <;> simp [State.setReg]

theorem prefix_safe (M : Algebra Ext) (S T D I : Nat) (tau : ℝ) (s : State Ext) (bounds : RegionName→Nat)
    (pid : s.pids 0=0)
    (hr : ∀ i : Fin S,∀ j : Fin D,i.val*D+j.val<bounds "res_mix")
    (hb : ∀ i : Fin T,∀ j : Fin D,i.val*D+j.val<bounds "branch_out")
    (hh : ∀ i : Fin T,∀ j : Fin S,i.val*S+j.val<bounds "h_post") :
    Safety.traceSafeList M bounds (beforeCode S T D I tau) s := by
  simp [beforeCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,List.take,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    Region.cast,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType,pid,hr,hb,hh]

#axiomsClean source_split
#axiomsClean prefix_run
#axiomsClean prefix_safe
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
