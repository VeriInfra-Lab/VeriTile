import bench.examples.HyperConnectionsWidth.Proofs.FPProblem
import bench.examples.HyperConnectionsWidth.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop := ∀ p d a b,M.binary p d .mul a b=M.binary p d .mul b a
private theorem good_model (r : Rounding) (plans : Plans) : Good (backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.mul b)=r.apply _ p d (b.mul a)
  congr 1
  cases a <;> cases b <;> simp [Ext.mul, mul_comm,Ext.positive,Ext.isZero,Bool.or_comm,Bool.beq_comm]

private def leftExecution (M : Algebra Ext) [M.ExactInt] (tau : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel tau) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalKernel,scalarKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,bop,store,Region.cast,State.setReg,ComputeDType.eraseDType,
    TileShape.allIndices]
  rfl

private def rightExecution (M : Algebra Ext) [M.ExactInt] (tau : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (optimizedKernel tau) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [optimizedKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,bop,store,Region.cast,State.setReg,ComputeDType.eraseDType,
    TileShape.allIndices]
  rfl

private theorem sameMemory (M : Algebra Ext) [M.ExactInt] (good : Good M) (tau : ℝ) (s : State Ext) :
    (leftExecution M tau s).val.mem = (rightExecution M tau s).val.mem := by
  simp only [leftExecution,rightExecution,State.write,State.setReg_mem]
  funext r o
  split_ifs <;> first | rw [good] | rfl

private theorem unit_lt (j : TileIndex [1]) : 0 + TileShape.linearIndex [1] j < 1 := by
  rw [linearIndex_flat, Nat.zero_add]
  exact j.1.isLt

private theorem no_overflow (M : Algebra Ext) (tau : ℝ) (s : State Ext) (hw : s.pids 0 < 2147483648) :
    NoOverflow M (originalKernel tau) s ∧ NoOverflow M (optimizedKernel tau) s := by
  constructor <;>
    structural_no_overflow [originalKernel, scalarKernel, optimizedKernel, hw]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (tau : ℝ) (s : State Ext) (bounds : RegionName→Nat)
    (h0 : s.pids 0<bounds "res")
    (h1 : 0<bounds "h_res")
    (h2 : 0<bounds "h_pre")
    (h3 : s.pids 0<bounds "res_mix")
    (h4 : s.pids 0<bounds "branch_in")
    : TraceSafe M bounds (originalKernel tau) s ∧ TraceSafe M bounds (optimizedKernel tau) s := by
  constructor <;>
    simp [TraceSafe,originalKernel,scalarKernel,optimizedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,
      store,Region.cast,State.setReg,ComputeDType.eraseDType,TileShape.allIndices,h0,h1,h2,h3,h4]

private theorem frame_left (M : Algebra Ext) [M.ExactInt] (tau : ℝ) (s : State Ext)
    (vals : (IO.FP.io Ext tau (s.pids 0)).Inputs) :
    (IO.FP.io Ext tau (s.pids 0)).Frame vals s (leftExecution M tau s).val := by
  intro r o outside
  have h0 : r≠"res_mix" ∨ o≠s.pids 0 :=
    outside.1 (0:Fin 2) (0,()) trivial
  have h1 : r≠"branch_in" ∨ o≠s.pids 0 :=
    outside.1 (1:Fin 2) (0,()) trivial
  simp only [leftExecution]
  rw [State.write_other _ "branch_in" r _ o _ h1, State.write_other _ "res_mix" r _ o _ h0]

/-- Triton compiles both kernels; neither has a size parameter. -/
private theorem sizes (tau : ℝ) :
    (originalKernel tau).StandardSizes ∧ (optimizedKernel tau).StandardSizes := by
  refine ⟨?_, ?_⟩ <;> constructor <;>
    simp [originalKernel, scalarKernel, optimizedKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis]

theorem complete_scalar (tau : ℝ) (M : TritonConfig) (R : Rules) :
    original tau ≡[M, R] candidate tau := by
  refine of_kernels M R rfl rfl rfl (fun _ => (sizes tau).2) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have hw : s.pids 0 < 2147483648 := launch.write (0 : Fin 2) (0, ())
  have h0 : s.pids 0 < bounds "res" := inb.2.1 (0 : Fin 3) (0, ()) trivial
  have h1 : 0 < bounds "h_res" := inb.2.1 (1 : Fin 3) (0, ()) trivial
  have h2 : 0 < bounds "h_pre" := inb.2.1 (2 : Fin 3) (0, ()) trivial
  have h3 : s.pids 0 < bounds "res_mix" := inb.2.2.1 (0 : Fin 2) (0, ()) trivial
  have h4 : s.pids 0 < bounds "branch_in" := inb.2.2.1 (1 : Fin 2) (0, ()) trivial
  let A := backend r plans
  have no := no_overflow A tau s hw
  have safe := both_safe A tau s bounds h0 h1 h2 h3 h4
  let a := (leftExecution A tau s).val
  let b := (rightExecution A tau s).val
  have mem : a.mem = b.mem := sameMemory A (good_model r plans) tau s
  have frame : (IO.FP.io Ext tau (s.pids 0)).Frame vals s a := frame_left A tau s vals
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, (leftExecution A tau s).property,
    (rightExecution A tau s).property, ?_, frame, ?_⟩
  · intro o j _; rw [mem]
  · intro rg off outside; rw [← mem]; exact frame rg off outside

/-- The original has a standard launch. -/
theorem legal_inputs_scalar (tau : ℝ) : (original tau).HasStandardLaunch := by
  refine (original tau).hasStandardLaunch_of_zero 0 1 (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 3 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    exact (sizes tau).1
  · intro k _ j; change Fin 3 at k; fin_cases k <;> exact unit_lt j
  · intro k _ j; change Fin 2 at k; fin_cases k <;> exact unit_lt j
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

#axiomsClean complete_scalar
#axiomsClean legal_inputs_scalar
end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
