import bench.examples.HyperConnectionsDepth.Proofs.FPProblem
import bench.examples.HyperConnectionsDepth.IO
import bench.examples.HyperConnectionsDepth.Contract
import bench.examples.HyperConnectionsDepth.Kernels
import VeriTile.Triton.Float.GuardedRewrite
import VeriTile.Triton.Float.RewriteTactics
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.StrictLaunches
import VeriTile.Triton.Float.Rounded.Roundings
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop := ∀ p d a b,M.binary p d .add a b=M.binary p d .add b a
private theorem good_model (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.add b)=r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add, add_comm,Ext.positive,Ext.isZero,Bool.or_comm,Bool.beq_comm]

private def leftExecution (M : Algebra Ext) (tau : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel tau) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalKernel,scalarKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,bop,store,Region.cast,State.setReg,ComputeDType.eraseDType,
    TileShape.allIndices]
  rfl

private def rightExecution (M : Algebra Ext) (tau : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (optimizedKernel tau) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [optimizedKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,bop,store,Region.cast,State.setReg,ComputeDType.eraseDType,
    TileShape.allIndices]
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (tau : ℝ) (s : State Ext) :
    (leftExecution M tau s).val.mem = (rightExecution M tau s).val.mem := by
  simp only [leftExecution,rightExecution,State.write,State.setReg_mem]
  funext r o
  split_ifs <;> first | rw [good] | rfl

private theorem both_safe (M : Algebra Ext) (tau : ℝ) (s : State Ext) (bounds : RegionName→Nat)
    (pid : s.pids 0=0)
    (h0 : 0<bounds "res_mix")
    (h1 : 0<bounds "branch_out")
    (h2 : 0<bounds "h_post")
    (h3 : 0<bounds "out")
    : TraceSafe M bounds (originalKernel tau) s ∧ TraceSafe M bounds (optimizedKernel tau) s := by
  constructor <;>
    simp [TraceSafe,originalKernel,scalarKernel,optimizedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,
      store,Region.cast,State.setReg,ComputeDType.eraseDType,TileShape.allIndices,pid,h0,h1,h2,h3]

private theorem frame_left (M : Algebra Ext) (tau : ℝ) (s : State Ext)
    (pid : s.pids 0=0) (vals : (IO.FP.io Ext tau).Inputs) :
    (IO.FP.io Ext tau).Frame vals s (leftExecution M tau s).val := by
  intro r o outside
  have h0 : r≠"out" ∨ o≠s.pids 0 := by
    have h := outside.1 (0:Fin 1) (0,()) trivial
    change r ≠ "out" ∨ o ≠ 0 at h
    simpa [pid] using h
  simp only [leftExecution]
  rw [State.write_other _ "out" r _ o _ h0]

theorem complete_scalar (tau : ℝ) (R : Rules) : original tau ≡[R] candidate tau := by
  apply RoundedKernelPair.of_strict_on R.assumptions (original tau) (candidate tau) rfl rfl rfl Good good_model
  intro M good allowed vals dom bounds hb initial cells
  let s : State Ext := {initial with pids:=fun _=>0}
  have pid : s.pids 0=0 := rfl
  have h0 : 0<bounds "res_mix" := hb.2.1 (0:Fin 3) (0,()) trivial
  have h1 : 0<bounds "branch_out" := hb.2.1 (1:Fin 3) (0,()) trivial
  have h2 : 0<bounds "h_post" := hb.2.1 (2:Fin 3) (0,()) trivial
  have h3 : 0<bounds "out" := hb.2.2.1 (0:Fin 1) (0,()) trivial
  have safe:=both_safe M tau s bounds pid h0 h1 h2 h3
  let a := (leftExecution M tau s).val
  let b := (rightExecution M tau s).val
  have mem : a.mem=b.mem := sameMemory M good tau s
  have frame : (IO.FP.io Ext tau).Frame vals initial a := frame_left M tau s pid vals
  refine ⟨?_,?_,a,b,?_,?_,?_,frame,?_⟩
  · change ScheduleSafe bounds [{kernel:=originalKernel tau,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact safe.1
  · change ScheduleSafe bounds [{kernel:=optimizedKernel tau,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact safe.2
  · change runSchedule [{kernel:=originalKernel tau,backend:=M,pids:=fun _=>0}] initial=some a
    rw [runSchedule_singleton];exact (leftExecution M tau s).property
  · change runSchedule [{kernel:=optimizedKernel tau,backend:=M,pids:=fun _=>0}] initial=some b
    rw [runSchedule_singleton];exact (rightExecution M tau s).property
  · intro o j act
    change mapCell id (a.mem _ _)=mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h;rw [←mem];exact frame r o h

theorem legal_inputs_scalar (tau : ℝ) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext tau).Inputs,
      IO.FP.admissible tau vals ∧ StandardInputs (IO.FP.io Ext tau) vals ∧
      ∃ b s,(IO.FP.io Ext tau).InBounds b vals ∧ (IO.FP.io Ext tau).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext tau
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        (change TileIndex [1] at j;have e : j=(0,()) := Subsingleton.elim _ _;subst j;change 0<1;decide)
    · intro k j act;change Fin 1 at k;fin_cases k <;>
        (change TileIndex [1] at j;have e : j=(0,()) := Subsingleton.elim _ _;subst j;change 0<1;decide)
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean complete_scalar
#axiomsClean legal_inputs_scalar
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
