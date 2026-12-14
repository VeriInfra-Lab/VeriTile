import bench.examples.RowWiseMax.Proofs.FPProblem
import bench.examples.RowWiseMax.IO
import bench.examples.RowWiseMax.Contract
import bench.examples.RowWiseMax.Kernels
import bench.examples.RowWiseMax.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.RowWiseMax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 20000
set_option linter.unusedSimpArgs false

private theorem both_safe (M : Algebra Ext) (n B : Nat) (hB : 0<B) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (hx : ∀ i : Fin B,i.val<bounds "x") (hy : 0<bounds "y") :
    TraceSafe M bounds (row_wise_maxKernel "x" "y" n B) s ∧
      TraceSafe M bounds (row_wise_max_inlinedKernel "x" "y" n B) s := by
  constructor <;>
    simp [TraceSafe,row_wise_maxKernel,row_wise_max_inlinedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,hB,pid,hx,hy,State.setReg,store,Region.cast,
      ComputeDType.eraseDType]
  all_goals first | exact ⟨hx,hy⟩ | exact hx | exact hy

theorem legal_inputs (n B : Nat) (hB : 0<B) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n B).Inputs,
      IO.FP.admissible n B vals ∧ StandardInputs (IO.FP.io Ext n B) vals ∧
      ∃ b s,(IO.FP.io Ext n B).InBounds b vals ∧ (IO.FP.io Ext n B).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext n B
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then B+1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,hB,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 1 at k;fin_cases k;exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 1 at k;fin_cases k;change TileIndex [B] at j
      have h:=j.1.isLt
      change TileShape.linearIndex [B] j < B+1
      simpa [TileShape.linearIndex,TileShape.product] using (show j.1.val<B+1 by omega)
    · intro k j act;change Fin 1 at k;fin_cases k;change TileIndex [1] at j
      have h:=j.1.isLt
      change TileShape.linearIndex [1] j < B+1
      simpa [TileShape.linearIndex,TileShape.product] using (show j.1.val<B+1 by omega)
    · intro k;exact k.elim0
  · intro k j act;change Fin 1 at k;fin_cases k;rfl

theorem equivalence_proof (n B : Nat) (R : Rules) : original n B ≡[R] candidate n B := by
  apply RoundedKernelPair.of_strict R.assumptions (original n B) (candidate n B) rfl rfl rfl
  intro M allowed vals dom bounds hb initial cells
  let s : State Ext := {initial with pids:=fun _=>0}
  have pid : s.pids 0=0 := rfl
  have hB : 0<B:=dom.1
  have hx (i : Fin B) : i.val<bounds "x" := by
    have h:=hb.2.1 (0:Fin 1) (i,()) trivial
    change TileShape.linearIndex [B] (i,())<bounds "x" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have hy : 0<bounds "y" := by
    have h:=hb.2.2.1 (0:Fin 1) (0,()) trivial
    exact h
  let xs : Fin B→Ext := fun i=>(s.mem "x" (s.pids 0*n+i.val)).read .real
  obtain ⟨a,ra,va,fa⟩:=RowWiseMaxFPEquiv.original_run M n B hB s xs (fun _=>rfl)
  obtain ⟨b,rb,vb,fb⟩:=RowWiseMaxFPEquiv.inlined_run M n B hB s xs (fun _=>rfl)
  have hs:=both_safe M n B hB s bounds pid hx hy
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds [{kernel:=row_wise_maxKernel "x" "y" n B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.1
  · change ScheduleSafe bounds [{kernel:=row_wise_max_inlinedKernel "x" "y" n B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.2
  · change runSchedule [{kernel:=row_wise_maxKernel "x" "y" n B,backend:=M,pids:=fun _=>0}] initial=some a
    rw [runSchedule_singleton];exact ra
  · change runSchedule [{kernel:=row_wise_max_inlinedKernel "x" "y" n B,backend:=M,pids:=fun _=>0}] initial=some b
    rw [runSchedule_singleton];exact rb
  · intro o j act;change Fin 1 at o;fin_cases o
    change TileIndex [1] at j
    have e : j=(0,()) := Subsingleton.elim _ _
    subst j
    change mapCell id (a.mem "y" 0)=mapCell id (b.mem "y" 0)
    exact congrArg (mapCell id) (va.trans vb.symm)
  · intro rg off outside
    apply fa
    exact outside.1 (0:Fin 1) (0,()) trivial
  · intro rg off outside
    apply fb
    exact outside.1 (0:Fin 1) (0,()) trivial

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.RowWiseMax.RoundedFP
