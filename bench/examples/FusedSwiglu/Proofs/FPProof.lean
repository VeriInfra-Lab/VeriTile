import bench.examples.FusedSwiglu.Proofs.FPProblem
import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Contract
import bench.examples.FusedSwiglu.Kernels
import bench.examples.FusedSwiglu.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem both_safe (M : Algebra Ext) (n B : Nat) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (h0 : ∀ j : Fin B, j.val < n → j.val < bounds "X") (h1 : ∀ j : Fin B, j.val < n → j.val < bounds "Y") (h2 : ∀ j : Fin B, j.val < n → j.val < bounds "OUT") (h3 : ∀ j : Fin B, j.val < n → j.val < bounds "S") :
    TraceSafe M bounds (swiglu_unfused "X" "Y" "S" "OUT" n B) s ∧ TraceSafe M bounds (swiglu_fusedKernel "X" "Y" "OUT" n B) s := by
  constructor <;>
    simp [TraceSafe,swiglu_unfused,silu_stepKernel,mul_stepKernel,swiglu_fusedKernel,ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,natLt,pid,State.setReg,store,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,h0,h1,h2,h3]
  · exact ⟨h0,h3,h1,h2⟩
  · exact ⟨h0,h1,h2⟩

theorem legal_inputs (n B : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n B).Inputs,
      IO.FP.admissible n B vals ∧ StandardInputs (IO.FP.io Ext n B) vals ∧
      ∃ b s,(IO.FP.io Ext n B).InBounds b vals ∧ (IO.FP.io Ext n B).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext n B
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then B else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 2 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 2 at k;fin_cases k <;> (change TileIndex [B] at j; change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
    · intro k j act;change Fin 1 at k;fin_cases k;change TileIndex [B] at j;change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k j act;change Fin 1 at k;fin_cases k <;> (change TileIndex [B] at j; change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
  · intro k j act;change Fin 2 at k;fin_cases k <;> rfl

theorem equivalence_proof (n B : Nat) (R : Rules) : original n B ≡[R] candidate n B := by
  apply RoundedKernelPair.of_strict R.assumptions (original n B) (candidate n B) rfl rfl rfl
  intro M allowed vals dom bounds hb initial cells
  let s : State Ext := {initial with pids:=fun _=>0}
  have pid : s.pids 0=0 := rfl
  change (IO.FP.io Ext n B).InBounds bounds vals at hb
  have h0 (j : Fin B) : j.val < n → j.val<bounds "X" := by
    intro hj
    have h:=hb.2.1 (0:Fin 2) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using hj)
    change TileShape.linearIndex [B] (j,())<bounds "X" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h1 (j : Fin B) : j.val < n → j.val<bounds "Y" := by
    intro hj
    have h:=hb.2.1 (1:Fin 2) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using hj)
    change TileShape.linearIndex [B] (j,())<bounds "Y" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h2 (j : Fin B) : j.val < n → j.val<bounds "OUT" := by
    intro hj
    have h:=hb.2.2.1 (0:Fin 1) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using hj)
    change TileShape.linearIndex [B] (j,())<bounds "OUT" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h3 (j : Fin B) : j.val < n → j.val<bounds "S" := by
    intro hj
    have h:=hb.2.2.2 (0:Fin 1) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using hj)
    change TileShape.linearIndex [B] (j,())<bounds "S" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  let x0 : Fin B→Ext := fun j=>(s.mem "X" (s.pids 0*B+j.val)).read .real
  let x1 : Fin B→Ext := fun j=>(s.mem "Y" (s.pids 0*B+j.val)).read .real
  obtain ⟨a,ra,va,fa⟩:=FusedSwigluFPEquiv.unfused_run M n B s x0 x1 (fun _ _=>rfl) (fun _ _=>rfl)
  obtain ⟨b,rb,vb,_, fb⟩:=FusedSwigluFPEquiv.fused_run M n B s x0 x1 (fun _ _=>rfl) (fun _ _=>rfl)
  have hs:=both_safe M n B s bounds pid h0 h1 h2 h3
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds [{kernel:=swiglu_unfused "X" "Y" "S" "OUT" n B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.1
  · change ScheduleSafe bounds [{kernel:=swiglu_fusedKernel "X" "Y" "OUT" n B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.2
  · change runSchedule [{kernel:=swiglu_unfused "X" "Y" "S" "OUT" n B,backend:=M,pids:=fun _=>0}] initial=some a
    rw [runSchedule_singleton];exact ra
  · change runSchedule [{kernel:=swiglu_fusedKernel "X" "Y" "OUT" n B,backend:=M,pids:=fun _=>0}] initial=some b
    rw [runSchedule_singleton];exact rb
  · intro o j act;change Fin 1 at o;fin_cases o
    change TileIndex [B] at j
    rcases j with ⟨j, ⟨⟩⟩
    change mapCell id (a.mem "OUT" (TileShape.linearIndex [B] (j,())))=mapCell id (b.mem "OUT" (TileShape.linearIndex [B] (j,())))
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
    change TileShape.linearIndex [B] (j,()) < n at act
    have h : s.pids 0*B+j.val<n := by simpa [pid,TileShape.linearIndex,TileShape.product] using act
    have e := (va j h).trans (vb j h).symm
    simpa [pid] using congrArg (mapCell id) e
  · change (IO.FP.io Ext n B).Frame vals initial a
    intro rg off outside
    apply fa
    · by_cases hr : rg = "OUT"
      · right
        intro j hj
        have h : j.val < n := by simpa [pid] using hj
        have hh := outside.1 (0:Fin 1) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using h)
        change rg ≠ "OUT" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr
    · by_cases hr : rg = "S"
      · right
        intro j hj
        have h : j.val < n := by simpa [pid] using hj
        have hh := outside.2 (0:Fin 1) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using h)
        change rg ≠ "S" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr
  · change (IO.FP.io Ext n B).Frame vals initial b
    intro rg off outside
    apply fb
    · by_cases hr : rg = "OUT"
      · right
        intro j hj
        have h : j.val < n := by simpa [pid] using hj
        have hh := outside.1 (0:Fin 1) (j,()) (by change TileShape.linearIndex [B] (j,()) < n; simpa [TileShape.linearIndex,TileShape.product] using h)
        change rg ≠ "OUT" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
