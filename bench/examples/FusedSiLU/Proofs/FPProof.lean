import bench.examples.FusedSiLU.Proofs.FPProblem
import bench.examples.FusedSiLU.IO
import bench.examples.FusedSiLU.Contract
import bench.examples.FusedSiLU.Kernels
import bench.examples.FusedSiLU.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.FusedSiLU.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem both_safe (M : Algebra Ext) (B : Nat) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (h0 : ∀ j : Fin B, j.val < bounds "x") (h1 : ∀ j : Fin B, j.val < bounds "gate") (h2 : ∀ j : Fin B, j.val < bounds "residual") (h3 : ∀ j : Fin B, j.val < bounds "out") (h4 : ∀ j : Fin B, j.val < bounds "z") (h5 : ∀ j : Fin B, j.val < bounds "silu") :
    TraceSafe M bounds (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B) s ∧ TraceSafe M bounds (fused_siluKernel "x" "gate" "residual" "out" B) s := by
  constructor <;>
    simp [TraceSafe,unfusedSiLUKernel,silu_gateKernel,silu_activationKernel,silu_residualKernel,fused_siluKernel,ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,natLt,pid,State.setReg,store,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,h0,h1,h2,h3,h4,h5]

theorem legal_inputs (B : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext B).Inputs,
      IO.FP.admissible B vals ∧ StandardInputs (IO.FP.io Ext B) vals ∧
      ∃ b s,(IO.FP.io Ext B).InBounds b vals ∧ (IO.FP.io Ext B).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext B
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then B else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;> (change TileIndex [B] at j; change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
    · intro k j act;change Fin 1 at k;fin_cases k;change TileIndex [B] at j;change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k j act;change Fin 2 at k;fin_cases k <;> (change TileIndex [B] at j; change TileShape.linearIndex [B] j < B; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

theorem equivalence_proof (B : Nat) (R : Rules) : original B ≡[R] candidate B := by
  apply RoundedKernelPair.of_strict R.assumptions (original B) (candidate B) rfl rfl rfl
  intro M allowed vals dom bounds hb initial cells
  let s : State Ext := {initial with pids:=fun _=>0}
  have pid : s.pids 0=0 := rfl
  change (IO.FP.io Ext B).InBounds bounds vals at hb
  have h0 (j : Fin B) : j.val<bounds "x" := by
    have h:=hb.2.1 (0:Fin 3) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "x" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h1 (j : Fin B) : j.val<bounds "gate" := by
    have h:=hb.2.1 (1:Fin 3) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "gate" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h2 (j : Fin B) : j.val<bounds "residual" := by
    have h:=hb.2.1 (2:Fin 3) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "residual" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h3 (j : Fin B) : j.val<bounds "out" := by
    have h:=hb.2.2.1 (0:Fin 1) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "out" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h4 (j : Fin B) : j.val<bounds "z" := by
    have h:=hb.2.2.2 (0:Fin 2) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "z" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have h5 (j : Fin B) : j.val<bounds "silu" := by
    have h:=hb.2.2.2 (1:Fin 2) (j,()) trivial
    change TileShape.linearIndex [B] (j,())<bounds "silu" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  let x0 : Fin B→Ext := fun j=>(s.mem "x" (s.pids 0*B+j.val)).read .real
  let x1 : Fin B→Ext := fun j=>(s.mem "gate" (s.pids 0*B+j.val)).read .real
  let x2 : Fin B→Ext := fun j=>(s.mem "residual" (s.pids 0*B+j.val)).read .real
  obtain ⟨a,ra,va,fa⟩:=FusedSiLUFPEquiv.unfused_run M B s x0 x1 x2 (fun _=>rfl) (fun _=>rfl) (fun _=>rfl)
  obtain ⟨b,rb,vb,_,fb⟩:=FusedSiLUFPEquiv.fused_run M B s x0 x1 x2 (fun _=>rfl) (fun _=>rfl) (fun _=>rfl)
  have hs:=both_safe M B s bounds pid h0 h1 h2 h3 h4 h5
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds [{kernel:=unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.1
  · change ScheduleSafe bounds [{kernel:=fused_siluKernel "x" "gate" "residual" "out" B,backend:=M,pids:=fun _=>0}] initial
    rw [scheduleSafe_singleton];exact hs.2
  · change runSchedule [{kernel:=unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B,backend:=M,pids:=fun _=>0}] initial=some a
    rw [runSchedule_singleton];exact ra
  · change runSchedule [{kernel:=fused_siluKernel "x" "gate" "residual" "out" B,backend:=M,pids:=fun _=>0}] initial=some b
    rw [runSchedule_singleton];exact rb
  · intro o j act;change Fin 1 at o;fin_cases o
    change TileIndex [B] at j
    rcases j with ⟨j, ⟨⟩⟩
    change mapCell id (a.mem "out" (TileShape.linearIndex [B] (j,())))=mapCell id (b.mem "out" (TileShape.linearIndex [B] (j,())))
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
    have e := (va j).trans (vb j).symm
    simpa [pid] using congrArg (mapCell id) e
  · change (IO.FP.io Ext B).Frame vals initial a
    intro rg off outside
    apply fa
    · by_cases hr : rg = "out"
      · right
        intro j
        have hh := outside.1 (0:Fin 1) (j,()) trivial
        change rg ≠ "out" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr
    · by_cases hr : rg = "z"
      · right
        intro j
        have hh := outside.2 (0:Fin 2) (j,()) trivial
        change rg ≠ "z" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr
    · by_cases hr : rg = "silu"
      · right
        intro j
        have hh := outside.2 (1:Fin 2) (j,()) trivial
        change rg ≠ "silu" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr
  · change (IO.FP.io Ext B).Frame vals initial b
    intro rg off outside
    apply fb
    · by_cases hr : rg = "out"
      · right
        intro j
        have hh := outside.1 (0:Fin 1) (j,()) trivial
        change rg ≠ "out" ∨ off ≠ TileShape.linearIndex [B] (j,()) at hh
        simpa [pid,hr,IO.FP.io,TileShape.linearIndex,TileShape.product] using hh
      · exact Or.inl hr

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedSiLU.RoundedFP
