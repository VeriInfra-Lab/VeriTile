import bench.examples.RowWiseSum.Proofs.FPProblem
import bench.examples.RowWiseSum.IO
import bench.examples.RowWiseSum.Contract
import bench.examples.RowWiseSum.Kernels
import bench.examples.RowWiseSum.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Float.ReductionSchedule
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import Mathlib.Data.Fin.Rev
import VeriTile.Triton.Float.Rounded.SumRewrite
import VeriTile.Triton.Float.Rounded.StrictLaunches

namespace VeriTile.Bench.Examples.RowWiseSum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open FP.Equational FP.ReductionSchedule FP.ScalarReduction
open VeriTile.Bench.Examples.RowWiseSum.Kernels
open RowWiseSumFPEquiv
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private theorem both_safe (M : Algebra Ext) (n B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (hx : ∀ i : Fin B,i.val<bounds "x") (hy : 0<bounds "y") :
    TraceSafe M bounds (row_wise_sumKernel "x" "y" n B) s ∧
      TraceSafe M bounds (row_wise_sum_reversedKernel "x" "y" n B) s := by
  have hB1 : 1 ≤ B := hB
  have hlanes : ∀ x : Fin B, x.val ≤ B - 1 := fun x => by omega
  constructor <;>
    simp [TraceSafe,row_wise_sumKernel,row_wise_sum_reversedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,pid,hx,hy,State.setReg,store,Region.cast,
      ComputeDType.eraseDType,natLe,hB1,hlanes]
  intro i
  have h := hx i.rev
  simpa only [Fin.val_rev,Nat.sub_sub,Nat.add_comm] using h

/-- Exactly the two normalization paths used by the Legacy reduction proof,
    but evaluated in the public rounded backend, including the load. -/
def reductionGuards (r : Rounding) (plans : Plans) (B : Nat) (xs : Fin B→Ext) : Prop :=
  let p:=plan B plans.sums
  let q:=reindex p Fin.revPerm
  ScheduleDomain (algebraOf r plans) (guards r)
    (fun j=>(RoundedKernelPair.backend r plans).fp32Load (xs j)) p q

theorem reduction_agrees (r : Rounding) (ok : AdmitsTable r) (plans : Plans)
    (B : Nat) (xs : Fin B→Ext) (h : reductionGuards r plans B xs) :
    reducedValue (RoundedKernelPair.backend r plans) B xs =
      reducedValue (RoundedKernelPair.backend r plans) B (fun j=>xs j.rev) := by
  let p:=plan B plans.sums
  let q:=reindex p Fin.revPerm
  let x : Fin B→Ext:=fun j=>(RoundedKernelPair.backend r plans).fp32Load (xs j)
  have a:=rewrite_sound r ok.1 plans x (normalize p.tree) h.left
  have b:=rewrite_sound r ok.1 plans x (normalize q.tree) h.right
  rw [sorted_lanes p] at a
  rw [sorted_lanes q] at b
  have e:=a.trans b.symm
  change value (algebraOf r plans) x _ p.tree = value (algebraOf r plans) x _ (reindexTree Fin.revPerm p.tree) at e
  rw [value_reindex] at e
  exact e

/-- Conditional full public judgment. The added premise is not part of the
    published problem and is not asserted for all StandardInputs. -/
theorem conditional_equivalence_proof (n B : Nat) (hB : 0 < B) (R : Rules)
    (ready : ∀ r : Rounding, AdmitsTable r → ∀ plans vals,
      IO.FP.admissible n B vals → StandardInputs (IO.FP.io Ext n B) vals →
      ∀ initial : State Ext, (IO.FP.io Ext n B).InputCells vals initial →
        reductionGuards r plans B (fun j => (initial.mem "x" j.val).read .real)) :
    original n B ≡[R] candidate n B := by
  apply RoundedKernelPair.of_equivalent R (p:=original n B) (q:=candidate n B) rfl
  intro r ok plans vals adm std bounds hb initial cells xs hx ys hy
  let ka:=row_wise_sumKernel "x" "y" n B
  let kb:=row_wise_sum_reversedKernel "x" "y" n B
  let g : LaunchProgram:={pids:=fun _=>0}
  have lx : xs=[(ka,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(kb,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=RoundedKernelPair.backend r plans
  let s:=(g.on ka M).initial initial
  have pid : s.pids 0=0 := rfl
  have bx (i : Fin B) : i.val<bounds "x" := by
    have h:=hb.2.1 (0:Fin 1) (i,()) trivial
    change TileShape.linearIndex [B] (i,())<bounds "x" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have by' : 0<bounds "y" := hb.2.2.1 (0:Fin 1) (0,()) trivial
  let x : Fin B→Ext := fun i=>(s.mem "x" (s.pids 0*n+i.val)).read .real
  obtain ⟨a,ra,va,fa⟩:=original_run M n B s x (fun _=>rfl)
  obtain ⟨b,rb,vb,fb⟩:=reversed_run M n B hB s x (fun _=>rfl)
  have hs:=both_safe M n B hB s bounds pid bx by'
  have same : reducedValue M B x = reducedValue M B (fun j=>x j.rev) :=
    reduction_agrees r ok plans B x (by simpa [x,pid,s,g,LaunchProgram.on,Invocation.initial,bindRegisters] using ready r ok plans vals adm std initial cells)
  refine ⟨⟨hs.1,by intros;trivial⟩,⟨hs.2,by intros;trivial⟩,a,b,?_,?_,?_,?_,?_⟩
  · change (exec M ka s).bind some=some a
    rw [ra];rfl
  · change (exec M kb s).bind some=some b
    rw [rb];rfl
  · intro o j act;change Fin 1 at o;fin_cases o
    change TileIndex [1] at j
    have e : j=(0,()) := Subsingleton.elim _ _
    subst j
    change mapCell id (a.mem "y" 0)=mapCell id (b.mem "y" 0)
    have eq := va.trans ((congrArg (Cell.mk .real) same).trans vb.symm)
    simpa [pid] using congrArg (mapCell id) eq
  · intro rg off outside
    apply fa
    exact outside.1 (0:Fin 1) (0,()) trivial
  · intro rg off outside
    apply fb
    exact outside.1 (0:Fin 1) (0,()) trivial

#axiomsClean reduction_agrees
#axiomsClean conditional_equivalence_proof
end
end VeriTile.Bench.Examples.RowWiseSum.RoundedFP
