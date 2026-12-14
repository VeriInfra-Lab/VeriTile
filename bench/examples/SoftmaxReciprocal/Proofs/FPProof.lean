import bench.examples.SoftmaxReciprocal.Proofs.FPProblem
import bench.examples.SoftmaxReciprocal.IO
import bench.examples.SoftmaxReciprocal.Contract
import bench.examples.SoftmaxReciprocal.Kernels
import bench.examples.SoftmaxReciprocal.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Reciprocal
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.ReciprocalExceptional
import bench.examples.SoftmaxReciprocal.Proofs.RoundedGuards
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open SoftmaxReciprocalFPEquiv
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private theorem both_safe (M : Algebra Ext) (B : Nat) (hB : 0<B) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (hx : ∀ i : Fin B,i.val<bounds "x") (hy : ∀ i : Fin B,i.val<bounds "y") :
    TraceSafe M bounds (originalKernel "x" "y" B) s ∧
      TraceSafe M bounds (reciprocalKernel "x" "y" B) s := by
  constructor <;>
    simp [TraceSafe,originalKernel,reciprocalKernel,stable_softmaxKernel,reciprocal_softmaxKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,hB,pid,hx,hy,State.setReg,store,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals exact ⟨hx,hy⟩

theorem legal_inputs (B : Nat) (hB : 0<B) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext B).Inputs,
      IO.FP.admissible B vals ∧ StandardInputs (IO.FP.io Ext B) vals ∧
      ∃ b s,(IO.FP.io Ext B).InBounds b vals ∧ (IO.FP.io Ext B).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext B
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then B else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,hB,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 1 at k;fin_cases k;exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [B] j<B
      simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k j act;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [B] j<B
      simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k;exact k.elim0
  · intro k j act;change Fin 1 at k;fin_cases k;rfl

/-- The public result handles all denominator constructors, rather than
requiring every valid reduction tree to have a finite nonzero sum. -/
theorem equivalence_proof (B : Nat) (R : Rules) : original B ≡[R] candidate B := by
  apply RoundedKernelPair.of_equivalent R (p:=original B) (q:=candidate B) rfl
  intro r ok plans vals adm std bounds hb initial cells xs hx ys hy
  let ka:=originalKernel "x" "y" B
  let kb:=reciprocalKernel "x" "y" B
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
  have by' (i : Fin B) : i.val<bounds "y" := by
    have h:=hb.2.2.1 (0:Fin 1) (i,()) trivial
    change TileShape.linearIndex [B] (i,())<bounds "y" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  let x : Fin B→Ext := fun i=>(s.mem "x" (s.pids 0*B+i.val)).read .real
  have input_bounded (i : Fin B) : Bounded (x i) := by
    have h := std (0:Fin 1) (i,()) trivial
    change Bounded (vals (0:Fin 1) (i,())) at h
    have c:=cells (0:Fin 1) (i,()) trivial
    change initial.mem "x" (TileShape.linearIndex [B] (i,())) =
      Cell.mk .real (mapValue id .real (vals (0:Fin 1) (i,()))) at c
    have eq:=congrArg (fun c : Cell Ext=>c.read .real) c
    have e : x i=vals (0:Fin 1) (i,()) := by
      simpa [x,pid,s,g,LaunchProgram.on,Invocation.initial,bindRegisters,TileShape.linearIndex,TileShape.product,mapValue] using eq
    rw [e]
    exact h
  have hn := numerator_finite r plans B adm x input_bounded
  have hd := denominator_grid r plans B x
  obtain ⟨a,ra,va,fa⟩:=original_run M B adm s x (fun _=>rfl)
  obtain ⟨b,rb,vb,fb⟩:=reciprocal_run M B adm s x (fun _=>rfl)
  have hs:=both_safe M B adm s bounds pid bx by'
  refine ⟨⟨hs.1,by intros;trivial⟩,⟨hs.2,by intros;trivial⟩,a,b,?_,?_,?_,?_,?_⟩
  · change (exec M ka s).bind some=some a
    rw [ra];rfl
  · change (exec M kb s).bind some=some b
    rw [rb];rfl
  · intro o j act;change Fin 1 at o;fin_cases o
    change TileIndex [B] at j
    rcases j with ⟨i,⟨⟩⟩
    change mapCell id (a.mem "y" (TileShape.linearIndex [B] (i,())))=mapCell id (b.mem "y" (TileShape.linearIndex [B] (i,())))
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
    have same := reciprocal_all_denominators r plans ok (exponentials M B x i) (denominator M B x) (hn i) hd
    have same' : FP.Reciprocal.quotient .fp32 M (exponentials M B x i) (denominator M B x) =
      FP.Reciprocal.reciprocal .fp32 M (exponentials M B x i) (denominator M B x) := same
    have ea := (va i).trans ((congrArg (fun v=>Cell.mk .bf16 (output M v)) same').trans (vb i).symm)
    simpa [pid] using congrArg (mapCell id) ea
  · intro rg off outside
    apply fa
    by_cases h : rg="y"
    · right;intro i
      have hh:=outside.1 (0:Fin 1) (i,()) trivial
      change rg≠"y" ∨ off ≠ TileShape.linearIndex [B] (i,()) at hh
      simpa [pid,h,TileShape.linearIndex,TileShape.product] using hh
    · exact Or.inl h
  · intro rg off outside
    apply fb
    by_cases h : rg="y"
    · right;intro i
      have hh:=outside.1 (0:Fin 1) (i,()) trivial
      change rg≠"y" ∨ off ≠ TileShape.linearIndex [B] (i,()) at hh
      simpa [pid,h,TileShape.linearIndex,TileShape.product] using hh
    · exact Or.inl h

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
