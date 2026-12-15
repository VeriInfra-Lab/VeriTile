import bench.examples.FusedLayerNorm.Proofs.FPProblem
import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Contract
import bench.examples.FusedLayerNorm.Proofs.FP
import VeriTile.Triton.Float.CountConversionLaws
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import bench.examples.FusedLayerNorm.Proofs.BoundedExactSingle
import bench.examples.FusedLayerNorm.Proofs.AdmittedExecution
import VeriTile.Triton.Float.Rounded.StrictLaunches

namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

/-- Real legal inputs exist for every shape satisfying the revised contract. -/
theorem legal_inputs (N stride : Nat) (ε : ℝ) (hn : 0<N) (hw : N<2^64) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext N stride ε).Inputs,
      IO.FP.admissible N stride ε vals ∧ StandardInputs (IO.FP.io Ext N stride ε) vals ∧
      ∃ b s, (IO.FP.io Ext N stride ε).InBounds b vals ∧ (IO.FP.io Ext N stride ε).InputCells vals s := by
  classical
  let io := IO.FP.io Ext N stride ε
  let vals : io.Inputs := fun k _ => defaultValue io.inputs[k].dtype
  let s : State Ext := {mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName) := if rg∈io.buffers then N else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨hn,hw⟩,?_,b,s,?_,?_⟩
  · intro k j act; change Fin 3 at k; fin_cases k
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act; change Fin 3 at k; fin_cases k
      all_goals change TileShape.linearIndex [N] j < N
      all_goals simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k j act; change Fin 1 at k; fin_cases k
      change TileShape.linearIndex [N] j < N
      simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro k j act; change Fin 3 at k; fin_cases k <;> rfl

theorem equivalence_proof (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576)
    (ε : ℝ) (R : Rules) :
    original N stride ε ≡[R] candidate N stride ε := by
  apply RoundedKernelPair.of_equivalent R (p:=original N stride ε) (q:=candidate N stride ε) rfl
  intro r ok plans vals adm std bounds hb initial cells xs hx ys hy
  let ka := twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε
  let kb := fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε
  let g : LaunchProgram := {pids:=fun _=>0}
  have lx : xs=[(ka,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(kb,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M := RoundedKernelPair.backend r plans
  let s := (g.on ka M).initial initial
  have pid : s.pids 0=0 := rfl
  have bx (i : Fin N) : i.val<bounds "x" := by
    have h:=hb.2.1 (0:Fin 3) (i,()) trivial
    change TileShape.linearIndex [N] (i,())<bounds "x" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have len : N≤bounds "x" := by
    by_contra! nlt
    exact (Nat.lt_irrefl _) (bx ⟨bounds "x",nlt⟩)
  have bg (i : Fin N) : i.val<bounds "gamma" := by
    have h:=hb.2.1 (1:Fin 3) (i,()) trivial
    change TileShape.linearIndex [N] (i,())<bounds "gamma" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have bb (i : Fin N) : i.val<bounds "beta" := by
    have h:=hb.2.1 (2:Fin 3) (i,()) trivial
    change TileShape.linearIndex [N] (i,())<bounds "beta" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have by' (i : Fin N) : i.val<bounds "y" := by
    have h:=hb.2.2.1 (0:Fin 1) (i,()) trivial
    change TileShape.linearIndex [N] (i,())<bounds "y" at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have finite (i : Fin N) : ∃ a : ℝ, M.fp32Load
      ((s.mem "x" (s.pids 0*stride+i.val)).read .real)=.fin a := by
    have h := std (0:Fin 3) (i,()) trivial
    change Bounded (vals (0:Fin 3) (i,())) at h
    have c := cells (0:Fin 3) (i,()) trivial
    change initial.mem "x" (TileShape.linearIndex [N] (i,())) =
      Cell.mk .real (mapValue id .real (vals (0:Fin 3) (i,()))) at c
    have eq := congrArg (fun c : Cell Ext=>c.read .real) c
    have e : (s.mem "x" (s.pids 0*stride+i.val)).read .real = vals (0:Fin 3) (i,()) := by
      simpa [pid,s,g,LaunchProgram.on,Invocation.initial,bindRegisters,TileShape.linearIndex,TileShape.product,mapValue] using eq
    obtain ⟨v,hv,bv⟩ := h
    rw [e,hv]
    exact Admitted.standard_load_finite r plans v bv
  choose x hx' using finite
  let gs : Fin N→Ext := fun i => M.fp32Load ((s.mem "gamma" i.val).read .real)
  let bs : Fin N→Ext := fun i => M.fp32Load ((s.mem "beta" i.val).read .real)
  obtain ⟨a,b,ra,rb,same,fa⟩ := admitted_outputs r ok plans "gamma" "beta" "y" stride ε x gs bs s
    hBlock hBlock' adm.1 adm.2 hx' (fun _=>rfl) (fun _=>rfl)
  have hs := both_safe M N stride ε s bounds pid len bg bb by'
  have frameA : (IO.FP.io Ext N stride ε).Frame vals initial a := by
    intro rg off outside
    apply fa
    by_cases hr : rg="y"
    · right; intro i
      have h := outside.1 (0:Fin 1) (i,()) trivial
      change rg ≠ "y" ∨ off ≠ TileShape.linearIndex [N] (i,()) at h
      simpa [pid,hr,TileShape.linearIndex,TileShape.product] using h
    · exact Or.inl hr
  refine ⟨⟨hs.1,by intros;trivial⟩,⟨hs.2,by intros;trivial⟩,a,b,?_,?_,?_,frameA,?_⟩
  · change (exec M ka s).bind some=some a
    rw [ra];rfl
  · change (exec M kb s).bind some=some b
    rw [rb];rfl
  · intro o j act
    unfold outputCell
    rw [same]
  · intro rg off outside
    rw [←same]
    exact frameA rg off outside

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
