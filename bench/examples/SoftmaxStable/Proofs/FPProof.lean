import bench.examples.SoftmaxStable.Proofs.FPProblem
import bench.examples.SoftmaxStable.IO
import bench.examples.SoftmaxStable.Contract
import bench.examples.SoftmaxStable.Kernels
import bench.examples.SoftmaxStable.Proofs.FP
import VeriTile.Triton.Float.ExponentialLaws
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.StrictLaunches
import bench.examples.SoftmaxStable.Proofs.RoundedValues
import VeriTile.Meta.Disprove

namespace VeriTile.Bench.Examples.SoftmaxStable.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.SoftmaxStable.Kernels
open SoftmaxStableFPExecution
open RoundedExt.Single (back plans exp0_exact)
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private def vals : (IO.FP.io Ext 1).Inputs := fun k _ => by
  have eq : k = (0 : Fin 1) := Fin.eq_zero k
  subst k
  exact Ext.fin 128
private def bounds (r : RegionName) : Nat := if r="x" ∨ r="y" then 1 else 0
private def initial : State Ext :=
  {mem:=fun _ _=>.mk .real (.fin 128),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
private def g : LaunchProgram := {pids:=fun _=>0}
private abbrev left := naive_softmaxKernel "x" "y" 1
private abbrev right := stable_softmaxKernel "x" "y" 1

private theorem input_standard : StandardInputs (IO.FP.io Ext 1) vals := by
  intro k j a;change Fin 1 at k;fin_cases k
  exact ⟨128,rfl,by norm_num [standardBound]⟩

private theorem input_bounds : (IO.FP.io Ext 1).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [1] j < 1; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [1] j < 1; simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k;exact k.elim0

private theorem input_cells : (IO.FP.io Ext 1).InputCells vals initial := by
  intro k j a;change Fin 1 at k;fin_cases k;rfl

private theorem actual_max : maximum back (fun _ : Fin 1=>.fin 128) = .fin 128 := by
  change pickFold Ext.maxNum .negInf ((List.finRange 1).map (fun _=>Ext.fin 128)) = _
  rfl

private theorem sum_inf : rowSum back (fun _ : Fin 1 => .posInf) = .posInf := by
  simp only [rowSum,back,FP.ScalarReduction.algebra,plans,FP.Equational.ReductionPlan.withSeed,
    TileShape.axisDim,FP.Equational.ReductionTree.ofList,List.finRange_succ,List.finRange_zero,
    List.map_nil,List.foldr_cons,List.foldr_nil,FP.ScalarReduction.value,FP.ScalarReduction.inputs,
    Single.zero_fin]
  change back.binary (some .fp32) .real .add .posInf (.fin 0) = .posInf
  rfl

private theorem sum_one : rowSum back (fun _ : Fin 1 => .fin 1) = .fin 1 := by
  simp only [rowSum,back,FP.ScalarReduction.algebra,plans,FP.Equational.ReductionPlan.withSeed,
    TileShape.axisDim,FP.Equational.ReductionTree.ofList,List.finRange_succ,List.finRange_zero,
    List.map_nil,List.foldr_cons,List.foldr_nil,FP.ScalarReduction.value,FP.ScalarReduction.inputs,
    Single.zero_fin]
  change back.binary (some .fp32) .real .add (.fin 1) (.fin 0) = .fin 1
  rw [Single.back_add,add_zero]

private theorem left_value : normalizedValue back (exponentials back (fun _ : Fin 1=>.fin 128)) 0 = .nan := by
  have e : exponentials back (fun _ : Fin 1=>.fin 128) = fun _=>.posInf := funext fun _=>exp128_overflow
  rw [e]
  unfold normalizedValue
  rw [sum_inf,Single.back_div_inf,Single.back_cast_nan]

private theorem right_value : normalizedValue back (shifted back (fun _ : Fin 1=>.fin 128)) 0 = .fin 1 := by
  have e : shifted back (fun _ : Fin 1=>.fin 128) = fun _=>.fin 1 := by
    funext i
    unfold shifted
    rw [actual_max,Single.back_sub,add_neg_cancel,exp0_exact]
  rw [e]
  unfold normalizedValue
  rw [sum_one,Single.back_div _ _ one_ne_zero,div_one,bf16_one]

private theorem actual_left : ∃ t, exec back left (g.on left back |>.initial initial) = some t ∧
    t.mem "y" 0 = Cell.mk .bf16 Ext.nan := by
  obtain ⟨t,ran,values,_⟩:=naive_run back "x" "y" 1 (fun _=>.fin 128) (g.on left back |>.initial initial) (fun _=>load128)
  refine ⟨t,ran,?_⟩
  have e := values (0:Fin 1)
  change t.mem "y" 0 = Cell.mk .bf16 (normalizedValue back (exponentials back (fun _ : Fin 1=>.fin 128)) 0) at e
  rwa [left_value] at e

private theorem actual_right : ∃ t, exec back right (g.on right back |>.initial initial) = some t ∧
    t.mem "y" 0 = Cell.mk .bf16 (Ext.fin 1) := by
  obtain ⟨t,ran,values,_⟩:=stable_run back "x" "y" 1 (by decide) (fun _=>.fin 128) (g.on right back |>.initial initial) (fun _=>load128)
  refine ⟨t,ran,?_⟩
  have e := values (0:Fin 1)
  change t.mem "y" 0 = Cell.mk .bf16 (normalizedValue back (shifted back (fun _ : Fin 1=>.fin 128)) 0) at e
  rwa [right_value] at e

private theorem both_safe :
    TraceSafe back bounds left (g.on left back |>.initial initial) ∧
      TraceSafe back bounds right (g.on right back |>.initial initial) := by
  constructor <;>
    simp [TraceSafe,naive_softmaxKernel,stable_softmaxKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,g,LaunchProgram.on,Invocation.initial,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType]
  all_goals rfl

theorem strong_counterexample : ((original 1).pair (candidate 1)).Inequivalent := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  let xs := [(left,g)]
  have serial : Serialization ((original 1).launches vals) xs :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,plans,vals,by change 0 < (1:Nat); decide,input_standard,bounds,initial,
    input_bounds,input_cells,xs,serial,?_,a,?_,?_⟩
  · exact ⟨both_safe.1,by intros;trivial⟩
  · change (exec back left (g.on left back |>.initial initial)).bind some=some a
    rw [ar];rfl
  · intro ys hs
    have e : ys=[(right,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hs
    subst ys
    refine ⟨⟨both_safe.2,by intros;trivial⟩,b,?_,(0:Fin 1),(0,()),trivial,?_⟩
    · change (exec back right (g.on right back |>.initial initial)).bind some=some b
      rw [br];rfl
    · change mapCell id (a.mem "y" 0) ≠ mapCell id (b.mem "y" 0)
      rw [ac,bc]
      intro h
      have q := congrArg (fun c : Cell Ext => c.read .bf16) h
      change Ext.nan = Ext.fin 1 at q
      cases q

theorem inequivalence_proof (R : Rules) : ¬ (original 1 ≡[R] candidate 1) := by
  intro claim
  exact RoundedKernelPair.refutes R strong_counterexample claim

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.SoftmaxStable.RoundedFP
