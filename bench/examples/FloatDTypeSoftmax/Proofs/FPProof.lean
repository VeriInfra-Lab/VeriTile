import bench.examples.FloatDTypeSoftmax.Proofs.FPProblem
import bench.examples.FloatDTypeSoftmax.IO
import bench.examples.FloatDTypeSoftmax.Contract
import bench.examples.FloatDTypeSoftmax.Kernels
import bench.examples.FloatDTypeSoftmax.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Reciprocal
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.StrictLaunches
import VeriTile.Meta.Disprove
import bench.examples.FloatDTypeSoftmax.Proofs.RoundedValues
namespace VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels
open FloatDTypeSoftmaxFPEquiv
open RoundedExt.Single
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def xval (i : Nat) : ℝ := if i=0 then -1 else 0
private def xs (i : Fin 2) : Ext := .fin (xval i.val)
private def vals : (IO.FP.io Ext 2).Inputs := fun k j => by
  have eq : k=(0:Fin 1) := Fin.eq_zero k
  subst k
  exact Ext.fin (xval j.1.val)
private def bounds (r : RegionName) : Nat := if r="x" ∨ r="y" then 2 else 0
private def initial : State Ext :=
  {mem:=fun _ i=>.mk .real (.fin (xval i)),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
private def g : LaunchProgram := {pids:=fun _=>0}
private abbrev left := originalKernel "x" "y" 2
private abbrev right := reciprocalKernel "x" "y" 2

private theorem input_standard : StandardInputs (IO.FP.io Ext 2) vals := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  change TileIndex [2] at j
  refine ⟨xval j.1.val,rfl,?_⟩
  unfold xval
  split_ifs <;> norm_num [standardBound]

private theorem input_bounds : (IO.FP.io Ext 2).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [2] j<2;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [2] j<2;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k;exact k.elim0
private theorem input_cells : (IO.FP.io Ext 2).InputCells vals initial := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  rcases j with ⟨i,⟨⟩⟩
  change Cell.mk .real (Ext.fin (xval (TileShape.linearIndex [2] (i,()))))=Cell.mk .real (Ext.fin (xval i.val))
  simp [TileShape.linearIndex,TileShape.product]

private theorem loadA : back.fp32Load (.fin (-1))=.fin (-1) := by
  rw [back_load]
  exact near24 (-1) 0 (by norm_num) (by norm_num) (by norm_num) (-1) (by norm_num)
private theorem loadB : back.fp32Load (.fin 0)=.fin 0 := by
  rw [back_load,nearestIn_zero]
private theorem loaded_input (i : Fin 2) : back.fp32Load (.fin (xval i.val))=xs i := by
  unfold xs xval
  split_ifs <;> first | exact loadA | exact loadB

private theorem cast_loaded (i : Fin 2) : loaded back (xs i)=xs i := by
  unfold loaded
  rw [show back.fp32Load (xs i)=xs i from loaded_input i]
  unfold xs xval
  split_ifs <;> first | exact cast64_negone | exact cast64_zero

private theorem center :
    back.reduceMax (some .fp64) (shape := [2]) ⟨0,by simp⟩ Bool.false
      (fun i => loaded back (xs i.1)) PUnit.unit=.fin 0 := by
  simp only [cast_loaded]
  change pickFold Ext.maxNum .negInf ((List.finRange 2).map xs)=_
  simp [List.finRange_succ,List.finRange_zero,pickFold,xs,xval,Ext.maxNum,Ext.lt]

private theorem exp_vals : exponentials back 2 xs = fun i=>.fin (if i.val=0 then e64 else 1) := by
  funext i
  unfold exponentials
  rw [center,cast_loaded]
  unfold xs xval
  rw [sub64]
  split_ifs
  · rw [sub_zero]
    have n : nearestIn f53 (-1)=.fin (-1) := by simpa using near64_integer (-1) (by norm_num)
    rw [n,exp64_nearest]
  · rw [sub_zero,nearestIn_zero,exp64_zero]

private theorem den_value : denominator back 2 xs=.fin den64 := by
  unfold denominator
  rw [exp_vals]
  simp only [back,FP.ScalarReduction.algebra,algebraOf,plans,FP.Equational.ReductionPlan.withSeed,TileShape.axisDim,
    FP.Equational.ReductionTree.ofList,List.finRange_succ,List.finRange_zero,List.map_nil,List.map_cons,
    List.foldr_cons,List.foldr_nil,treeSum,axisLanes,round64_zero]
  change nearestExactSingle.apply none (some .fp64) .real
    ((Ext.fin e64).add (nearestExactSingle.apply none (some .fp64) .real ((Ext.fin 1).add (.fin 0))))=_
  simp only [Ext.add,add_zero,Rounding.apply,round64_one]
  simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  exact denominator64_nearest

private theorem lit64 : back.literal (some .fp64) .real 1=.fin 1 := round64_one

private theorem left_value : output back (FP.Reciprocal.quotient .fp64_fp32 back
    (exponentials back 2 xs 0) (denominator back 2 xs))=.fin direct64 := by
  rw [exp_vals,den_value]
  change back.cast (some .fp32) .real .real (back.binary (some .fp64) .real .div (.fin e64) (.fin den64))=_
  rw [direct64_nearest,back_widen]
private theorem right_value : output back (FP.Reciprocal.reciprocal .fp64_fp32 back
    (exponentials back 2 xs 0) (denominator back 2 xs))=.fin product64 := by
  rw [exp_vals,den_value]
  change back.cast (some .fp32) .real .real (back.binary (some .fp64) .real .mul (.fin e64)
     (back.binary (some .fp64) .real .div (back.literal (some .fp64) .real 1) (.fin den64)))=_
  rw [lit64,inverse64_nearest,product64_nearest,back_widen]

private theorem actual_left : ∃ t, exec back left (g.on left back |>.initial initial) = some t ∧
    t.mem "y" 0 = Cell.mk .real (.fin direct64) := by
  obtain ⟨t,ran,h,_⟩:=original_run back 2 (by decide) (g.on left back |>.initial initial) xs
    (fun i=>by simp [g,LaunchProgram.on,Invocation.initial,bindRegisters,initial,xs])
  refine ⟨t,ran,?_⟩
  have e:=h (0:Fin 2)
  change t.mem "y" 0=Cell.mk .real (output back (FP.Reciprocal.quotient .fp64_fp32 back
    (exponentials back 2 xs 0) (denominator back 2 xs))) at e
  rwa [left_value] at e

private theorem actual_right : ∃ t, exec back right (g.on right back |>.initial initial) = some t ∧
    t.mem "y" 0 = Cell.mk .real (.fin product64) := by
  obtain ⟨t,ran,h,_⟩:=reciprocal_run back 2 (by decide) (g.on right back |>.initial initial) xs
    (fun i=>by simp [g,LaunchProgram.on,Invocation.initial,bindRegisters,initial,xs])
  refine ⟨t,ran,?_⟩
  have e:=h (0:Fin 2)
  change t.mem "y" 0=Cell.mk .real (output back (FP.Reciprocal.reciprocal .fp64_fp32 back
    (exponentials back 2 xs 0) (denominator back 2 xs))) at e
  rwa [right_value] at e

private theorem both_safe :
    TraceSafe back bounds left (g.on left back |>.initial initial) ∧
      TraceSafe back bounds right (g.on right back |>.initial initial) := by
  constructor <;>
    simp [TraceSafe,originalKernel,reciprocalKernel,stable_softmax_fp64Kernel,reciprocal_softmax_fp64Kernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,numericLt,numericLe,bop,TileShape.axisDim,TileShape.eraseAxis,g,LaunchProgram.on,Invocation.initial,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType,bindRegisters,
      Broadcast.leftIndex,Broadcast.rightIndex]

theorem strong_counterexample : ((original 2).pair (candidate 2)).Inequivalent := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  let order := [(left,g)]
  have serial : Serialization ((original 2).launches vals) order :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,plans,vals,by change 0 < (2:Nat); decide,input_standard,bounds,initial,
    input_bounds,input_cells,order,serial,?_,a,?_,?_⟩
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
      have q := congrArg (fun c : Cell Ext => c.read .real) h
      change Ext.fin direct64 = Ext.fin product64 at q
      have he:=Ext.fin.inj q
      norm_num [direct64,product64] at he

theorem inequivalence_proof (R : Rules) : ¬ (original 2 ≡[R] candidate 2) := by
  intro claim
  exact RoundedKernelPair.refutes R strong_counterexample claim

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP
