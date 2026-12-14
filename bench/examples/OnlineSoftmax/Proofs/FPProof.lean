import bench.examples.OnlineSoftmax.Proofs.FPProblem
import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Contract
import bench.examples.OnlineSoftmax.Kernels
import bench.examples.OnlineSoftmax.Proofs.FP
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Rounded.StrictLaunches
import VeriTile.Meta.Disprove
import bench.examples.OnlineSoftmax.Proofs.RoundedValues
import VeriTile.Triton.Float.Rounded.SingleExponential
namespace VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
open OnlineSoftmaxFPExecution OnlineSoftmaxFPBatch SoftmaxStableFPExecution
open RoundedExt.Single (back plans exp0_exact)
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 18000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private def vals : (IO.FP.io Ext 3).Inputs := fun k j => by
  have eq : k=(0:Fin 1) := Fin.eq_zero k
  subst k
  exact .fin (j.1.val:ℝ)

private def bounds (r : RegionName) : Nat := if r="x" ∨ r="y" then 3 else 0
private def initial : State Ext :=
  {mem:=fun _ i=>.mk .real (.fin (i:ℝ)),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
private def g : LaunchProgram := {pids:=fun _=>0}
private abbrev left := batchSoftmaxKernel "x" "y" 3
private abbrev right := onlineSoftmaxKernel "x" "y" 3
private def xs : Fin 3→Ext := fun i=>.fin (i.val:ℝ)
private abbrev M := sourceEngine back

private theorem input_standard : StandardInputs (IO.FP.io Ext 3) vals := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  change TileIndex [3] at j
  refine ⟨j.1.val,rfl,?_⟩
  have hi:=j.1.isLt
  rw [abs_of_nonneg (by positivity)]
  norm_num [standardBound]
  exact_mod_cast (show j.1.val≤32768 by omega)

private theorem input_bounds : (IO.FP.io Ext 3).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [3] j<3;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k j a;change Fin 1 at k;fin_cases k;change TileShape.linearIndex [3] j<3;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt
  · intro k;exact k.elim0

private theorem input_cells : (IO.FP.io Ext 3).InputCells vals initial := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  rcases j with ⟨i,⟨⟩⟩
  change Cell.mk .real (Ext.fin ((TileShape.linearIndex [3] (i,()):Nat):ℝ))=Cell.mk .real (Ext.fin (i.val:ℝ))
  simp [TileShape.linearIndex,TileShape.product]

private theorem loaded (i : Fin 3) : back.fp32Load (.fin (i.val:ℝ)) = xs i := by
  rw [Single.back_load]
  fin_cases i
  · simpa [xs] using Single.nearestIn_zero Single.f24
  · simpa [xs] using Single.one24
  · have h := Single.near24 2 0 (by norm_num) (by norm_num) (by norm_num) 2 (by norm_num)
    simpa [xs] using h

private theorem max_fin (a b : ℝ) (h : a < b) : back.binary (some .fp32) .real .max (.fin a) (.fin b) = .fin b := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,binaryExact,Ext.maxNum,Ext.lt,h]
private theorem max_neg (a : ℝ) : back.binary (some .fp32) .real .max .negInf (.fin a) = .fin a := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,binaryExact,Ext.maxNum,Ext.lt]
private theorem exp_neg_inf : back.unary (some .fp32) .libdeviceExp .negInf = .fin 0 := rfl
private theorem sub_neg (a : ℝ) : back.binary (some .fp32) .real .sub .negInf (.fin a) = .negInf := rfl

private theorem step0 :
    update M (.fin 0) (.negInf,.fin 0) = (.fin 0,.fin 1) := by
  simp only [update,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,Option.getD_none,Option.some.injEq, max_neg, sub_neg, exp_neg_inf,
    Single.back_mul,Single.back_sub,add_neg_cancel,exp0_exact,Single.back_add,mul_zero,zero_add]
private theorem step1 :
    update M (.fin 1) (.fin 0,.fin 1) = (.fin 1,.fin (e1+1)) := by
  simp only [update,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,Option.getD_none]
  rw [max_fin _ _ (by norm_num)]
  rw [Single.back_sub,Single.back_sub]
  norm_num only [zero_add,add_neg_cancel]
  rw [exp_neg_one_nearest,exp0_exact,Single.back_mul,mul_one,Single.back_add]
private theorem step2 :
    update M (.fin 2) (.fin 1,.fin (e1+1)) = (.fin 2,.fin (e1*(e1+1)+1)) := by
  simp only [update,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,Option.getD_none]
  rw [max_fin _ _ (by norm_num)]
  rw [Single.back_sub,Single.back_sub]
  norm_num only [add_neg_cancel]
  rw [exp_neg_one_nearest,exp0_exact,Single.back_mul,Single.back_add]

private theorem recurrence_value : recurrence M xs 3 = (.fin 2,.fin (e1*(e1+1)+1)) := by
  have h0 : recurrence M xs 0 = (.negInf,.fin 0) := by
    change (back.negInf,back.literal (some .fp32) .real 0)=_
    rw [Single.back_literal]; rfl
  have h1 : recurrence M xs 1 = (.fin 0,.fin 1) := by
    rw [recurrence,dif_pos (by decide),h0]; simpa [xs] using step0
  have h2 : recurrence M xs 2 = (.fin 1,.fin (e1+1)) := by
    rw [recurrence,dif_pos (by decide),h1]; simpa [xs] using step1
  rw [recurrence,dif_pos (by decide),h2];simpa [xs] using step2

private theorem batch_max : maximum M xs = .fin 2 := by
  change pickFold Ext.maxNum .negInf ((List.finRange 3).map xs)=_
  simp [List.finRange_succ,List.finRange_zero,pickFold,xs,Ext.maxNum,Ext.lt]

private theorem shifted_vals : shifted M xs = fun i => .fin (if i.val=0 then e2 else if i.val=1 then e1 else 1) := by
  funext i
  unfold shifted
  rw [batch_max]
  change back.unary (some .fp32) .libdeviceExp (back.binary (some .fp32) .real .sub (xs i) (.fin 2))=_
  fin_cases i <;> simp only [xs,Fin.val_mk,id_eq,Fin.val_zero,Fin.val_one,Fin.reduceFinMk, Nat.cast_zero,Nat.cast_one,
    Single.back_sub]
  · simpa using exp_neg_two_nearest
  · norm_num only [show (1:ℝ)+(-2)= -1 by norm_num]
    simpa using exp_neg_one_nearest
  · simpa using exp0_exact

private theorem batch_sum : rowSum M (shifted M xs) = .fin (e2+(e1+1)) := by
  rw [shifted_vals]
  simp only [rowSum,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,back,FP.ScalarReduction.algebra,
    plans,FP.Equational.ReductionPlan.withSeed,TileShape.axisDim,FP.Equational.ReductionTree.ofList,
    List.finRange_succ,List.finRange_zero,List.map_nil,List.map_cons,List.foldr_cons,List.foldr_nil,
    FP.ScalarReduction.value,FP.ScalarReduction.inputs,Single.zero_fin,Single.add_fin]
  norm_num

private theorem online_value :
    normalizedValue M (xs 2) (recurrence M xs 3).1 (recurrence M xs 3).2 =
      .fin (1/(e1*(e1+1)+1)) := by
  rw [recurrence_value]
  change back.binary (some .fp32) .real .div
    (back.unary (some .fp32) .libdeviceExp (back.binary (some .fp32) .real .sub (.fin 2) (.fin 2))) (.fin (e1*(e1+1)+1))=_
  rw [Single.back_sub,add_neg_cancel,exp0_exact,Single.back_div _ _ (by norm_num [e1])]

private theorem batch_value : outputValue M xs 2 = .fin (1/(e2+(e1+1))) := by
  unfold outputValue
  rw [batch_sum,shifted_vals]
  change back.binary (some .fp32) .real .div (.fin 1) (.fin (e2+(e1+1)))=_
  rw [Single.back_div _ _ (by norm_num [e1,e2])]

private theorem actual_left : ∃ t, exec back left (g.on left back |>.initial initial) = some t ∧
    t.mem "y" 2 = Cell.mk .real (.fin (1/(e2+(e1+1)))) := by
  obtain ⟨t,ran,values,_⟩:=batch_run back "x" "y" 3 (by decide) xs (g.on left back |>.initial initial) (fun i=>by simpa [g,LaunchProgram.on,Invocation.initial,bindRegisters,initial] using loaded i)
  refine ⟨t,?_,?_⟩
  · simpa [left,batchSoftmaxKernel,stableSoftmaxKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,numeric,bop,store] using ran
  · have h := values (2:Fin 3)
    change t.mem "y" 2 = Cell.mk .real (outputValue M xs 2) at h
    rwa [batch_value] at h

private theorem actual_right : ∃ t, exec back right (g.on right back |>.initial initial) = some t ∧
    t.mem "y" 2 = Cell.mk .real (.fin (1/(e1*(e1+1)+1))) := by
  obtain ⟨t,ran,values,_⟩:=online_output_run back "x" "y" 3 xs (g.on right back |>.initial initial) (fun i=>by simpa [g,LaunchProgram.on,Invocation.initial,bindRegisters,initial] using loaded i)
  refine ⟨t,?_,?_⟩
  · simpa [right,onlineSoftmaxKernel,FP.Structural.exec,run,loop,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,numeric,bop,store,Option.bind] using ran
  · have h:=values (2:Fin 3)
    change t.mem "y" 2 = Cell.mk .real (normalizedValue M (xs 2) (recurrence M xs 3).1 (recurrence M xs 3).2) at h
    rwa [online_value] at h

private theorem both_safe :
    TraceSafe back bounds left (g.on left back |>.initial initial) ∧
      TraceSafe back bounds right (g.on right back |>.initial initial) := by
  constructor <;>
    simp [TraceSafe,batchSoftmaxKernel,stableSoftmaxKernel,onlineSoftmaxKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,Safety.loopSafe,loop,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,g,LaunchProgram.on,Invocation.initial,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType,bindRegisters]

theorem strong_counterexample : ((original 3).pair (candidate 3)).Inequivalent := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  let order := [(left,g)]
  have serial : Serialization ((original 3).launches vals) order :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,plans,vals,by change 0 < (3:Nat); decide,input_standard,bounds,initial,
    input_bounds,input_cells,order,serial,?_,a,?_,?_⟩
  · exact ⟨both_safe.1,by intros;trivial⟩
  · change (exec back left (g.on left back |>.initial initial)).bind some=some a
    rw [ar];rfl
  · intro ys hs
    have e : ys=[(right,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hs
    subst ys
    refine ⟨⟨both_safe.2,by intros;trivial⟩,b,?_,(0:Fin 1),(2,()),trivial,?_⟩
    · change (exec back right (g.on right back |>.initial initial)).bind some=some b
      rw [br];rfl
    · change mapCell id (a.mem "y" 2) ≠ mapCell id (b.mem "y" 2)
      rw [ac,bc]
      intro h
      have q := congrArg (fun c : Cell Ext => c.read .real) h
      change Ext.fin (1/(e2+(e1+1))) = Ext.fin (1/(e1*(e1+1)+1)) at q
      have he:=Ext.fin.inj q
      norm_num [e1,e2] at he

theorem inequivalence_proof (R : Rules) : ¬ (original 3 ≡[R] candidate 3) := by
  intro claim
  exact RoundedKernelPair.refutes R strong_counterexample claim

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
