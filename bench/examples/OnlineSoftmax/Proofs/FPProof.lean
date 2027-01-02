import bench.examples.OnlineSoftmax.Proofs.FPProblem
import bench.examples.OnlineSoftmax.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun
import VeriTile.Meta.Disprove
import bench.examples.OnlineSoftmax.Proofs.RoundedValues
import VeriTile.Triton.Float.Rounded.SingleExponential
namespace VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
open OnlineSoftmaxFPExecution OnlineSoftmaxFPBatch SoftmaxStableFPExecution
open RoundedExt.Single (back plans exp0_exact)
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 18000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

-- Four lanes, the smallest valid block above three; the last two inputs are
-- equal, so only e^-1 and e^-2 are rounded.
private def vals : (IO.FP.io Ext 4 0).Inputs := fun k j => by
  have eq : k=(0:Fin 1) := Fin.eq_zero k
  subst k
  exact .fin ((min j.1.val 2 : Nat):ℝ)

private def bounds (r : RegionName) : Nat := if r="x" ∨ r="y" then 4 else 0
private def initial : State Ext :=
  {mem:=fun _ i=>.mk .real (.fin ((min i 2 : Nat):ℝ)),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
/-- The memory of `initial`, as program 0 finds it. -/
private def start : State Ext := {initial with pids := axis0 0}
private abbrev left := batchSoftmaxKernel "x" "y" 4
private abbrev right := onlineSoftmaxKernel "x" "y" 4
private def xs : Fin 4→Ext := fun i=>.fin ((min i.val 2 : Nat):ℝ)
private abbrev M := sourceEngine back

private theorem input_standard : StandardInputs (IO.FP.io Ext 4 0) vals := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  change TileIndex [4] at j
  refine ⟨min j.1.val 2,by simp [vals],?_⟩
  rw [abs_of_nonneg (by positivity)]
  norm_num [standardBound]

private theorem input_bounds : (IO.FP.io Ext 4 0).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt j
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt j
  · intro k;exact k.elim0

private theorem input_cells : (IO.FP.io Ext 4 0).InputCells vals initial := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  rcases j with ⟨i,⟨⟩⟩
  change Cell.mk .real (Ext.fin ((min (0 * 4 + TileShape.linearIndex [4] (i,())) 2:Nat):ℝ))=
    Cell.mk .real (Ext.fin ((min i.val 2:Nat):ℝ))
  simp [TileShape.linearIndex,TileShape.product]

private theorem loaded (i : Fin 4) : back.fp32Load (.fin ((min i.val 2:Nat):ℝ)) = xs i := by
  rw [Single.back_load]
  fin_cases i
  · simpa [xs] using Single.nearestIn_zero Single.f24
  · simpa [xs] using Single.one24
  · have h := Single.near24 2 0 (by norm_num) (by norm_num) (by norm_num) 2 (by norm_num)
    simpa [xs] using h
  · have h := Single.near24 2 0 (by norm_num) (by norm_num) (by norm_num) 2 (by norm_num)
    simpa [xs] using h

private theorem max_fin (a b : ℝ) (h : a < b) : back.binary (some .fp32) .real .max (.fin a) (.fin b) = .fin b := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,binaryExact,Ext.maxNum,Ext.lt,h]
private theorem max_same (a : ℝ) : back.binary (some .fp32) .real .max (.fin a) (.fin a) = .fin a := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,binaryExact,Ext.maxNum,Ext.lt]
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

private theorem step3 :
    update M (.fin 2) (.fin 2,.fin (e1*(e1+1)+1)) = (.fin 2,.fin (e1*(e1+1)+1+1)) := by
  simp only [update,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,Option.getD_none]
  rw [max_same,Single.back_sub]
  norm_num only [add_neg_cancel]
  rw [exp0_exact,Single.back_mul,one_mul,Single.back_add]

private theorem recurrence_value : recurrence M xs 4 = (.fin 2,.fin (e1*(e1+1)+1+1)) := by
  have h0 : recurrence M xs 0 = (.negInf,.fin 0) := by
    change (back.negInf,back.literal (some .fp32) .real 0)=_
    rw [Single.back_literal]; rfl
  have h1 : recurrence M xs 1 = (.fin 0,.fin 1) := by
    rw [recurrence,dite_eq_left (by decide),h0]; simpa [xs] using step0
  have h2 : recurrence M xs 2 = (.fin 1,.fin (e1+1)) := by
    rw [recurrence,dite_eq_left (by decide),h1]; simpa [xs] using step1
  have h3 : recurrence M xs 3 = (.fin 2,.fin (e1*(e1+1)+1)) := by
    rw [recurrence,dite_eq_left (by decide),h2]; simpa [xs] using step2
  rw [recurrence,dite_eq_left (by decide),h3];simpa [xs] using step3

private theorem batch_max : maximum M xs = .fin 2 := by
  change pickFold Ext.maxNum .negInf ((List.finRange 4).map xs)=_
  simp [List.finRange_succ,List.finRange_zero,pickFold,xs,Ext.maxNum,Ext.lt]

private theorem shifted_vals : shifted M xs = fun i => .fin (if i.val=0 then e2 else if i.val=1 then e1 else 1) := by
  funext i
  unfold shifted
  rw [batch_max]
  change back.unary (some .fp32) .libdeviceExp (back.binary (some .fp32) .real .sub (xs i) (.fin 2))=_
  fin_cases i <;> simp only [xs,Fin.val_mk,id_eq,Fin.val_zero,Fin.val_one,Fin.reduceFinMk, Nat.cast_zero,Nat.cast_one,
    Single.back_sub]
  · simpa using exp_neg_two_nearest
  · convert exp_neg_one_nearest using 3 <;> norm_num
  · simpa using exp0_exact
  · simpa using exp0_exact

private theorem batch_sum : rowSum M (shifted M xs) = .fin (e2+e1+2) := by
  rw [shifted_vals]
  simp only [rowSum,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,back,FP.ScalarReduction.algebra,
    plans,FP.Equational.ReductionPlan.withSeed,TileShape.axisDim,FP.Equational.ReductionTree.ofList,
    List.finRange_succ,List.finRange_zero,List.map_nil,List.map_cons,List.foldr_cons,List.foldr_nil,
    FP.ScalarReduction.value,FP.ScalarReduction.inputs,Single.zero_fin,Single.add_fin]
  norm_num
  ring

private theorem online_value :
    normalizedValue M (xs 2) (recurrence M xs 4).1 (recurrence M xs 4).2 =
      .fin (1/(e1*(e1+1)+1+1)) := by
  rw [recurrence_value]
  change back.binary (some .fp32) .real .div
    (back.unary (some .fp32) .libdeviceExp (back.binary (some .fp32) .real .sub (.fin 2) (.fin 2))) (.fin (e1*(e1+1)+1+1))=_
  rw [Single.back_sub,add_neg_cancel,exp0_exact,Single.back_div _ _ (by norm_num [e1])]

private theorem batch_value : outputValue M xs 2 = .fin (1/(e2+e1+2)) := by
  unfold outputValue
  rw [batch_sum,shifted_vals]
  change back.binary (some .fp32) .real .div (.fin 1) (.fin (e2+e1+2))=_
  rw [Single.back_div _ _ (by norm_num [e1,e2])]

private theorem actual_left : ∃ t, exec back left start = some t ∧
    t.mem "y" 2 = Cell.mk .real (.fin (1/(e2+e1+2))) := by
  obtain ⟨t,ran,values,_⟩:=batch_run back "x" "y" 4 ⟨2, rfl⟩ (by decide) (by decide) xs start (fun i=>by simpa [start,initial,axis0] using loaded i)
  refine ⟨t,?_,?_⟩
  · simpa [left,batchSoftmaxKernel,stableSoftmaxKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,numeric,bop,store] using ran
  · have h := values (2:Fin 4)
    change t.mem "y" 2 = Cell.mk .real (outputValue M xs 2) at h
    rwa [batch_value] at h

private theorem actual_right : ∃ t, exec back right start = some t ∧
    t.mem "y" 2 = Cell.mk .real (.fin (1/(e1*(e1+1)+1+1))) := by
  obtain ⟨t,ran,values,_⟩:=online_output_run back "x" "y" 4 ⟨2, rfl⟩ (by decide) xs start (fun i=>by simpa [start,initial,axis0] using loaded i)
  refine ⟨t,?_,?_⟩
  · simpa [right,onlineSoftmaxKernel,FP.Structural.exec,run,loop,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,numeric,bop,store,floatMaximum,Option.bind] using ran
  · have h:=values (2:Fin 4)
    change t.mem "y" 2 = Cell.mk .real (normalizedValue M (xs 2) (recurrence M xs 4).1 (recurrence M xs 4).2) at h
    rwa [online_value] at h

private theorem both_safe :
    TraceSafe back bounds left start ∧
      TraceSafe back bounds right start := by
  constructor <;>
    simp [TraceSafe,batchSoftmaxKernel,stableSoftmaxKernel,onlineSoftmaxKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,Safety.loopSafe,loop,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,bop,TileShape.axisDim,TileShape.eraseAxis,start,axis0,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType]

private theorem no_overflow : NoOverflow back left start ∧ NoOverflow back right start := by
  have pid : start.pids 0 = 0 := rfl
  have pow : (4).isPowerOfTwo := ⟨2, rfl⟩
  constructor <;>
    structural_no_overflow [batchSoftmaxKernel, stableSoftmaxKernel, onlineSoftmaxKernel, pid, pow, loop]

/-- The original is launched as Triton launches it. -/
private theorem standard : StandardLaunch (IO.FP.io Ext 4 0) vals [KernelLaunch.at left 0] := by
  refine ⟨fun l hl => ?_, fun k j => ?_, fun k j => ?_, fun k => k.elim0⟩
  · rw [List.mem_singleton.mp hl]
    have pow : (4).isPowerOfTwo := ⟨2, rfl⟩
    constructor <;> simp [KernelLaunch.at, batchSoftmaxKernel, stableSoftmaxKernel, onlineSoftmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, NumericDType.sub, pow]
  · change Fin 1 at k; fin_cases k; exact (flat_lt j).trans_le (by norm_num)
  · change Fin 1 at k; fin_cases k; exact (flat_lt (base := 4) j).trans_le (by norm_num)

theorem strong_counterexample (M : TritonConfig) :
    ((original 4).pair (candidate 4) 0).Inequivalent M := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  refine inequivalent_of_kernels M 0 rfl rfl nearestExactSingle nearestExactSingle_admitsTable plans vals
    (by change 0 < (4:Nat); decide) input_standard standard bounds start input_bounds input_cells rfl
    ⟨no_overflow.1,no_overflow.2,both_safe.1,both_safe.2,a,b,ar,br,(0:Fin 1),(2,()),trivial,?_⟩
  change mapCell id (a.mem "y" 2) ≠ mapCell id (b.mem "y" 2)
  rw [ac,bc]
  intro h
  have q := congrArg (fun c : Cell Ext => c.read .real) h
  change Ext.fin (1/(e2+e1+2)) = Ext.fin (1/(e1*(e1+1)+1+1)) at q
  have he:=Ext.fin.inj q
  norm_num [e1,e2] at he

theorem inequivalence_proof (M : TritonConfig) (R : Rules) :
    ¬ (original 4 ≡[M, R] candidate 4) :=
  refutes M R 0 (strong_counterexample M)

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
