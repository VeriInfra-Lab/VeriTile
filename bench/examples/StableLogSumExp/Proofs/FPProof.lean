import bench.examples.StableLogSumExp.Proofs.FPProblem
import bench.examples.StableLogSumExp.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun
import VeriTile.Meta.Disprove
import bench.examples.StableLogSumExp.Proofs.RoundedValues
import VeriTile.Triton.Float.Rounded.SingleExponential
namespace VeriTile.Bench.Examples.StableLogSumExp.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open StableLogSumExpFPExecution SoftmaxStableFPExecution
open RoundedExt.Single
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def xval (i : Nat) : ℝ := if i=0 then lseA else lseB
private def xs (i : Fin 2) : Ext := .fin (xval i.val)
private def vals : (IO.FP.io Ext 2 0).Inputs := fun k j => by
  have eq : k=(0:Fin 1) := Fin.eq_zero k
  subst k
  exact Ext.fin (xval j.1.val)
private def bounds (r : RegionName) : Nat := if r="x" then 2 else if r="y" then 1 else 0
private def initial : State Ext :=
  {mem:=fun _ i=>.mk .real (.fin (xval i)),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
/-- The memory of `initial`, as program 0 finds it. -/
private def start : State Ext := {initial with pids := axis0 0}
private abbrev left := direct_log_sum_expKernel "x" "y" 2
private abbrev right := guarded_log_sum_expKernel "x" "y" 2
private abbrev E := FP.Scheduled.fp32.algebra back plans.sums

private theorem input_standard : StandardInputs (IO.FP.io Ext 2 0) vals := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  change TileIndex [2] at j
  refine ⟨xval j.1.val,rfl,?_⟩
  unfold xval
  split_ifs <;> norm_num [lseA,lseB,standardBound]

private theorem input_bounds : (IO.FP.io Ext 2 0).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt j
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt (base := 1) j
  · intro k;exact k.elim0
private theorem input_cells : (IO.FP.io Ext 2 0).InputCells vals initial := by
  intro k j a;change Fin 1 at k;have e:=Fin.eq_zero k;subst k
  rcases j with ⟨i,⟨⟩⟩
  change Cell.mk .real (Ext.fin (xval (0 * 2 + TileShape.linearIndex [2] (i,()))))=Cell.mk .real (Ext.fin (xval i.val))
  simp [TileShape.linearIndex,TileShape.product]

private theorem loadA : back.fp32Load (.fin lseA)=.fin lseA := by
  rw [back_load]
  exact near24 (-183) (-8) (by norm_num) (by norm_num) (by norm_num) lseA (by norm_num [lseA])
private theorem loadB : back.fp32Load (.fin lseB)=.fin lseB := by
  rw [back_load]
  exact near24 (-172) (-8) (by norm_num) (by norm_num) (by norm_num) lseB (by norm_num [lseB])
private theorem loaded (i : Fin 2) : back.fp32Load (.fin (xval i.val))=xs i := by
  unfold xs xval
  split_ifs <;> first | exact loadA | exact loadB

private theorem direct_exp : exponentials back xs = fun i=>.fin (if i.val=0 then lseEA else lseEB) := by
  funext i
  unfold exponentials xs xval
  split_ifs <;> first | exact exp_lseA | exact exp_lseB
private theorem center_val : maximum E xs = .fin lseB := by
  change pickFold Ext.maxNum .negInf ((List.finRange 2).map xs) = _
  simp [List.finRange_succ,List.finRange_zero,pickFold,xs,xval,Ext.maxNum,Ext.lt,lseA,lseB]
  norm_num

private theorem shift_exp : shifted E xs = fun i=>.fin (if i.val=0 then lseShift else 1) := by
  funext i
  unfold shifted
  rw [center_val]
  change back.unary (some .fp32) .libdeviceExp (back.binary (some .fp32) .real .sub (xs i) (.fin lseB))=_
  unfold xs xval
  split_ifs
  · rw [back_sub]
    exact exp_lseShift
  · rw [back_sub,add_neg_cancel,exp0_exact]

private theorem sum_two (a b : ℝ) : rowSum back (fun i : Fin 2=>.fin (if i.val=0 then a else b))=.fin (a+b) := by
  simp only [rowSum,back,FP.ScalarReduction.algebra,plans,FP.Equational.ReductionPlan.withSeed,TileShape.axisDim,
    FP.Equational.ReductionTree.ofList,List.finRange_succ,List.finRange_zero,List.map_nil,List.map_cons,
    List.foldr_cons,List.foldr_nil,FP.ScalarReduction.value,FP.ScalarReduction.inputs,Single.zero_fin,Single.add_fin]
  norm_num

private theorem sum_two_E (a b : ℝ) : rowSum E (fun i : Fin 2=>.fin (if i.val=0 then a else b))=.fin (a+b) := by
  have same : rowSum E (fun i : Fin 2=>.fin (if i.val=0 then a else b)) =
      rowSum back (fun i : Fin 2=>.fin (if i.val=0 then a else b)) := by
    simp [rowSum,FP.Scheduled.Profile.algebra,FP.Scheduled.fp32,FP.ScalarReduction.algebra,
      Algebra.withDefaultPrecision,resolvePrecision,back,plans,FP.Equational.ReductionPlan.withSeed,
      TileShape.axisDim,FP.Equational.ReductionTree.ofList,List.finRange_succ,List.finRange_zero,
      FP.ScalarReduction.value,FP.ScalarReduction.inputs,FP.ScalarArithmetic.add,FP.ScalarArithmetic.zero]
  rw [same,sum_two]

private theorem direct_value : directValue back xs = .fin (155/(2:ℝ)^23) := by
  unfold directValue
  rw [direct_exp,sum_two]
  change back.cast none .real .bf16 (back.unary (some .fp32) .log (.fin lseDirect))=_
  rw [log_lseDirect,store_lseDirect]

private theorem guarded_value : candidateValue back plans.sums Ext.lt Ext.le xs = .fin (156/(2:ℝ)^23) := by
  unfold candidateValue
  change back.cast (some .fp32) .real .bf16 (FP.LogSumExpCandidate.finish back Ext.lt Ext.le (rowSum E (shifted E xs)) (maximum E xs))=_
  rw [shift_exp,sum_two_E,center_val]
  have p : back.binary (some .fp32) .real .mul (.fin (lseShift+1)) (back.unary (some .fp32) .libdeviceExp (.fin lseB))=.fin lseProduct := by
    rw [exp_lseB,back_mul];rfl
  unfold FP.LogSumExpCandidate.finish
  dsimp only
  rw [p,back_literal,back_literal]
  have h : (Ext.le (.fin (1/2)) (.fin lseProduct) && Ext.le (.fin lseProduct) (.fin 2)) = Bool.true := by
    norm_num [Ext.le,Ext.lt,Ext.eq,lseProduct,lseShift,lseEB]
  simp only [h,ite_true]
  rw [log_lseProduct]
  have eq (a : Ext) : back.cast (some .fp32) .real .bf16 a = back.cast none .real .bf16 a := by
    cases a <;> simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  rw [eq,store_lseProduct]

private theorem compare_lt : back.compareLt none .real = back.compareLt (some .fp32) .real := rfl
private theorem compare_le : back.compareLe none .real = back.compareLe (some .fp32) .real := rfl
private theorem abs_op (a : Ext) : back.unary none (.abs .real) a = back.unary (some .fp32) (.abs .real) a := by cases a <;> rfl
private theorem literal_eq (z : ℤ) (hz : |z|≤2^24) : back.literal none .real z=back.literal (some .fp32) .real z := by
  rw [back_literal]
  simp [back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  have h:=near24 z 0 hz (by norm_num) (by
    have h' : |z| < (2:ℤ)^128 := lt_of_le_of_lt hz (by norm_num)
    norm_num
    exact_mod_cast h') z (by norm_num)
  exact h
private theorem lit_half : back.literal none .real 0.5 = back.literal (some .fp32) .real 0.5 := by
  rw [back_literal]
  simp [back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  exact near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) 0.5 (by norm_num)
private theorem lit_two : back.literal none .real 2.0 = back.literal (some .fp32) .real 2.0 := by
  convert literal_eq 2 (by norm_num) using 2 <;> norm_num
private theorem lit_eighty : back.literal none .real 80.0 = back.literal (some .fp32) .real 80.0 := by
  convert literal_eq 80 (by norm_num) using 2 <;> norm_num

private theorem cast_eq (a : Ext) : back.cast none .real .bf16 a = back.cast (some .fp32) .real .bf16 a := by
  cases a <;> simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]

private theorem reduce_value {n : Nat} (x : Fin n→Ext) (tree : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf N plans) x (FP.ScalarArithmetic.zero (algebraOf N plans)) tree =
    FP.ScalarReduction.value back x (FP.ScalarArithmetic.zero back) tree := by
  induction tree with
  | input i => rfl
  | zero => rfl
  | add a b ha hb =>
    simp only [FP.ScalarReduction.value,ha,hb]
    rfl

private theorem reduce_eq {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (x : Values Ext .real shape) (i : TileIndex (TileShape.reduceShape shape ax keep)) :
    back.reduceSum (some .fp32) ax keep x i =
      FP.ScalarReduction.value back (FP.ScalarReduction.inputs shape ax keep x i)
        (FP.ScalarArithmetic.zero back) (plans.sums (some .fp32) shape ax keep i).tree :=
  reduce_value _ _

private theorem actual_left : ∃ t, exec back left start = some t ∧
    t.mem "y" 0 = Cell.mk .bf16 (.fin (155/(2:ℝ)^23)) := by
  obtain ⟨t,ran,h,_⟩:=direct_run (hBlock := ⟨1, rfl⟩) (hBlock' := by decide) back "x" "y" 2 xs start
    (fun i=>by simpa [start,initial,axis0] using loaded i)
  refine ⟨t,ran,?_⟩
  change t.mem "y" 0=Cell.mk .bf16 (directValue back xs) at h
  rwa [direct_value] at h
private theorem actual_right : ∃ t, exec back right start = some t ∧
    t.mem "y" 0 = Cell.mk .bf16 (.fin (156/(2:ℝ)^23)) := by
  obtain ⟨t,ran,h,_⟩:=candidate_run (hBlock := ⟨1, rfl⟩) (hBlock' := by decide) back plans.sums Ext.lt Ext.le rfl rfl "x" "y" 2 (by decide) xs
    start (fun i=>by simpa [start,initial,axis0] using loaded i)
  refine ⟨t,?_,?_⟩
  · simpa [right,guarded_log_sum_expKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,numeric,numericLt,numericLe,bop,store,toFloat,ofFloat,TileShape.axisDim,TileShape.eraseAxis,
      FP.Scheduled.Profile.algebra,FP.Scheduled.fp32,FP.ScalarReduction.algebra,Algebra.withDefaultPrecision,
      resolvePrecision,Option.getD,compare_lt,compare_le,abs_op,lit_half,lit_two,lit_eighty,cast_eq,reduce_eq] using! ran
  · change t.mem "y" 0=Cell.mk .bf16 (candidateValue back plans.sums Ext.lt Ext.le xs) at h
    rwa [guarded_value] at h

private theorem both_safe :
    TraceSafe back bounds left start ∧
      TraceSafe back bounds right start := by
  constructor <;>
    simp [TraceSafe,direct_log_sum_expKernel,guarded_log_sum_expKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,numericLt,numericLe,bop,TileShape.axisDim,TileShape.eraseAxis,start,axis0,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType,
      back,FP.ScalarReduction.algebra,algebraOf]

private theorem cmp_lt (p : Option ComputeDType) (d : FloatDType) :
    (back.withInt .strict).compareLt p d = some Ext.lt := rfl
private theorem cmp_le (p : Option ComputeDType) (d : FloatDType) :
    (back.withInt .strict).compareLe p d = some Ext.le := rfl

private theorem no_overflow : NoOverflow back left start ∧ NoOverflow back right start := by
  have pid : start.pids 0 = 0 := rfl
  have pow : (2).isPowerOfTwo := ⟨1, rfl⟩
  constructor <;>
    structural_no_overflow [direct_log_sum_expKernel, guarded_log_sum_expKernel, pid, pow, cmp_lt, cmp_le]

/-- The original is launched as Triton launches it. -/
private theorem standard : StandardLaunch (IO.FP.io Ext 2 0) vals [KernelLaunch.at left 0] := by
  refine ⟨fun l hl => ?_, fun k j => ?_, fun k j => ?_, fun k => k.elim0⟩
  · rw [List.mem_singleton.mp hl]
    have pow : (2).isPowerOfTwo := ⟨1, rfl⟩
    constructor <;> simp [KernelLaunch.at, direct_log_sum_expKernel, guarded_log_sum_expKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, NumericDType.sub, pow]
  · change Fin 1 at k; fin_cases k; exact (flat_lt j).trans_le (by norm_num)
  · change Fin 1 at k; fin_cases k; exact (flat_lt (base := 1) j).trans_le (by norm_num)

theorem strong_counterexample (M : TritonConfig) :
    ((original 2).pair (candidate 2) 0).Inequivalent M := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  refine inequivalent_of_kernels M 0 rfl rfl nearestExactSingle nearestExactSingle_admitsTable plans vals
    (by change 0 < (2:Nat); decide) input_standard standard bounds start input_bounds input_cells rfl
    ⟨no_overflow.1,no_overflow.2,both_safe.1,both_safe.2,a,b,ar,br,(0:Fin 1),(0,()),trivial,?_⟩
  change mapCell id (a.mem "y" 0) ≠ mapCell id (b.mem "y" 0)
  rw [ac,bc]
  intro h
  have q := congrArg (fun c : Cell Ext => c.read .bf16) h
  change Ext.fin (155/(2:ℝ)^23) = Ext.fin (156/(2:ℝ)^23) at q
  have he:=Ext.fin.inj q
  norm_num at he

theorem inequivalence_proof (M : TritonConfig) (R : Rules) :
    ¬ (original 2 ≡[M, R] candidate 2) :=
  refutes M R 0 (strong_counterexample M)

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.StableLogSumExp.RoundedFP
