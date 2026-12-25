import bench.examples.LogExp.Proofs.FPProblem
import bench.examples.LogExp.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun
import bench.examples.LogExp.Proofs.RoundedValues
import VeriTile.Meta.Disprove

namespace VeriTile.Bench.Examples.LogExp.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.LogExp
open VeriTile.Bench.Examples.LogExp.FPEquiv
open RoundedExt.Single (back plans)
open Numbers
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private def vals : (IO.FP.io Ext 1 0).Inputs := fun k _ => by
  have eq : k = (0 : Fin 1) := Fin.eq_zero k
  subst k
  exact Ext.fin 1
private def bounds (r : RegionName) : Nat := if r="x" ∨ r="y" then 1 else 0
private def initial : State Ext :=
  {mem:=fun _ _=>.mk .real (.fin 1),regs:=fun _ _ _=>none,pids:=fun _=>0,
    numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
/-- The memory of `initial`, as program 0 finds it. -/
private def start : State Ext := {initial with pids := axis0 0}
private abbrev left := log_expKernel "x" "y" 1
private abbrev right := log_exp_guardedKernel "x" "y" 1

private theorem input_standard : StandardInputs (IO.FP.io Ext 1 0) vals := by
  intro k j a;change Fin 1 at k;fin_cases k
  exact ⟨1,rfl,by norm_num [standardBound]⟩

private theorem input_bounds : (IO.FP.io Ext 1 0).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["x","y"]:List RegionName) at h
    simp [bounds,show r≠"x" from fun e=>h (by simp [e]),show r≠"y" from fun e=>h (by simp [e])]
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt j
  · intro k j a;change Fin 1 at k;fin_cases k;exact flat_lt j
  · intro k;exact k.elim0

private theorem input_cells : (IO.FP.io Ext 1 0).InputCells vals initial := by
  intro k j a;change Fin 1 at k;fin_cases k;rfl

private theorem load_one : back.fp32Load (.fin 1) = .fin 1 := Single.back_load 1 |>.trans Single.one24
private theorem left_value : output back (FP.LogExp.referenceValue .libdevice back (.fin 1)) = .fin (1-1/(2:ℝ)^24) := by
  change back.cast (some .fp32) .real .real (back.unary (some .fp32) .libdeviceLog (back.unary (some .fp32) .libdeviceExp (.fin 1))) = _
  rw [log_exp1_nearest,Single.back_widen]

private theorem right_value : output back (FP.LogExp.value .libdevice back Ext.lt Ext.le (.fin 1)) = .fin 1 := by
  simp [FP.LogExp.value,FP.LogExp.referenceValue,FP.LogExp.Backend.logOp,output,Single.back_literal,
    Single.back_widen,back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Ext.abs,Ext.lt,Ext.le,Ext.eq,
    nearestExactSingle,exactSingle,arith,format,nearest,kindFormat]
  all_goals norm_num

private theorem actual_left : ∃ t, exec back left start = some t ∧
    t.mem "y" 0 = Cell.mk .real (.fin (1 - 1/(2:ℝ)^24)) := by
  obtain ⟨t,ran,values,_⟩ := original_run back "x" "y" 1 ⟨0, rfl⟩ (by decide) start (fun _=>.fin 1) (fun _=>rfl)
  refine ⟨t,?_,?_⟩
  · -- Source operations have explicit fp32 tags.
    simpa [left,log_expKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,engine,Algebra.withDefaultPrecision,resolvePrecision,numeric,bop,store,toFloat,ofFloat] using ran
  · have e:=values (0:Fin 1)
    change t.mem "y" 0 = Cell.mk .real (output back (FP.LogExp.referenceValue .libdevice back (loaded back (.fin 1)))) at e
    rw [loaded,load_one,left_value] at e
    exact e

private theorem actual_right : ∃ t, exec back right start = some t ∧
    t.mem "y" 0 = Cell.mk .real (.fin 1) := by
  obtain ⟨t,ran,values,_⟩:=optimized_run back Ext.lt Ext.le rfl rfl "x" "y" 1 ⟨0, rfl⟩ (by decide) start (fun _=>.fin 1) (fun _=>rfl)
  refine ⟨t,?_,?_⟩
  · have lt : back.compareLt none .real = back.compareLt (some .fp32) .real := rfl
    have le : back.compareLe none .real = back.compareLe (some .fp32) .real := rfl
    have ab (a : Ext) : back.unary none (.abs .real) a = back.unary (some .fp32) (.abs .real) a := by cases a <;> rfl
    have ha : back.literal none .real 0.5 = back.literal (some .fp32) .real 0.5 := by
      rw [Single.back_literal]
      simp [back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
      change nearestIn Single.f24 0.5 = .fin 0.5
      exact Single.near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) 0.5 (by norm_num)
    have hb : back.literal none .real 80.0 = back.literal (some .fp32) .real 80.0 := by
      rw [Single.back_literal]
      simp [back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
      change nearestIn Single.f24 80.0 = .fin 80.0
      exact Single.near24 80 0 (by norm_num) (by norm_num) (by norm_num) 80.0 (by norm_num)
    simpa [right,log_exp_guardedKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      ComputeDType.eraseDType,engine,Algebra.withDefaultPrecision,resolvePrecision,numeric,numericLt,numericLe,bop,store,toFloat,ofFloat,lt,le,ab,ha,hb] using ran
  · have e:=values (0:Fin 1)
    change t.mem "y" 0 = Cell.mk .real (output back (FP.LogExp.value .libdevice back Ext.lt Ext.le (loaded back (.fin 1)))) at e
    rw [loaded,load_one,right_value] at e
    exact e

private theorem both_safe :
    TraceSafe back bounds left start ∧
      TraceSafe back bounds right start := by
  constructor <;>
    simp [TraceSafe,log_expKernel,log_exp_guardedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      numeric,numericLt,numericLe,bop,TileShape.axisDim,TileShape.eraseAxis,start,axis0,
      initial,bounds,State.setReg,store,Region.cast,ComputeDType.eraseDType,
      back,FP.ScalarReduction.algebra,algebraOf]
  all_goals rfl

private theorem cmp_lt (p : Option ComputeDType) (d : FloatDType) :
    (back.withInt .strict).compareLt p d = some Ext.lt := rfl
private theorem cmp_le (p : Option ComputeDType) (d : FloatDType) :
    (back.withInt .strict).compareLe p d = some Ext.le := rfl

private theorem no_overflow : NoOverflow back left start ∧ NoOverflow back right start := by
  have pid : start.pids 0 = 0 := rfl
  have pow : (1).isPowerOfTwo := ⟨0, rfl⟩
  constructor <;>
    structural_no_overflow [log_expKernel, log_exp_guardedKernel, pid, pow, cmp_lt, cmp_le]

/-- The original is launched as Triton launches it. -/
private theorem standard : StandardLaunch (IO.FP.io Ext 1 0) vals [KernelLaunch.at left 0] := by
  refine ⟨fun l hl => ?_, fun k j => ?_, fun k j => ?_, fun k => k.elim0⟩
  · rw [List.mem_singleton.mp hl]
    have pow : (1).isPowerOfTwo := ⟨0, rfl⟩
    constructor <;> simp [KernelLaunch.at, log_expKernel, log_exp_guardedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, NumericDType.sub, pow]
  · change Fin 1 at k; fin_cases k; exact (flat_lt j).trans_le (by norm_num)
  · change Fin 1 at k; fin_cases k; exact (flat_lt (base := 1) j).trans_le (by norm_num)

theorem strong_counterexample (M : TritonConfig) :
    ((original 1).pair (candidate 1) 0).Inequivalent M := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  refine inequivalent_of_kernels M 0 rfl rfl nearestExactSingle nearestExactSingle_admitsTable plans vals
    (trivial) input_standard standard bounds start input_bounds input_cells rfl
    ⟨no_overflow.1,no_overflow.2,both_safe.1,both_safe.2,a,b,ar,br,(0:Fin 1),(0,()),trivial,?_⟩
  change mapCell id (a.mem "y" 0) ≠ mapCell id (b.mem "y" 0)
  rw [ac,bc]
  intro h
  have q := congrArg (fun c : Cell Ext => c.read .real) h
  change Ext.fin (1-1/(2:ℝ)^24) = Ext.fin 1 at q
  have h := Ext.fin.inj q
  norm_num at h

theorem inequivalence_proof (M : TritonConfig) (R : Rules) :
    ¬ (original 1 ≡[M, R] candidate 1) :=
  refutes M R 0 (strong_counterexample M)

#axiomsClean strong_counterexample
#axiomsClean inequivalence_proof
end
end VeriTile.Bench.Examples.LogExp.RoundedFP
