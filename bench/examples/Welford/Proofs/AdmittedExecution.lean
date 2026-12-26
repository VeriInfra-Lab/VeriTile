import bench.examples.Welford.Proofs.FP
import VeriTile.Triton.Float.Rounded.AdmittedWelfordStats
import VeriTile.Triton.Float.Rounded.WelfordTrace

/-! Complete execution and memory preservation of the actual bounded-count
sources under every rounding admitting the full table. -/
namespace VeriTile.Bench.Examples.Welford.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open WelfordFPExecution
open RoundedExt.Admitted
open TiledReduction.WelfordRec
open VeriTile.Bench.Examples.Welford.Kernels
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private abbrev base (r : Rounding) (plans : Plans) := retainUntypedCast (back r plans)

private theorem statistics_agree (r : Rounding) (ok : AdmitsTable r) (plans : Plans) {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) :
    let M := sourceEngine (base r plans)
    let xs := fun i => Ext.fin (x i)
    (recurrence M xs n).1 = twopassMean M xs ∧
      M.binary none .real .div (recurrence M xs n).2 (M.fromNat none n) = twopassVariance M xs := by
  dsimp only
  let f : Nat → Ext := fun i => if h : i < n then .fin (x ⟨i,h⟩) else .fin 0
  have hf : ∀ i : Fin n, f i.val = .fin (x i) := fun i => by simp [f, i.isLt]
  have eq : (fun i : Fin n => Ext.fin (x i)) = FP.WelfordInduction.rowPrefix f n := by
    funext i
    exact (hf i).symm
  have state := fp32_recurrence_prefix (base r plans) f n n le_rfl
  rw [← eq] at state
  change recurrence (sourceEngine (base r plans)) (fun i : Fin n => Ext.fin (x i)) n = _ at state
  rw [state, state_retained, welford_statistics_exact r ok plans x hn f hf]
  have batch := two_pass_statistics_exact r ok plans x hn
  change twopassMean (sourceEngine (base r plans)) (fun i => Ext.fin (x i)) = .fin (twoPassMean x) ∧
    twopassVariance (sourceEngine (base r plans)) (fun i => Ext.fin (x i)) = .fin (twoPassS x / n) at batch
  rw [batch.1, batch.2]
  refine ⟨rfl, ?_⟩
  change (back r plans).binary (some .fp32) .real .div _ ((back r plans).fromNat (some .fp32) n) = _
  have nz : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [nat_exact r ok plans, div_exact r ok plans _ _ nz]

private theorem output_profile (r : Rounding) (_ok : AdmitsTable r) (plans : Plans) (m v : RegionName) (n : Nat) (s : State Ext) :
    run (back r plans) (outputCode m v n) s = run (sourceEngine (base r plans)) (outputCode m v n) s := by
  simp [outputCode,onlineWelfordKernel,ComputeKernel.surfaceBody,List.drop,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,numeric,store,Region.cast,sourceEngine,base,retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision]

private theorem two_pass_profile (r : Rounding) (_ok : AdmitsTable r) (plans : Plans) (x m v : RegionName) (n stride : Nat) (s : State Ext) :
    exec (back r plans) (twopassWelfordKernel x m v n stride) s =
      exec (sourceEngine (base r plans)) (twopassWelfordKernel x m v n stride) s := by
  simp [twopassWelfordKernel,FP.Structural.exec,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,numeric,store,Region.cast,sourceEngine,base,retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision]

private theorem online_profile (r : Rounding) (ok : AdmitsTable r) (plans : Plans) (m v : RegionName) (n stride : Nat) (s : State Ext) :
    exec (back r plans) (onlineWelfordKernel "x" m v n stride) s =
      exec (sourceEngine (base r plans)) (onlineWelfordKernel "x" m v n stride) s := by
  unfold FP.Structural.exec
  congr 1
  rw [kernel_body]
  have mid (t : State Ext) :
      run (back r plans) [.forLoop "i" n (body "x" stride)] t =
        run (sourceEngine (base r plans)) [.forLoop "i" n (body "x" stride)] t := by
    simp only [run,step,Option.bind_eq_bind]
    have same : ∀ u, run (back r plans) (body "x" stride) u = run (sourceEngine (base r plans)) (body "x" stride) u := body_profile r plans stride
    have eq := Single.loop_agree same "i" 0 n t
    simpa using congrArg (fun a => a.bind some) eq
  have initial : ∀ t, run (back r plans) initialCode t = run (sourceEngine (base r plans)) initialCode t := initial_profile r ok plans
  simp_rw [run_append, initial, mid, output_profile r ok plans]

/-- In the admitted rounded-real execution, both actual kernels run
to completion and agree on every memory cell when the count does not wrap
and the loaded inputs are finite. -/
theorem admitted_outputs (r : Rounding) (ok : AdmitsTable r) (plans : Plans) {n : Nat} (meanReg varReg : RegionName)
    (stride : Nat) (x : Fin n → ℝ) (s : State Ext)
    (hBlock : n.isPowerOfTwo) (hBlock' : n ≤ 1048576) (hn : 0 < n) (hWord : n < 2^64) (distinct : meanReg ≠ varReg)
    (hx : ∀ i : Fin n, (back r plans).fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin (x i)) :
    ∃ a b, exec (back r plans) (twopassWelfordKernel "x" meanReg varReg n stride) s = some a ∧
      exec (back r plans) (onlineWelfordKernel "x" meanReg varReg n stride) s = some b ∧
      a.mem = b.mem ∧
      (∀ rg off, (rg ≠ meanReg ∨ off ≠ 0) → (rg ≠ varReg ∨ off ≠ 0) → a.mem rg off = s.mem rg off) := by
  obtain ⟨a, ha, ham, hav, haf⟩ := twopass_run (hBlock := hBlock) (hBlock' := hBlock') (base r plans) "x" meanReg varReg stride
    (fun i => Ext.fin (x i)) s hWord distinct hx
  obtain ⟨b, hb, hbm, hbv, hbf⟩ := online_run (base r plans) "x" meanReg varReg stride
    (fun i => Ext.fin (x i)) s hWord distinct hx
  have stats := statistics_agree r ok plans x hn
  dsimp only at stats
  unfold meanValue at hbm
  unfold varianceValue at hbv
  change _ = Cell.mk .bf16 ((sourceEngine (base r plans)).cast none .real .bf16
    ((sourceEngine (base r plans)).binary none .real .div (recurrence (sourceEngine (base r plans)) (fun i => Ext.fin (x i)) n).2
      ((sourceEngine (base r plans)).fromNat none n))) at hbv
  rw [stats.1] at hbm
  rw [stats.2] at hbv
  refine ⟨a,b,(two_pass_profile r ok plans "x" meanReg varReg n stride s).trans ha,
    (online_profile r ok plans meanReg varReg n stride s).trans hb,?_,haf⟩
  funext r o
  by_cases hm : r = meanReg ∧ o = 0
  · obtain ⟨rfl,rfl⟩ := hm
    rw [ham,hbm]
  by_cases hv : r = varReg ∧ o = 0
  · obtain ⟨rfl,rfl⟩ := hv
    rw [hav,hbv]
  exact (haf r o (by tauto) (by tauto)).trans (hbf r o (by tauto) (by tauto)).symm

/-- Neither kernel computes an integer outside its type when the program's
window ends by `2^31`. -/
theorem no_overflow (M : Algebra Ext) (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (s : State Ext) (hw : s.pids 0 * stride + N ≤ 2147483648) :
    NoOverflow M (twopassWelfordKernel "x" "mean" "variance" N stride) s ∧ NoOverflow M (onlineWelfordKernel "x" "mean" "variance" N stride) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hBlock
  constructor
  · structural_no_overflow [twopassWelfordKernel, hBlock, hBlock', pos]
  · obtain ⟨t, rt, ⟨m, hm⟩, ⟨v, hv⟩, hp⟩ := WelfordTrace.prefix_noOverflow M stride N s hw
    obtain ⟨u, hu⟩ : ∃ u, run (M.withInt .strict) (outputCode "mean" "variance" N) t = some u := by
      structural_no_overflow [outputCode, onlineWelfordKernel, ComputeKernel.surfaceBody, List.drop, hm, hv, hp, hBlock, hBlock', pos]
    refine noOverflow_of_run M (t := u) ?_ ?_
    · simp [onlineWelfordKernel, ComputeKernel.surfaceBody, hBlock, hBlock']
    · rw [kernel_body, run_append]
      exact (congrArg (fun x => x.bind (run (M.withInt .strict)
        (outputCode "mean" "variance" N))) rt).trans hu

theorem both_safe (M : Algebra Ext) [M.ExactInt] (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576) (s : State Ext)
    (bounds : RegionName→Nat) (len : s.pids 0*stride+N≤bounds "x")
    (hm : 0<bounds "mean") (hv : 0<bounds "variance") :
    TraceSafe M bounds (twopassWelfordKernel "x" "mean" "variance" N stride) s ∧
      TraceSafe M bounds (onlineWelfordKernel "x" "mean" "variance" N stride) s := by
  have hx (i : Fin N) : s.pids 0*stride+i.val<bounds "x" :=
    (Nat.add_lt_add_left i.isLt _).trans_le len
  constructor
  · simp [TraceSafe,twopassWelfordKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    numeric,bop,TileShape.axisDim,TileShape.eraseAxis,State.setReg,store,Region.cast,
    ComputeDType.eraseDType,hx,hm,hv]
  · unfold TraceSafe
    rw [kernel_body, show initialCode=ConstantWelford.initialPattern from rfl,
      show body "x" stride=ConstantWelford.bodyPattern stride from rfl,
      Safety.traceSafeList_append]
    obtain ⟨t,ran,safe,ready⟩ := WelfordTrace.prefix_complete M stride N s bounds len
    refine ⟨safe,?_⟩
    intro u ru
    have eq : u=t := Option.some.inj (ru.symm.trans ran)
    subst u
    rcases ready with ⟨⟨m,hmean⟩,⟨v,hvar⟩,hpid⟩
    simp [outputCode,onlineWelfordKernel,ComputeKernel.surfaceBody,List.drop,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    numeric,bop,TileShape.axisDim,TileShape.eraseAxis,State.setReg,store,Region.cast,
    ComputeDType.eraseDType,hmean,hvar,hpid,hm,hv,TileShape.allIndices]

#axiomsClean no_overflow
#axiomsClean both_safe

#axiomsClean admitted_outputs
end
end VeriTile.Bench.Examples.Welford.RoundedFP
