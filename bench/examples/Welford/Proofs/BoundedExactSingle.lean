import bench.examples.Welford.Proofs.FP
import VeriTile.Triton.Float.Rounded.ExactWelfordStats

/-! Auxiliary result for the finite-input bounded-count domain in the
nearestExactSingle backend. The actual kernel-to-profile execution equalities
are proved below. This does not prove
the public equivalence for every rounding admitting the table. -/
namespace VeriTile.Bench.Examples.Welford.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open WelfordFPExecution
open RoundedExt.Single
open TiledReduction.WelfordRec
open VeriTile.Bench.Examples.Welford.Kernels
noncomputable section

private theorem statistics_agree {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) :
    let M := sourceEngine back
    let xs := fun i => Ext.fin (x i)
    (recurrence M xs n).1 = twopassMean M xs ∧
      M.binary none .real .div (recurrence M xs n).2 (M.fromNat none n) = twopassVariance M xs := by
  dsimp only
  let f : Nat → Ext := fun i => if h : i < n then .fin (x ⟨i,h⟩) else .fin 0
  have hf : ∀ i : Fin n, f i.val = .fin (x i) := fun i => by simp [f, i.isLt]
  have eq : (fun i : Fin n => Ext.fin (x i)) = FP.WelfordInduction.rowPrefix f n := by
    funext i
    exact (hf i).symm
  have state := fp32_recurrence_prefix back f n n le_rfl
  rw [← eq] at state
  change recurrence (sourceEngine back) (fun i : Fin n => Ext.fin (x i)) n = _ at state
  rw [state, welford_statistics_exact x hn f hf]
  have batch := two_pass_statistics_exact x hn
  change twopassMean (sourceEngine back) (fun i => Ext.fin (x i)) = .fin (twoPassMean x) ∧
    twopassVariance (sourceEngine back) (fun i => Ext.fin (x i)) = .fin (twoPassS x / n) at batch
  rw [batch.1, batch.2]
  refine ⟨rfl, ?_⟩
  change back.binary (some .fp32) .real .div _ (back.fromNat (some .fp32) n) = _
  have nz : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [ConstantWelford.nat_cast, back_div _ _ nz]

private theorem output_profile (m v : RegionName) (n : Nat) (s : State Ext) :
    run back (outputCode m v n) s = run (sourceEngine back) (outputCode m v n) s := by
  simp [outputCode,onlineWelfordKernel,ComputeKernel.surfaceBody,List.drop,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,numeric,store,Region.cast,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,bf16_cast_profile]

private theorem two_pass_profile (x m v : RegionName) (n stride : Nat) (s : State Ext) :
    exec back (twopassWelfordKernel x m v n stride) s =
      exec (sourceEngine back) (twopassWelfordKernel x m v n stride) s := by
  simp [twopassWelfordKernel,FP.Structural.exec,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,numeric,store,Region.cast,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,bf16_cast_profile]

private theorem online_profile (m v : RegionName) (n stride : Nat) (s : State Ext) :
    exec back (onlineWelfordKernel "x" m v n stride) s =
      exec (sourceEngine back) (onlineWelfordKernel "x" m v n stride) s := by
  change run back (onlineWelfordKernel "x" m v n stride).surfaceBody s =
    run (sourceEngine back) (onlineWelfordKernel "x" m v n stride).surfaceBody s
  rw [kernel_body]
  have mid (t : State Ext) :
      run back [.forLoop "i" n (body "x" stride)] t =
        run (sourceEngine back) [.forLoop "i" n (body "x" stride)] t := by
    simp only [run,step,Option.bind_eq_bind]
    have same : ∀ u, run back (body "x" stride) u = run (sourceEngine back) (body "x" stride) u := body_pattern_profile stride
    have eq := loop_agree same "i" 0 n t
    simpa using congrArg (fun a => a.bind some) eq
  have initial : ∀ t, run back initialCode t = run (sourceEngine back) initialCode t := initial_pattern_profile
  simp_rw [run_append, initial, mid, output_profile]

/-- In the nearestExactSingle execution, both actual kernels run
to completion and agree on every memory cell when the count does not wrap
and the loaded inputs are finite. -/
theorem bounded_outputs {n : Nat} (meanReg varReg : RegionName)
    (stride : Nat) (x : Fin n → ℝ) (s : State Ext)
    (hn : 0 < n) (hWord : n < 2^64) (distinct : meanReg ≠ varReg)
    (hx : ∀ i : Fin n, back.fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin (x i)) :
    ∃ a b, exec back (twopassWelfordKernel "x" meanReg varReg n stride) s = some a ∧
      exec back (onlineWelfordKernel "x" meanReg varReg n stride) s = some b ∧
      a.mem = b.mem := by
  obtain ⟨a, ha, ham, hav, haf⟩ := twopass_run back "x" meanReg varReg stride
    (fun i => Ext.fin (x i)) s hWord distinct hx
  obtain ⟨b, hb, hbm, hbv, hbf⟩ := online_run back "x" meanReg varReg stride
    (fun i => Ext.fin (x i)) s hWord distinct hx
  have stats := statistics_agree x hn
  dsimp only at stats
  unfold meanValue at hbm
  unfold varianceValue at hbv
  change _ = Cell.mk .bf16 ((sourceEngine back).cast none .real .bf16
    ((sourceEngine back).binary none .real .div (recurrence (sourceEngine back) (fun i => Ext.fin (x i)) n).2
      ((sourceEngine back).fromNat none n))) at hbv
  rw [stats.1] at hbm
  rw [stats.2] at hbv
  refine ⟨a,b,(two_pass_profile "x" meanReg varReg n stride s).trans ha,
    (online_profile meanReg varReg n stride s).trans hb,?_⟩
  funext r o
  by_cases hm : r = meanReg ∧ o = 0
  · obtain ⟨rfl,rfl⟩ := hm
    rw [ham,hbm]
  by_cases hv : r = varReg ∧ o = 0
  · obtain ⟨rfl,rfl⟩ := hv
    rw [hav,hbv]
  exact (haf r o (by tauto) (by tauto)).trans (hbf r o (by tauto) (by tauto)).symm

#axiomsClean bounded_outputs
end
end VeriTile.Bench.Examples.Welford.RoundedFP
