import bench.examples.FusedLayerNorm.Proofs.FP
import VeriTile.Triton.Float.Rounded.ExactWelfordStats

/-! Auxiliary result for the finite-input bounded-count domain in the
nearestExactSingle backend. The actual kernel-to-profile execution equalities
are proved below. This does not prove
the public equivalence for every rounding admitting the table. -/
namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open WelfordFPExecution
open RoundedExt.Single
open TiledReduction.WelfordRec
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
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

private theorem suffix_profile (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    run back (LayerNormFPExecution.suffix "x" g b y n stride ε) s =
      run (sourceEngine back) (LayerNormFPExecution.suffix "x" g b y n stride ε) s := by
  simp [LayerNormFPExecution.suffix,fusedLayerNormKernel,ComputeKernel.surfaceBody,List.drop,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,store,Region.cast,
    sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,bf16_cast_profile]

private theorem two_pass_profile (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    exec back (twoPassLayerNormKernel "x" g b y n stride ε) s =
      exec (sourceEngine back) (twoPassLayerNormKernel "x" g b y n stride ε) s := by
  simp [twoPassLayerNormKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    numeric,store,Region.cast,sourceEngine,Algebra.withDefaultPrecision,resolvePrecision,bf16_cast_profile]

private theorem fused_profile (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    exec back (fusedLayerNormKernel "x" g b y n stride ε) s =
      exec (sourceEngine back) (fusedLayerNormKernel "x" g b y n stride ε) s := by
  change run back (fusedLayerNormKernel "x" g b y n stride ε).surfaceBody s =
    run (sourceEngine back) (fusedLayerNormKernel "x" g b y n stride ε).surfaceBody s
  rw [LayerNormFPExecution.fused_body]
  have mid (t : State Ext) :
      run back [.forLoop "i" n (body "x" stride)] t =
        run (sourceEngine back) [.forLoop "i" n (body "x" stride)] t := by
    simp only [run,step,Option.bind_eq_bind]
    have same : ∀ u, run back (body "x" stride) u = run (sourceEngine back) (body "x" stride) u := body_pattern_profile stride
    have eq := loop_agree same "i" 0 n t
    simpa using congrArg (fun a => a.bind some) eq
  have initial : ∀ t, run back initialCode t = run (sourceEngine back) initialCode t := initial_pattern_profile
  simp_rw [run_append, initial, mid, suffix_profile]

/-- The finite-row statistics agree, hence the same affine suffix (including
the rounded sqrt and BF16 writeback) returns the same memory for both actual
kernels under the nearestExactSingle backend. -/
theorem bounded_outputs {n : Nat} (gammaReg betaReg yReg : RegionName)
    (stride : Nat) (ε : ℝ) (x : Fin n → ℝ) (gs bs : Fin n → Ext) (s : State Ext)
    (hn : 0 < n) (hWord : n < 2^64)
    (hx : ∀ i : Fin n, back.fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin (x i))
    (hg : ∀ i : Fin n, back.fp32Load ((s.mem gammaReg i.val).read .real) = gs i)
    (hb : ∀ i : Fin n, back.fp32Load ((s.mem betaReg i.val).read .real) = bs i) :
    ∃ a b, exec back
        (twoPassLayerNormKernel "x" gammaReg betaReg yReg n stride ε) s = some a ∧
      exec back
        (fusedLayerNormKernel "x" gammaReg betaReg yReg n stride ε) s = some b ∧
      a.mem = b.mem := by
  obtain ⟨a, ha, hav, haf⟩ := LayerNormFPExecution.twopass_run back
    "x" gammaReg betaReg yReg stride ε (fun i => Ext.fin (x i)) gs bs s hWord hx hg hb
  obtain ⟨b, hb', hbv, hbf⟩ := LayerNormFPExecution.fused_run back
    "x" gammaReg betaReg yReg stride ε (fun i => Ext.fin (x i)) gs bs s hWord hx hg hb
  have stats := statistics_agree x hn
  dsimp only at stats
  unfold LayerNormFPExecution.onlineVariance at hbv
  rw [stats.1, stats.2] at hbv
  refine ⟨a,b,(two_pass_profile gammaReg betaReg yReg n stride ε s).trans ha,
    (fused_profile gammaReg betaReg yReg n stride ε s).trans hb',?_⟩
  funext r o
  by_cases hr : r = yReg
  · subst r
    by_cases ho : ∃ i : Fin n, o = s.pids 0 * stride + i.val
    · obtain ⟨i,rfl⟩ := ho
      rw [hav i, hbv i]
    · have miss : ∀ i : Fin n, o ≠ s.pids 0 * stride + i.val := fun i eq => ho ⟨i,eq⟩
      exact (haf yReg o (Or.inr miss)).trans (hbf yReg o (Or.inr miss)).symm
  · exact (haf r o (Or.inl hr)).trans (hbf r o (Or.inl hr)).symm

#axiomsClean bounded_outputs
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
