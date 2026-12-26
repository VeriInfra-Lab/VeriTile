import bench.examples.FusedLayerNorm.Proofs.FP
import VeriTile.Triton.Float.Rounded.AdmittedWelfordStats
import VeriTile.Triton.Float.Rounded.WelfordTrace

/-! Complete execution and memory preservation of the actual bounded-count
sources under every rounding admitting the full table. -/
namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open WelfordFPExecution
open RoundedExt.Admitted
open TiledReduction.WelfordRec
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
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

private theorem suffix_profile (r : Rounding) (_ok : AdmitsTable r) (plans : Plans) (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    run (back r plans) (LayerNormFPExecution.suffix "x" g b y n stride ε) s =
      run (sourceEngine (base r plans)) (LayerNormFPExecution.suffix "x" g b y n stride ε) s := by
  simp [LayerNormFPExecution.suffix,fusedLayerNormKernel,ComputeKernel.surfaceBody,List.drop,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,store,Region.cast,
    sourceEngine,base,retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision]

private theorem two_pass_profile (r : Rounding) (_ok : AdmitsTable r) (plans : Plans) (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    exec (back r plans) (twoPassLayerNormKernel "x" g b y n stride ε) s =
      exec (sourceEngine (base r plans)) (twoPassLayerNormKernel "x" g b y n stride ε) s := by
  simp [twoPassLayerNormKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    numeric,store,Region.cast,sourceEngine,base,retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision]

private theorem fused_profile (r : Rounding) (ok : AdmitsTable r) (plans : Plans) (g b y : RegionName) (n stride : Nat) (ε : ℝ) (s : State Ext) :
    exec (back r plans) (fusedLayerNormKernel "x" g b y n stride ε) s =
      exec (sourceEngine (base r plans)) (fusedLayerNormKernel "x" g b y n stride ε) s := by
  unfold FP.Structural.exec
  congr 1
  rw [LayerNormFPExecution.fused_body]
  have mid (t : State Ext) :
      run (back r plans) [.forLoop "i" n (body "x" stride)] t =
        run (sourceEngine (base r plans)) [.forLoop "i" n (body "x" stride)] t := by
    simp only [run,step,Option.bind_eq_bind]
    have same : ∀ u, run (back r plans) (body "x" stride) u = run (sourceEngine (base r plans)) (body "x" stride) u := body_profile r plans stride
    have eq := Single.loop_agree same "i" 0 n t
    simpa using congrArg (fun a => a.bind some) eq
  have initial : ∀ t, run (back r plans) initialCode t = run (sourceEngine (base r plans)) initialCode t := initial_profile r ok plans
  simp_rw [run_append, initial, mid, suffix_profile r ok plans]

/-- The finite-row statistics agree, hence the same affine suffix (including
the rounded sqrt and BF16 writeback) returns the same memory for both actual
kernels under the admitted rounded-real backend. -/
theorem admitted_outputs (r : Rounding) (ok : AdmitsTable r) (plans : Plans) {n : Nat} (gammaReg betaReg yReg : RegionName)
    (stride : Nat) (ε : ℝ) (x : Fin n → ℝ) (gs bs : Fin n → Ext) (s : State Ext)
    (hBlock : n.isPowerOfTwo) (hBlock' : n ≤ 1048576) (hn : 0 < n) (hWord : n < 2^64)
    (hx : ∀ i : Fin n, (back r plans).fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin (x i))
    (hg : ∀ i : Fin n, (back r plans).fp32Load ((s.mem gammaReg i.val).read .real) = gs i)
    (hb : ∀ i : Fin n, (back r plans).fp32Load ((s.mem betaReg i.val).read .real) = bs i) :
    ∃ a b, exec (back r plans)
        (twoPassLayerNormKernel "x" gammaReg betaReg yReg n stride ε) s = some a ∧
      exec (back r plans)
        (fusedLayerNormKernel "x" gammaReg betaReg yReg n stride ε) s = some b ∧
      a.mem = b.mem ∧
      (∀ rg off, (rg ≠ yReg ∨ ∀ i : Fin n, off ≠ s.pids 0*stride+i.val) → a.mem rg off = s.mem rg off) := by
  obtain ⟨a, ha, hav, haf⟩ := LayerNormFPExecution.twopass_run (base r plans) hBlock hBlock'
    "x" gammaReg betaReg yReg stride ε (fun i => Ext.fin (x i)) gs bs s hWord hx hg hb
  obtain ⟨b, hb', hbv, hbf⟩ := LayerNormFPExecution.fused_run (base r plans) hBlock hBlock'
    "x" gammaReg betaReg yReg stride ε (fun i => Ext.fin (x i)) gs bs s hWord hx hg hb
  have stats := statistics_agree r ok plans x hn
  dsimp only at stats
  unfold LayerNormFPExecution.onlineVariance at hbv
  rw [stats.1, stats.2] at hbv
  refine ⟨a,b,(two_pass_profile r ok plans gammaReg betaReg yReg n stride ε s).trans ha,
    (fused_profile r ok plans gammaReg betaReg yReg n stride ε s).trans hb',?_,haf⟩
  funext r o
  by_cases hr : r = yReg
  · subst r
    by_cases ho : ∃ i : Fin n, o = s.pids 0 * stride + i.val
    · obtain ⟨i,rfl⟩ := ho
      rw [hav i, hbv i]
    · have miss : ∀ i : Fin n, o ≠ s.pids 0 * stride + i.val := fun i eq => ho ⟨i,eq⟩
      exact (haf yReg o (Or.inr miss)).trans (hbf yReg o (Or.inr miss)).symm
  · exact (haf r o (Or.inl hr)).trans (hbf r o (Or.inl hr)).symm

/-- Neither kernel computes an integer outside its type when the program's
window ends by `2^31`. -/
theorem no_overflow (M : Algebra Ext) (N stride : Nat) (ε : ℝ) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (s : State Ext) (hw : s.pids 0 * stride + N ≤ 2147483648) :
    NoOverflow M (twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε) s ∧ NoOverflow M (fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hBlock
  constructor
  · structural_no_overflow [twoPassLayerNormKernel, hBlock, hBlock', pos]
  · obtain ⟨t, rt, ⟨m, hm⟩, ⟨v, hv⟩, hp⟩ := WelfordTrace.prefix_noOverflow M stride N s hw
    obtain ⟨u, hu⟩ : ∃ u, run (M.withInt .strict) (LayerNormFPExecution.suffix "x" "gamma" "beta" "y" N stride ε) t = some u := by
      structural_no_overflow [LayerNormFPExecution.suffix, fusedLayerNormKernel, ComputeKernel.surfaceBody, List.drop, hm, hv, hp, hBlock, hBlock', pos]
    refine noOverflow_of_run M (t := u) ?_ ?_
    · simp [fusedLayerNormKernel, ComputeKernel.surfaceBody, hBlock, hBlock']
    · rw [LayerNormFPExecution.fused_body, run_append]
      exact (congrArg (fun x => x.bind (run (M.withInt .strict)
        (LayerNormFPExecution.suffix "x" "gamma" "beta" "y" N stride ε))) rt).trans hu

theorem both_safe (M : Algebra Ext) [M.ExactInt] (N stride : Nat) (ε : ℝ) (s : State Ext)
    (bounds : RegionName→Nat) (len : s.pids 0*stride+N≤bounds "x")
    (hg : ∀ i : Fin N,i.val<bounds "gamma") (hb : ∀ i : Fin N,i.val<bounds "beta")
    (hy : ∀ i : Fin N,s.pids 0*stride+i.val<bounds "y") :
    TraceSafe M bounds (twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε) s ∧
      TraceSafe M bounds (fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε) s := by
  have hx (i : Fin N) : s.pids 0*stride+i.val<bounds "x" :=
    (Nat.add_lt_add_left i.isLt _).trans_le len
  constructor
  · simp [TraceSafe,twoPassLayerNormKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    numeric,bop,TileShape.axisDim,TileShape.eraseAxis,State.setReg,store,Region.cast,
    ComputeDType.eraseDType,hx,hg,hb,hy]
  · unfold TraceSafe
    rw [LayerNormFPExecution.fused_body, show initialCode=ConstantWelford.initialPattern from rfl,
      show body "x" stride=ConstantWelford.bodyPattern stride from rfl,
      Safety.traceSafeList_append]
    obtain ⟨t,ran,safe,ready⟩ := WelfordTrace.prefix_complete M stride N s bounds len
    refine ⟨safe,?_⟩
    intro u ru
    have eq : u=t := Option.some.inj (ru.symm.trans ran)
    subst u
    rcases ready with ⟨⟨m,hmean⟩,⟨v,hvar⟩,hpid⟩
    simp [LayerNormFPExecution.suffix,fusedLayerNormKernel,ComputeKernel.surfaceBody,List.drop,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    numeric,bop,TileShape.axisDim,TileShape.eraseAxis,State.setReg,store,Region.cast,
    ComputeDType.eraseDType,hmean,hvar,hpid,hx,hg,hb,hy]

#axiomsClean no_overflow
#axiomsClean both_safe

#axiomsClean admitted_outputs
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
