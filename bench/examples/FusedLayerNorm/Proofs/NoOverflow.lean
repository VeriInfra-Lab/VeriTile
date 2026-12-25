import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Proofs.Real
import bench.examples.Welford.Proofs.NoOverflow

/-! FusedLayerNorm computes no integer outside its Triton type.

Triton computes `pid * stride + tl.arange(0, N)` and the fused loop's
`pid * stride + i` in int32. The program's window ends by 2^31 in a standard
launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open VeriTile Triton
open VeriTile.Examples (onlineWelfordLoopBody)

theorem twoPass_standard {N stride pid : Nat} {ε : ℝ} (h : (twoPassIO N stride ε).StandardLaunch pid) :
    BlockSize N ∧ pid * stride + N ≤ 2147483648 := by
  standard_facts h via (show (twoPassIO N stride ε).kernel.toAlgKernel = _ from
    twoPass_algorithm "x" "gamma" "beta" "y" N stride ε) => h1 h2 h3
    [twoPassIO, twoPassStatements, affineTail, WelfordCorrect.twoPassStatements, onlineWelfordLoopBody]
  have hN : BlockSize N := ⟨by tauto, by tauto⟩
  exact ⟨hN, by tauto⟩

theorem twoPass_noOverflow (N stride : Nat) (ε : ℝ) : (twoPassIO N stride ε).NoOverflow := by
  refine .intro _ (twoPass_flattenOk "x" "gamma" "beta" "y" N stride ε)
    (fun b s _ h1 h2 h3 h4 _ => twoPass_traceSafe "x" "gamma" "beta" "y" N stride ε s b h1
      (by simpa [twoPassIO] using h2) (by simpa [twoPassIO] using h3) h4) fun _ _ _ s hP _ _ _ => ?_
  obtain ⟨hB, hw⟩ := twoPass_standard hP
  change (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel.NoOverflow s
  rw [twoPass_algorithm]
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [twoPassStatements, affineTail, WelfordCorrect.twoPassStatements, hB.pow, hle, hpos]

theorem fused_standard {N stride pid : Nat} {ε : ℝ} (h : (fusedIO N stride ε).StandardLaunch pid) :
    BlockSize N ∧ pid * stride + N ≤ 2147483648 := by
  standard_facts h via (show (fusedIO N stride ε).kernel.toAlgKernel = _ from
    fused_algorithm "x" "gamma" "beta" "y" N stride ε) => h1 h2 h3
    [fusedIO, fusedStatements, affineTail, WelfordCorrect.onlineStatements, onlineWelfordLoopBody]
  have hN : BlockSize N := ⟨by tauto, by tauto⟩
  exact ⟨hN, by tauto⟩

theorem fused_noOverflow (N stride : Nat) (ε : ℝ) : (fusedIO N stride ε).NoOverflow := by
  refine .intro _ (fused_flattenOk "x" "gamma" "beta" "y" N stride ε)
    (fun b s _ h1 h2 h3 h4 _ => fused_traceSafe "x" "gamma" "beta" "y" N stride ε s b h1
      (by simpa [fusedIO] using h2) (by simpa [fusedIO] using h3) h4) fun _ _ _ s hP _ _ _ => ?_
  obtain ⟨hB, hw⟩ := fused_standard hP
  obtain ⟨t, m, v, he, hM, hS, hp⟩ := WelfordCorrect.welfordLoop_strict stride N s hw
  change (fusedMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel.NoOverflow s
  rw [fused_algorithm]
  simp only [BlockState.pid_eq] at hw hp
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  have hz : (0.0 : ℝ) = 0 := by norm_num
  simp only [WelfordCorrect.loopInitial] at he
  simp [Kernel.NoOverflow, fusedStatements, affineTail, WelfordCorrect.onlineStatements, execR,
    stepStmtsR, stepStmtR, evalOpR.eq_def, Tile.bop, Tile.uop, Tile.natToReal, hB.pow, hle]
  simp only [hz]
  rw [he]
  have hstart := fitAll_i32 .checked (Tile.scalar ((s.pids 0 : Int) * (stride : Int)) : Tile .int []).data
    (by int32_range)
  have hlanes := fitAll_i32 .checked (fun i : TileIndex [N] =>
    (s.pids 0 : Int) * (stride : Int) + ((i.1.val : Nat) : Int)) (by int32_range)
  simp [hM, hS, hp, NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    BlockState.writeMemTypedR, hstart, hlanes]

end VeriTile.Bench.Examples.FusedLayerNormCorrect
