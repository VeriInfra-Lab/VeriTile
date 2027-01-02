import bench.examples.Welford.IO
import bench.examples.Welford.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! Welford computes no integer outside its Triton type.

Triton computes `pid * stride + tl.arange(0, N)` and the online loop's
`pid * stride + i` in int32. The program's window ends by 2^31 in a standard
launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)

theorem twopass_standard {N stride pid : Nat} (h : (twopassIO N stride).StandardLaunch pid) :
    BlockSize N ∧ pid * stride + N ≤ 2147483648 := by
  standard_facts h via (show (twopassIO N stride).kernel.toAlgKernel = _ from
    twopass_algorithm "x" "mean" "var" N stride) => h1 h2 h3
    [twopassIO, twoPassStatements]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem twopass_runsSafely (N stride : Nat) : (twopassIO N stride).RunsSafely := by
  refine .intro _ (twopass_flattenOk "x" "mean" "var" N stride)
    (fun b s _ h1 h2 h3 _ => twopass_traceSafe "x" "mean" "var" N stride s b h1
      (by simpa using! h2) (by simpa using! h3)) fun _ s hP _ => ?_
  obtain ⟨hB, hw⟩ := twopass_standard hP
  change (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel.NoOverflow s
  rw [twopass_algorithm]
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [twoPassStatements, hB.pow, hle, hpos]

theorem online_standard {N stride pid : Nat} (h : (onlineIO N stride).StandardLaunch pid) :
    pid * stride + N ≤ 2147483648 := by
  obtain ⟨-, h3⟩ := h
  simpa [onlineIO, twopassIO, KernelIO₁ₓ₂.withKernel] using h3

theorem welfordBody_agree (stride p k : Nat) (t : BlockState)
    (hpid : t.regs .nat [] "pid" = some (Tile.scalar p))
    (hfit : p * stride + k < 2147483648) :
    stepStmtsR strictInt (onlineWelfordLoopBody "x" stride)
        (t.setReg "i" .nat [] (Tile.scalar k)) =
      stepStmts (onlineWelfordLoopBody "x" stride) (t.setReg "i" .nat [] (Tile.scalar k)) := by
  obtain ⟨h1, h2⟩ := int_window hfit.le
  have h3 : (p : Int) * stride + k < 2147483648 := by exact_mod_cast hfit
  simp (disch := int32_range) [onlineWelfordLoopBody, stepStmtsR, stepStmts, stepStmtR, stepStmt,
    evalOpR.eq_def, evalOp, BlockState.setReg, hpid, Tile.bop, NumericDType.add,
    NumericDType.mul, fitAll_i32]
  rfl

/-- The online loop takes the same steps in the strict integer mode and with
mathematical integers. -/
theorem welfordLoop_agree (stride N p : Nat) (hfit : p * stride + N ≤ 2147483648) :
    ∀ (start : Nat) (t : BlockState), t.regs .nat [] "pid" = some (Tile.scalar p) →
      stepForLoopAuxR strictInt "i" start N (onlineWelfordLoopBody "x" stride) t =
        stepForLoopAux "i" start N (onlineWelfordLoopBody "x" stride) t
  | start, t, hpid => by
      rw [stepForLoopAuxR, stepForLoopAux]
      by_cases hlt : start < N
      · simp only [ite_eq_left hlt]
        rw [welfordBody_agree stride p start t hpid (by omega)]
        cases h : stepStmts (onlineWelfordLoopBody "x" stride)
            (t.setReg "i" .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s' =>
            exact welfordLoop_agree stride N p hfit (start + 1) s'
              (by rw [welfordBody_pid_preserved "x" stride h]; simp [BlockState.setReg, hpid])
      · simp only [ite_eq_right hlt]
  termination_by start => N - start

/-- The loop runs to its end in the strict integer mode. -/
theorem welfordLoop_strict (stride N : Nat) (s : BlockState)
    (hw : s.pid * stride + N ≤ 2147483648) :
    ∃ t m v, stepForLoopAuxR strictInt "i" 0 N (onlineWelfordLoopBody "x" stride)
        (loopInitial s) = some t ∧
      t.regs .real [] "M" = some (Tile.scalar m) ∧
      t.regs .real [] "S" = some (Tile.scalar v) ∧
      t.regs .nat [] "pid" = some (Tile.scalar s.pid) := by
  obtain ⟨t, m, v, he, h⟩ := welford_loop_total N stride "x" s
  refine ⟨t, m, v, ?_, h⟩
  rw [welfordLoop_agree stride N (s.pids 0) (by simpa [BlockState.pid_eq] using hw) 0
    (loopInitial s) (by simp [loopInitial, BlockState.setReg])]
  exact he

theorem online_runsSafely (N stride : Nat) : (onlineIO N stride).RunsSafely := by
  refine .intro _ (online_flattenOk "x" "mean" "var" N stride)
    (fun b s _ h1 h2 h3 _ => online_traceSafe "x" "mean" "var" N stride s b h1
      (by simpa using! h2) (by simpa using! h3)) fun _ s hP _ => ?_
  obtain ⟨t, m, v, he, hM, hS, -⟩ := welfordLoop_strict stride N s (online_standard hP)
  change (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel.NoOverflow s
  rw [online_algorithm]
  have hz : (0.0 : ℝ) = 0 := by norm_num
  simp only [loopInitial, onlineWelfordLoopBody] at he
  simp [Kernel.NoOverflow, onlineStatements, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, Tile.bop, Tile.natToReal, onlineWelfordLoopBody]
  simp only [hz]
  rw [he]
  simp [hM, hS]

end VeriTile.Bench.Examples.WelfordCorrect
