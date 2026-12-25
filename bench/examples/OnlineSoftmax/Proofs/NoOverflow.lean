import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Triton.Memory.StrictLoop

/-! OnlineSoftmax computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` and the online loop's `pid * N + i`
in int32. The program's window ends by 2^31 in a standard launch, so every
offset is an int32 value. -/

namespace VeriTile.Bench.Examples.OnlineSoftmax
open VeriTile Triton Triton.TiledSoftmax

theorem batch_standard {B pid : Nat} (h : (batchSoftmaxIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [batchSoftmaxIO, Kernels.batchSoftmaxKernel, Kernels.stableSoftmaxKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem batch_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [RealSource.batchSoftmaxKernel, RealSource.stableSoftmaxKernel,
    Kernels.stableSoftmaxKernel, hB.pow, hle, hpos]

theorem batch_noOverflow (B : Nat) : (batchSoftmaxIO B).NoOverflow := by
  refine .intro _ (batchSoftmax_flattenOk "x" "y" B)
    (fun b s _ h1 h2 _ => batchSoftmax_traceSafe "x" "y" B b s h1 h2) fun _ s hP _ => ?_
  obtain ⟨hB, hw⟩ := batch_standard hP
  exact batch_kernel_noOverflow B s hB hw

theorem online_standard {N pid : Nat} (h : (onlineSoftmaxIO N).StandardLaunch pid) :
    BlockSize N ∧ pid * N + N ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [onlineSoftmaxIO, Kernels.onlineSoftmaxKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeKernel.surfaceBody ComputeKernel.fromKernelBody ComputeKernel.eraseDType
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def VeriTile.Triton.eraseDType
  NumericDType.eraseDType ComparableDType.eraseDType IntegralDType.eraseDType
  RealSource.onlineSoftmaxKernel Kernels.onlineSoftmaxKernel

set_option maxHeartbeats 1600000 in
/-- The strict integer run and the mathematical run take the same steps. -/
theorem online_agree (N : Nat) (s : BlockState) (hN : BlockSize N)
    (hw : s.pid * N + N ≤ 2147483648) :
    stepStmtsR strictInt (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s =
      stepStmts (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hle := hN.le
  have hpos := hN.pos
  simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
    Tile.bop, NumericDType.add, NumericDType.mul, Tile.vec]
  rw [stepForLoopAuxR_eq_of_body _ "i" N _
    (fun t => t.regs .nat [] "pid" = some (Tile.scalar (s.pids 0))) ?hb ?hp 0 _ (by simp)]
  case hb =>
    intro t k hpid hk
    simp (disch := int32_range) [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def,
      evalOp, BlockState.setReg, hpid, Tile.bop, NumericDType.add, NumericDType.mul,
      fitAll_i32, fitNatAll_i32]
    rfl
  case hp =>
    intro t t' k hpid _ h
    obtain ⟨u1, h1, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v1, _, rfl⟩ := TraceProofs.assign_inv h1
    obtain ⟨u2, h2, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v2, _, rfl⟩ := TraceProofs.assign_inv h2
    obtain ⟨u3, h3, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v3, _, rfl⟩ := TraceProofs.assign_inv h3
    obtain ⟨u4, h4, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v4, _, rfl⟩ := TraceProofs.assign_inv h4
    have ht := Option.some.inj (by simpa using h)
    subst t'
    simp [BlockState.setReg, hpid]
  split
  · rename_i s' hL
    simp only [hL]
    have hp' : s'.pids 0 = s.pids 0 := by simpa using stepForLoopAux_pid hL
    simp (maxSteps := 1000000) (disch := int32_range) [hp', fitAll_i32, fitNatAll_i32]
    rfl
  · rename_i hL
    simp [hL]

theorem online_noOverflow (N : Nat) : (onlineSoftmaxIO N).NoOverflow := by
  refine .intro _ (Memory.flattenOk "x" "y" N)
    (fun b s _ h1 h2 _ => Memory.traceSafe "x" "y" N b s h1 h2) fun (xs : Fin N → ℝ) s hP hx => ?_
  obtain ⟨hN, hw⟩ := online_standard hP
  obtain ⟨t, ht, -⟩ := online_output_run (hBlock := hN.pow) (hBlock' := hN.le) N hN.pos s xs hx
  exact .of_agree (online_agree N s hN hw) ht

end VeriTile.Bench.Examples.OnlineSoftmax
