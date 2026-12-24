import bench.examples.Welford.Proofs.Real

/-! The two-pass Welford kernel in Triton 3.7.1's integer semantics.

`offs = pid * rowStride + tl.arange(0, blockSize)` is int32 in Triton. The
proofs below run the type-erased kernel in the strict integer mode, where each
int32 result must lie in its type; the bound `pid * rowStride + N ≤ 2^31`
provides that. The `tl.full((), blockSize, tl.uint64)` count is already
reduced modulo `2^64` in the statement list. -/

set_option maxRecDepth 24000
set_option maxHeartbeats 5000000

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)

private theorem i32_start (c B p : Nat) (hB : 0 < B) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data =
        some (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => p * c) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_lanes (c B p : Nat) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (p : Int) * (c : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (p : Int) * (c : Int) + ((i.1.val : Nat) : Int)) :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => p * c + i.1.val) (fun _ => by simp) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

/-- The erased two-pass kernel in the strict integer mode. -/
theorem twopass_strict_run (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (R : RoundingModel) (s : BlockState)
    (xs : Fin N → ℝ) (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, execR (MachineModel.strict R)
        (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = twoPassMean xs ∧
      t.readMem "var" 0 = Ext.fin (twoPassS xs / N) ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  simp only [twopass_algorithm]
  have hN : 0 < N := Nat.pos_of_isPowerOfTwo hBlock
  have hmod : N % 18446744073709551616 = N :=
    Nat.mod_eq_of_lt (by simpa using hWord)
  unfold InputRowLoadedAt at hx
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [twoPassStatements, twopassMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid,
    Tile.bop, Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hmod, hBlock, hBlock']
  refine ⟨?_, ?_, ?_⟩
  · simp [hx, twoPassMean, (by exact_mod_cast hN.ne' : (N : ℝ) ≠ 0)]
    try rfl
  · simp [hx, twoPassS, twoPassMean, pow_two, (by exact_mod_cast hN.ne' : (N : ℝ) ≠ 0)]
    try rfl
  · intro r o hm hv
    have hm' : ¬ (r = "mean" ∧ o = 0) := by tauto
    have hv' : ¬ (r = "var" ∧ o = 0) := by tauto
    simp [BlockState.writeMem_mem, hm', hv']

/-- The strict-mode safety walk of the erased two-pass kernel. -/
theorem twopass_traceSafe_strict (N stride : Nat) (hN : 0 < N) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hxb : s.pids 0 * stride + N ≤ bounds "x")
    (hmb : 0 < bounds "mean") (hvb : 0 < bounds "var") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [twopass_algorithm]
  simp only [BlockState.pid_eq] at hgrid
  simp [twoPassStatements, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, BlockState.writeMemTypedR, Tile.bop, Tile.natToReal,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hxb, hmb, hvb⟩

private theorem i32_scalar (z : Int) (v : Nat) (hz : z = (v : Int)) (h : v < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar z : Tile .int []).data = some (Tile.scalar z : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide) (fun _ => v) (fun _ => hz)
    fun _ => by
      simp only [IntCheck.i32_hi]
      omega

/-- One loop iteration of the online kernel steps identically in the strict
integer mode and in the exact semantics, once `pid * stride + k` is an int32
value. -/
theorem welfordBody_strict_eq (R : RoundingModel) (stride p k : Nat) (t : BlockState)
    (hpid : t.regs .nat [] "pid" = some (Tile.scalar p))
    (hfit : p * stride + k < 2147483648) :
    stepStmtsR (MachineModel.strict R) (onlineWelfordLoopBody "x" stride)
        (t.setReg "i" .nat [] (Tile.scalar k)) =
      stepStmts (onlineWelfordLoopBody "x" stride) (t.setReg "i" .nat [] (Tile.scalar k)) := by
  simp [onlineWelfordLoopBody, stepStmtsR, stepStmts, stepStmtR, stepStmt,
    evalOpR.eq_def, evalOp, BlockState.setReg, hpid, Tile.bop, NumericDType.add,
    NumericDType.mul, i32_scalar ((p : Int) * (stride : Int)) (p * stride) (by push_cast; rfl) (by omega), i32_scalar ((p : Int) * (stride : Int) + (k : Int)) (p * stride + k) (by push_cast; rfl) hfit]
  rfl

/-- The whole online loop runs identically in the strict integer mode and in
the exact semantics while `pid * stride + N ≤ 2^31`. -/
theorem welfordLoop_strict_eq (R : RoundingModel) (stride N p : Nat)
    (hfit : p * stride + N ≤ 2147483648) :
    ∀ (start : Nat) (t : BlockState), t.regs .nat [] "pid" = some (Tile.scalar p) →
      stepForLoopAuxR (MachineModel.strict R) "i" start N (onlineWelfordLoopBody "x" stride) t =
        stepForLoopAux "i" start N (onlineWelfordLoopBody "x" stride) t
  | start, t, hpid => by
      rw [stepForLoopAuxR, stepForLoopAux]
      by_cases hlt : start < N
      · simp only [if_pos hlt]
        rw [welfordBody_strict_eq R stride p start t hpid (by omega)]
        cases h : stepStmts (onlineWelfordLoopBody "x" stride)
            (t.setReg "i" .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s' =>
            exact welfordLoop_strict_eq R stride N p hfit (start + 1) s'
              (by rw [welfordBody_pid_preserved "x" stride h]; simp [BlockState.setReg, hpid])
      · simp only [if_neg hlt]
  termination_by start => N - start

/-- The erased online kernel in the strict integer mode. -/
theorem online_strict_run (N stride : Nat) (hWord : N < 2^64) (hN : 0 < N) (R : RoundingModel)
    (s : BlockState) (xs : Fin N → ℝ) (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, execR (MachineModel.strict R)
        (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = twoPassMean xs ∧
      t.readMem "var" 0 = Ext.fin (twoPassS xs / N) ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  simp only [online_algorithm]
  have hmod : N % 18446744073709551616 = N :=
    Nat.mod_eq_of_lt (by simpa using hWord)
  obtain ⟨t, he, hM, hS, _, _, hmem⟩ := welford_loop_run N stride "x" s xs hx
  have heR : stepForLoopAuxR (MachineModel.strict R) "i" 0 N (onlineWelfordLoopBody "x" stride)
      (loopInitial s) = some t := by
    rw [welfordLoop_strict_eq R stride N (s.pids 0) (by simpa [BlockState.pid_eq] using hgrid)
      0 (loopInitial s) (by simp [loopInitial, BlockState.setReg])]
    exact he
  let counted := t.setReg "count" .real [] (Tile.scalar (Ext.fin (N:ℝ)))
  let result := (counted.writeMem "mean" 0 (twoPassMean xs)).writeMem "var" 0 (Ext.fin (twoPassS xs / N))
  refine ⟨result, ?_, ?_, ?_, ?_⟩
  · simp [onlineStatements, onlineMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
      BlockState.writeMemTypedR, Tile.bop, Tile.natToReal, hmod, onlineWelfordLoopBody]
    simp only [loopInitial, onlineWelfordLoopBody] at heR
    have hz : (0.0 : ℝ) = 0 := by norm_num
    simp only [hz]
    rw [heR]
    try simp [NumericDType.div, hM, hS, result, counted, hmod,
      (by exact_mod_cast hN.ne' : (N : ℝ) ≠ 0)]
  · simp [result, counted, BlockState.writeMem_readMem]
  · simp [result, counted, BlockState.writeMem_readMem]
  · intro r o hm hv
    have hm' : ¬ (r = "mean" ∧ o = 0) := by tauto
    have hv' : ¬ (r = "var" ∧ o = 0) := by tauto
    simp [result, counted, BlockState.writeMem_mem, hm', hv', hmem]

/-- The strict-mode safety of one loop iteration. -/
theorem welfordBody_traceSafe_strict (R : RoundingModel) (stride N p k : Nat)
    (bounds : RegionBounds) (t : BlockState)
    (hpid : t.regs .nat [] "pid" = some (Tile.scalar p)) (hk : k < N)
    (hfit : p * stride + N ≤ 2147483648) (hxb : p * stride + N ≤ bounds "x") :
    Stmt.TraceSafeListR (MachineModel.strict R) bounds (onlineWelfordLoopBody "x" stride)
      (t.setReg "i" .nat [] (Tile.scalar k)) := by
  simp [onlineWelfordLoopBody, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, hpid, Tile.bop, NumericDType.add, NumericDType.mul,
    i32_scalar ((p : Int) * (stride : Int)) (p * stride) (by push_cast; rfl) (by omega), i32_scalar ((p : Int) * (stride : Int) + (k : Int)) (p * stride + k) (by push_cast; rfl) (by omega)]
  refine ⟨?_, ?_⟩
  · exact lt_of_lt_of_le (Nat.add_lt_add_left hk _) hxb
  cases hM : t.regs .real [] "M" <;> cases hS : t.regs .real [] "S" <;>
    simp [hM, hS, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
      evalOpR.eq_def, BlockState.setReg]

/-- The strict-mode safety of the online loop from any iteration. -/
theorem welfordLoop_traceSafe_strict (R : RoundingModel) (stride N p : Nat)
    (bounds : RegionBounds) (hfit : p * stride + N ≤ 2147483648)
    (hxb : p * stride + N ≤ bounds "x") :
    ∀ (start : Nat) (t : BlockState), t.regs .nat [] "pid" = some (Tile.scalar p) →
      Stmt.forLoopTraceSafeR (MachineModel.strict R) bounds "i" start N
        (onlineWelfordLoopBody "x" stride) t
  | start, t, hpid => by
      rw [Stmt.forLoopTraceSafeR]
      by_cases hlt : start < N
      · rw [if_pos hlt]
        refine ⟨welfordBody_traceSafe_strict R stride N p start bounds t hpid hlt hfit hxb, ?_⟩
        rw [welfordBody_strict_eq R stride p start t hpid (by omega)]
        cases h : stepStmts (onlineWelfordLoopBody "x" stride)
            (t.setReg "i" .nat [] (Tile.scalar start)) with
        | none => trivial
        | some s' =>
            exact welfordLoop_traceSafe_strict R stride N p bounds hfit hxb (start + 1) s'
              (by rw [welfordBody_pid_preserved "x" stride h]; simp [BlockState.setReg, hpid])
      · rw [if_neg hlt]; trivial
  termination_by start => N - start

/-- The strict-mode safety walk of the erased online kernel. -/
theorem online_traceSafe_strict (N stride : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hxb : s.pids 0 * stride + N ≤ bounds "x")
    (hmb : 0 < bounds "mean") (hvb : 0 < bounds "var") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [online_algorithm]
  simp only [BlockState.pid_eq] at hgrid
  have hloop := welfordLoop_traceSafe_strict R stride N (s.pids 0) bounds hgrid hxb 0
    (loopInitial s) (by simp [loopInitial, BlockState.setReg])
  simp only [loopInitial] at hloop
  simp [onlineStatements, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.writeMemTypedR, Tile.natToReal]
  have hz : (0.0 : ℝ) = 0 := by norm_num
  simp only [hz]
  refine ⟨hloop, ?_⟩
  split
  · refine ⟨hmb, ?_⟩
    split
    · refine ⟨hvb, ?_⟩
      split <;> trivial
    · trivial
  · trivial

end VeriTile.Bench.Examples.WelfordCorrect
