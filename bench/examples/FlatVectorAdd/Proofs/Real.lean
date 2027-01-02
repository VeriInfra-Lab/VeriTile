import bench.examples.FlatVectorAdd.Kernels
import VeriTile.Triton
import VeriTile.Triton.Memory.Flatten
import VeriTile.Examples.Common
import VeriTile.Meta.StatementAudit

/-! Real execution, arithmetic and memory lemmas for FlatVectorAdd.
The public IO contracts and mathematical formulas are in ../TritonCorrect.lean. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

open VeriTile.Triton
open VeriTile.Triton.MaskedKernelIO₂ (Implements)
open scoped VeriTile.Triton.MaskedKernelIO₂
open VeriTile.Examples (observeAt)

/-- Value half: from any state whose **active** input lanes are loaded,
each lane reads back as follows —

* active (`pid * blockSize + i < nElements`): the output region holds
  `xs i + ys i` at `pid * blockSize + i`;
* inactive: the output region's value at `pid * blockSize + i` is preserved
  from the initial state (mask=false → no store).

No region-disjointness hypothesis: the kernel reads `x` and `y` into
local registers BEFORE the scatter to `outReg`, so even if `outReg`
aliases `xReg` or `yReg`, the result is correct. -/
theorem add_kernel_masked_correct
    (xReg yReg outReg : RegionName)
    (blockSize nElements : Nat) (hBlock : blockSize.isPowerOfTwo) (hBlock' : blockSize ≤ 1048576) (_hBlockSize : 0 < blockSize)
    (s : BlockState) (xs ys : Fin blockSize → ℝ)
    (h_x : ∀ j : Fin blockSize, s.pid * blockSize + j.val < nElements →
      s.readMem xReg (s.pid * blockSize + j.val) = xs j)
    (h_y : ∀ j : Fin blockSize, s.pid * blockSize + j.val < nElements →
      s.readMem yReg (s.pid * blockSize + j.val) = ys j) :
    ∀ i : Fin blockSize,
      (exec (flat_vector_addKernel xReg yReg outReg blockSize nElements) s).map
          (·.readMem outReg (s.pid * blockSize + i.val))
        = some (if s.pid * blockSize + i.val < nElements then Ext.fin (xs i + ys i)
                else s.readMem outReg (s.pid * blockSize + i.val)) := by
  intro i
  have h_inj : Function.Injective
      (fun idx : TileIndex [blockSize] => s.pid * blockSize + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp [exec, flat_vector_addKernel, stepStmts, stepStmt, evalOp,
        Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
        ComparableDType.lt, hBlock, hBlock']
  rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ h_inj (i, PUnit.unit)]
  by_cases hi : s.pid * blockSize + i.val < nElements
  · simp [hi, h_x i hi, h_y i hi]
  · simp [hi]

/-- A masked scatter-store `foldl` leaves every memory cell it does not
actively hit unchanged (cell-level frame for the masked store). -/
private theorem foldl_store_preserve_cell {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → Ext) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (o : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, P k → ¬(region = r ∧ offsetFn k = o)) :
    (l.foldl (fun acc k =>
        if P k then acc.writeMem region (offsetFn k) (valueFn k) else acc)
      s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons]
      by_cases hP : P hd
      · rw [ite_eq_left hP,
          ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk)),
          BlockState.writeMem_mem]
        exact ite_eq_right (fun hc =>
          hnot hd List.mem_cons_self hP ⟨hc.1.symm, hc.2.symm⟩)
      · rw [ite_eq_right hP]
        exact ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk))

set_option maxHeartbeats 1600000 in
/-- Frame half: every memory cell not actively written by the masked output
store is preserved by the run — in particular every cell of every region
other than `outReg`, and the *inactive* lanes of the output window itself. -/
private theorem addKernelMasked_frame (xReg yReg outReg : RegionName)
    (B n : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s s1 : BlockState)
    (hExec : exec ((flat_vector_addKernel xReg yReg outReg B n
      ).toAlgKernel) s = some s1)
    (r : RegionName) (o : Nat)
    (hmiss : ∀ i : Fin B, s.pid * B + i.val < n →
      ¬(outReg = r ∧ s.pid * B + i.val = o)) :
    s1.mem r o = s.mem r o := by
  simp [exec, flat_vector_addKernel, ComputeKernel.toAlgKernel,
    stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add,
    NumericDType.mul, ComparableDType.lt, hBlock, hBlock'] at hExec
  subst hExec
  refine Eq.trans (foldl_store_preserve_cell _ _ _ r o _ _ ?_) rfl
  intro k _ hmk hc
  exact hmiss k.1 (by simpa using hmk) hc

/-- **The region-model masked Hoare triple** — termination, active-lane
output values, and frame off the active output lanes, from any launch state
whose input windows are loaded at the **active lanes only**. This is what
the `⊨` headline transports to flat memory. -/
theorem addKernelMasked_region_run (B n : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B)
    (s₀ : BlockState) (xs ys : Fin B → ℝ)
    (hx : ∀ j : Fin B, s₀.pid * B + j.val < n →
      s₀.readMem ⟨"x"⟩ (s₀.pid * B + j.val) = xs j)
    (hy : ∀ j : Fin B, s₀.pid * B + j.val < n →
      s₀.readMem ⟨"y"⟩ (s₀.pid * B + j.val) = ys j) :
    ∃ s1, exec ((flat_vector_addKernel ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n).toAlgKernel) s₀
        = some s1
      ∧ (∀ j : Fin B, s₀.pid * B + j.val < n →
          s1.readMem ⟨"out"⟩ (s₀.pid * B + j.val) = xs j + ys j)
      ∧ (∀ r o,
          (r ≠ ⟨"out"⟩ ∨ ∀ j : Fin B, s₀.pid * B + j.val < n →
            o ≠ s₀.pid * B + j.val) →
          s1.mem r o = s₀.mem r o) := by
  have hobs := add_kernel_masked_correct (hBlock := hBlock) (hBlock' := hBlock') ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n hB s₀ xs ys
    hx hy
  rw [show exec (flat_vector_addKernel ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n) s₀
      = exec ((flat_vector_addKernel ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n).toAlgKernel) s₀
      from rfl] at hobs
  cases hsrc : exec ((flat_vector_addKernel ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n).toAlgKernel) s₀
      with
  | none =>
      have := hobs ⟨0, hB⟩
      rw [hsrc] at this
      simp at this
  | some s1 =>
      refine ⟨s1, rfl, fun j hj => ?_, fun r o hcond => ?_⟩
      · have := hobs j
        rw [hsrc] at this
        simpa [hj] using this
      · refine addKernelMasked_frame (hBlock := hBlock) (hBlock' := hBlock') ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n s₀ s1 hsrc r o
          (fun i hi ⟨hr, ho⟩ => ?_)
        rcases hcond with hne | hno
        · exact hne hr.symm
        · exact hno i hi ho.symm

/-- Inversion for a successful `assign` step. -/
private theorem stepStmt_assign_inv {d : TileDType} {sh : TileShape}
    {nm : RegName} {e : Op d sh} {s s' : BlockState}
    (h : stepStmt (.assign d sh nm e) s = some s') :
    ∃ v, evalOp e s = some v ∧ s' = s.setReg nm d sh v := by
  simp only [stepStmt] at h
  cases hv : evalOp e s with
  | none => rw [hv] at h; exact absurd h (by simp)
  | some v =>
      rw [hv] at h
      replace h : some (s.setReg nm d sh v) = some s' := h
      exact ⟨v, rfl, (Option.some_inj.mp h).symm⟩

set_option maxHeartbeats 1600000 in
/-- The register-style masked vector add is trace-safe: each of its seven
statements is safe in the state the execution actually reaches. Masked
loads/store touch only the active lanes, so the bounds contract is
lane-wise: every active lane `pid * B + j < n` has its address below the
region bound. -/
theorem addKernelMasked_traceSafe (xReg yReg outReg : RegionName)
    (B n : Nat) (bounds : RegionBounds) (s : BlockState)
    (hx : ∀ j : Fin B, s.pid * B + j.val < n →
      s.pid * B + j.val < bounds xReg)
    (hy : ∀ j : Fin B, s.pid * B + j.val < n →
      s.pid * B + j.val < bounds yReg)
    (hout : ∀ j : Fin B, s.pid * B + j.val < n →
      s.pid * B + j.val < bounds outReg) :
    Kernel.TraceSafe bounds
      ((flat_vector_addKernel xReg yReg outReg B n).toAlgKernel)
      s := by
  unfold Kernel.TraceSafe
  -- statement 1: pid := program_id(0)
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s1 hs1
  obtain ⟨v1, hv1, rfl⟩ := stepStmt_assign_inv hs1
  rw [show evalOp (Op.programId 0) s
      = some (Tile.scalar (dtype := .nat) (s.pids 0)) from by simp] at hv1
  obtain rfl := Option.some_inj.mp hv1
  -- statement 2: offsets := pid * B + arange B
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s2 hs2
  obtain ⟨v2, hv2, rfl⟩ := stepStmt_assign_inv hs2
  rw [show evalOp (Op.intFit (IntType.i32 : IntCheck) (Op.add .int .scalarL
      (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int .nil (Op.castNatToInt (Op.ref .nat [] "pid"))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat B)))))
      (Op.castNatToInt (Op.arange B))))
      (s.setReg "pid" .nat [] (Tile.scalar (dtype := .nat) (s.pids 0)))
      = some ⟨fun i => ((s.pids 0 * B + i.1.val : Nat) : Int)⟩ from by
    simp [Tile.bop, NumericDType.add, NumericDType.mul, Tile.vec]] at hv2
  obtain rfl := Option.some_inj.mp hv2
  -- statement 3: mask := offsets < n
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s3 hs3
  obtain ⟨v3, hv3, rfl⟩ := stepStmt_assign_inv hs3
  rw [show evalOp (Op.lt .int .scalarR (Op.ref .int [B] "offsets")
      (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat n))))
      ((s.setReg "pid" .nat []
          (Tile.scalar (dtype := .nat) (s.pids 0))).setReg "offsets" .int [B]
        ⟨fun i => ((s.pids 0 * B + i.1.val : Nat) : Int)⟩)
      = some ⟨fun i => ComparableDType.nat.lt (s.pids 0 * B + i.1.val) n⟩
      from by simp [Tile.cop, BlockState.setReg, ComparableDType.lt]] at hv3
  obtain rfl := Option.some_inj.mp hv3
  -- shared register-readback facts at the state before the loads
  set sm := ((s.setReg "pid" .nat []
      (Tile.scalar (dtype := .nat) (s.pids 0))).setReg "offsets" .int [B]
      ⟨fun i => ((s.pids 0 * B + i.1.val : Nat) : Int)⟩).setReg "mask" .bool [B]
      ⟨fun i => ComparableDType.nat.lt (s.pids 0 * B + i.1.val) n⟩
      with hsm
  have hAAS : ∀ (t : BlockState),
      (∀ dt sh nm, nm = "offsets" ∨ nm = "mask" →
        t.regs dt sh nm = sm.regs dt sh nm) →
      ∀ (reg : RegionName),
      (∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds reg) →
      MemAccess.ActiveAddressSafe bounds
        (MemAccess.region reg (Op.maskedAccessOffset (Op.ref .bool [B] "mask") (Op.ref .int [B] "offsets"))) t
        ((MaskOpt.mask (dtype := .real) (Op.ref .bool [B] "mask")).Active t) := by
    intro t hframe reg hreg
    simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe]
    intro offsets hoffs i hact
    rw [show evalOp (Op.maskedAccessOffset (Op.ref .bool [B] "mask") (Op.ref .int [B] "offsets")) t
        = some ⟨fun i => s.pids 0 * B + i.1.val⟩ from by
      simp [hframe .int [B] "offsets" (Or.inl rfl), hframe .bool [B] "mask" (Or.inr rfl), hsm,
        BlockState.setReg]] at hoffs
    obtain rfl := Option.some_inj.mp hoffs
    obtain ⟨masks, hm, hd⟩ := hact
    rw [show evalOp (Op.ref .bool [B] "mask") t
        = some ⟨fun i =>
          ComparableDType.nat.lt (s.pids 0 * B + i.1.val) n⟩ from by
      simp [hframe .bool [B] "mask" (Or.inr rfl), hsm,
        BlockState.setReg]] at hm
    obtain rfl := Option.some_inj.mp hm
    rw [ComparableDType.nat_lt_eq_true] at hd
    simp only [Region.cast_self]
    exact hreg i.1 hd
  -- statement 4: x := load(xReg + offsets, mask)
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · refine ?_
    simp only [ComputeDType.eraseDType, Stmt.TraceSafe, Op.SafeAt]
    exact ⟨by simp, by simp,
      hAAS sm (fun _ _ _ _ => rfl) xReg hx⟩
  intro s4 hs4
  obtain ⟨v4, hv4, rfl⟩ := stepStmt_assign_inv hs4
  -- statement 5: y := load(yReg + offsets, mask)
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [ComputeDType.eraseDType, Stmt.TraceSafe, Op.SafeAt]
    refine ⟨by simp, by simp,
      hAAS _ (fun dt sh nm hnm => ?_) yReg hy⟩
    rcases hnm with rfl | rfl <;> simp [BlockState.setReg]
  intro s5 hs5
  obtain ⟨v5, hv5, rfl⟩ := stepStmt_assign_inv hs5
  -- statement 6: output := x + y
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s6 hs6
  obtain ⟨v6, hv6, rfl⟩ := stepStmt_assign_inv hs6
  -- statement 7: store(outReg + offsets, output, mask)
  refine Stmt.TraceSafeList.cons_intro ?_ (fun _ _ => .nil_intro)
  simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt]
  refine ⟨by simp [Op.SafeAt], by simp [Op.SafeAt], by simp [Op.SafeAt],
    hAAS _ (fun dt sh nm hnm => ?_) outReg hout⟩
  rcases hnm with rfl | rfl <;> simp [BlockState.setReg]

/-- The register-style kernel sits inside the bridge's covered fragment. -/
theorem addKernelMasked_flattenOk (xReg yReg outReg : RegionName)
    (B n : Nat) :
    ((flat_vector_addKernel xReg yReg outReg B n
      ).toAlgKernel).FlattenOk := by
  unfold Kernel.FlattenOk
  simp [flat_vector_addKernel, ComputeKernel.toAlgKernel,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk]

section Optimized

set_option maxHeartbeats 5000000

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

theorem optional_add_comm (a b : Ext) :
    Ext.realAdd a b = Ext.realAdd b a :=
  Ext.add_comm' a b

theorem optimized_exec (B n : Nat) (s : BlockState) :
    exec (optimizedKernel n B).toAlgKernel s =
      exec (flat_vector_addKernel "x" "y" "out" B n).toAlgKernel s := by
  simp [optimizedKernel,flat_vector_add_commutedKernel, flat_vector_addKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Region.cast, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
      ComparableDType.lt, add_comm, optional_add_comm]

theorem optimized_flattenOk (B n : Nat) : (optimizedKernel n B).toAlgKernel.FlattenOk := by
  simp [optimizedKernel, flat_vector_add_commutedKernel, Kernel.FlattenOk,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]

theorem optimized_traceSafe (B n : Nat) (bounds : RegionBounds) (s : BlockState)
    (h1 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "x")
    (h2 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "y")
    (h3 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "out") :
    (optimizedKernel n B).toAlgKernel.TraceSafe bounds s := by
  simpa [Kernel.TraceSafe, optimizedKernel,flat_vector_add_commutedKernel, flat_vector_addKernel,
    Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def, MaskOpt.SafeAt,
    MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    Region.cast, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, add_comm, optional_add_comm]
    using addKernelMasked_traceSafe "x" "y" "out" B n bounds s h1 h2 h3

end Optimized

end VeriTile.Bench.Examples.FlatVectorAdd
