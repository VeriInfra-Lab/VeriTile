import bench.examples.AdamUpdateGridLaunch.Kernels
import VeriTile.Examples.Common
import VeriTile.Triton.Core
import VeriTile.Triton.Semantics
import VeriTile.Triton.Float
import VeriTile.Triton.DSL
import VeriTile.Triton.Math.Optimizer
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.KernelSpec
import VeriTile.Meta.Specification
import VeriTile.Meta.StatementAudit

/-! Real execution, arithmetic and memory lemmas for AdamUpdateGridLaunch.
The public IO contracts and mathematical formulas are in ../TritonCorrect.lean. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

open VeriTile.Examples
open VeriTile.Triton

set_option maxHeartbeats 5000000

/-- Algorithm-layer correctness for the `exp_avg` store of the full
`update_fn_kernel`. -/
theorem update_fn_kernel_exp_avg_correct
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (s s' : BlockState)
    (hRegions : exp_avg_ptr ≠ p_ptr)
    (hExec : exec (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE) s = some s') :
    ∀ (i : Fin BLOCK_SIZE) (m g : ℝ),
      (linearOffset s BLOCK_SIZE i < n_elements →
        s.readMem exp_avg_ptr (linearOffset s BLOCK_SIZE i) = Ext.fin m ∧
        s.readMem grad_ptr (linearOffset s BLOCK_SIZE i) = Ext.fin g) →
      s'.readMem exp_avg_ptr (linearOffset s BLOCK_SIZE i) =
        if linearOffset s BLOCK_SIZE i < n_elements then
          Ext.fin (TiledOptimizer.lionMomentum m g beta2)
        else s.readMem exp_avg_ptr (linearOffset s BLOCK_SIZE i) := by
  intro i m g hin
  simp only [linearOffset, BlockState.pid_eq] at hin
  by_cases hB : 0 < BLOCK_SIZE
  · simp [exec, update_fn_kernel, stepStmts, stepStmt, evalOp.eq_def,
          Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
          NumericDType.add, NumericDType.mul, NumericDType.sub,
          ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock'] at hExec
    subst s'
    simp only [linearOffset]
    rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _
          (BlockState.tileIndex1d_base_offset_injective _) (i, PUnit.unit)]
    rw [BlockState.foldl_writeMem_const_region_prop_masked_readMem_other
          p_ptr _ _ _ _ _ _ _ hRegions]
    by_cases hi : s.pids 0 * BLOCK_SIZE + i.val < n_elements
    · obtain ⟨hm, hg⟩ := hin hi
      simp only [hi, ite_true, TiledOptimizer.lionMomentum,
        linearOffset, BlockState.pid_eq, hm, hg]
      simp [Ext.realSub, Ext.realMul, Ext.realAdd]
      ring
    · simp [hi]
  · exact False.elim (hB (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt))

/-- Algorithm-layer correctness for the `p` store of the full
`update_fn_kernel`. -/
theorem update_fn_kernel_p_correct
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (s s' : BlockState)
    (hRegions : p_ptr ≠ exp_avg_ptr)
    (hExec : exec (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE) s = some s') :
    ∀ (i : Fin BLOCK_SIZE) (p m g : ℝ),
      (linearOffset s BLOCK_SIZE i < n_elements →
        s.readMem p_ptr (linearOffset s BLOCK_SIZE i) = Ext.fin p ∧
        s.readMem exp_avg_ptr (linearOffset s BLOCK_SIZE i) = Ext.fin m ∧
        s.readMem grad_ptr (linearOffset s BLOCK_SIZE i) = Ext.fin g) →
      s'.readMem p_ptr (linearOffset s BLOCK_SIZE i) =
        if linearOffset s BLOCK_SIZE i < n_elements then
          Ext.fin (TiledOptimizer.lionParam p m g lr wd beta1)
        else s.readMem p_ptr (linearOffset s BLOCK_SIZE i) := by
  intro i p m g hin
  simp only [linearOffset, BlockState.pid_eq] at hin
  by_cases hB : 0 < BLOCK_SIZE
  · simp [exec, update_fn_kernel, stepStmts, stepStmt, evalOp.eq_def,
          Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
          NumericDType.add, NumericDType.mul, NumericDType.sub,
          ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock'] at hExec
    subst s'
    rw [BlockState.foldl_writeMem_const_region_prop_masked_readMem_other
          exp_avg_ptr _ _ _ _ _ _ _ hRegions]
    simp only [linearOffset]
    rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _
          (BlockState.tileIndex1d_base_offset_injective _) (i, PUnit.unit)]
    by_cases hi : s.pids 0 * BLOCK_SIZE + i.val < n_elements
    · -- The realized masked `p` store equals the Lion parameter-update oracle.
      obtain ⟨hp', hm, hg⟩ := hin hi
      unfold TiledOptimizer.lionParam TiledOptimizer.lionUpdateDir
      simp only [linearOffset, hi, ite_true, BlockState.pid_eq, hp', hm, hg]
      have heq : (m - g) * beta1 + g = beta1 * m + (1 - beta1) * g := by ring
      simp only [show (1.0 : ℝ) = 1 by norm_num, show (0.0 : ℝ) = 0 by norm_num,
        Ext.some_eq_coe, ← Ext.coe_mul, ← Ext.coe_add,
        ← Ext.coe_zero, ← Ext.coe_one, Ext.coe_lt_coe, Ext.coe_eq_coe]
      by_cases hz : (m - g) * beta1 + g = 0
      · have hd : beta1 * m + (1 - beta1) * g = 0 := heq ▸ hz
        simp [hz, hd, Ext.some_eq_coe, Ext.unbotD_coe, FloatDType.cast, FloatDType.ofReal]
        try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
        ring
      · by_cases hp : 0 < (m - g) * beta1 + g
        · have hd : 0 < beta1 * m + (1 - beta1) * g := heq ▸ hp
          simp [hz, hp, Real.sign_of_pos hd, Ext.some_eq_coe, Ext.unbotD_coe, FloatDType.cast, FloatDType.ofReal]
          try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
          ring
        · have negative : (m - g) * beta1 + g < 0 :=
            lt_of_le_of_ne (not_lt.mp hp) hz
          have hd : beta1 * m + (1 - beta1) * g < 0 := heq ▸ negative
          simp [hz, hp, Real.sign_of_neg hd, Ext.some_eq_coe, Ext.unbotD_coe, FloatDType.cast, FloatDType.ofReal]
          try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
          ring
    · simp [hi]
  · exact False.elim (hB (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt))

/-- Per-program write footprint: the two masked block stores to `p_ptr` and
`exp_avg_ptr` at offsets `pid·BLOCK_SIZE + lane`, active when `< n_elements`. -/
noncomputable def adamWritesFP
    (p_ptr exp_avg_ptr : RegionName) (n_elements BLOCK_SIZE : Nat)
    (s : BlockState) : WriteFootprint :=
  WriteFootprint.union
    (WriteFootprint.activeTileImage p_ptr
      (fun i : TileIndex [BLOCK_SIZE] => s.pid * BLOCK_SIZE + i.1.val)
      (fun i : TileIndex [BLOCK_SIZE] => s.pid * BLOCK_SIZE + i.1.val < n_elements))
    (WriteFootprint.activeTileImage exp_avg_ptr
      (fun i : TileIndex [BLOCK_SIZE] => s.pid * BLOCK_SIZE + i.1.val)
      (fun i : TileIndex [BLOCK_SIZE] => s.pid * BLOCK_SIZE + i.1.val < n_elements))

/-- Frame write-footprint: a single program of `update_fn_kernel` only writes
the two masked blocks `adamWritesFP` (its `p_ptr` and `exp_avg_ptr` lanes). All
other memory — other regions, and out-of-block / masked-off cells — is
untouched. This discharges the `h_writeWithin` field of each grid frame. -/
theorem adam_writeWithin
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (_hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState) :
    Kernel.ExecWritesWithin
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel s
      (adamWritesFP p_ptr exp_avg_ptr n_elements BLOCK_SIZE s) := by
  intro s' hExec
  simp [exec, update_fn_kernel, stepStmts, stepStmt, evalOp.eq_def,
        Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
        NumericDType.add, NumericDType.mul, NumericDType.sub,
        ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock'] at hExec
  subst s'
  refine BlockState.writeWithin_trans (s₁ := ?mid1) ?hsp ?houter
  case houter =>
    refine BlockState.foldl_writeMem_prop_writeWithin (region := exp_avg_ptr)
      (active := fun i : TileIndex [BLOCK_SIZE] =>
        s.pids 0 * BLOCK_SIZE + i.1.val < n_elements) _ _ _ _ ?_
    intro i _ hact
    exact Or.inr ⟨rfl, i, hact, rfl⟩
  case hsp =>
    refine BlockState.writeWithin_trans (s₁ := ?mid2) ?hbase ?hinner
    case hinner =>
      refine BlockState.foldl_writeMem_prop_writeWithin (region := p_ptr)
        (active := fun i : TileIndex [BLOCK_SIZE] =>
          s.pids 0 * BLOCK_SIZE + i.1.val < n_elements) _ _ _ _ ?_
      intro i _ hact
      exact Or.inl ⟨rfl, i, hact, rfl⟩
    case hbase =>
      intro r o _
      simp [BlockState.setReg_mem]

/-- 1-D launch grid of `m` programs. -/
abbrev adamGrid (m : Nat) : Grid := { dims := [m] }

/-- The Python launch uses `m = cdiv n_elements BLOCK_SIZE` programs, which is
exactly enough to cover every in-bounds index: `k < n_elements → k/BLOCK < m`. -/
theorem adam_cdiv_covers (n_elements BLOCK_SIZE : Nat) (hB : 0 < BLOCK_SIZE)
    {k : Nat} (hk : k < n_elements) :
    k / BLOCK_SIZE < (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE := by
  rw [Nat.div_lt_iff_lt_mul hB]
  have hmod := Nat.div_add_mod (n_elements + BLOCK_SIZE - 1) BLOCK_SIZE
  have hlt := Nat.mod_lt (n_elements + BLOCK_SIZE - 1) hB
  have hcomm : (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE
      = BLOCK_SIZE * ((n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE) := Nat.mul_comm _ _
  omega

/-- Program index owning global cell `k`: `pid = k / BLOCK_SIZE`, valid as long
as the grid has at least `m` programs covering `k`. -/
def adamOwner {m : Nat} (BLOCK_SIZE : Nat) (k : Nat)
    (hcov : k / BLOCK_SIZE < m) : GridIndex (adamGrid m) :=
  fun ax => ⟨k / BLOCK_SIZE, by
    have h0 : ax.val = 0 := by
      have h := ax.isLt
      have hr : (adamGrid m).rank = 1 := rfl
      omega
    simpa [adamGrid, Grid.dim, h0] using hcov⟩

@[simp] theorem adamOwner_pid {m : Nat} (BLOCK_SIZE : Nat) (k : Nat)
    (hcov : k / BLOCK_SIZE < m) (s : BlockState) :
    (s.withGridIndex (adamOwner BLOCK_SIZE k hcov)).pid = k / BLOCK_SIZE := by
  rw [BlockState.withGridIndex_pid _ _ (by simp [Grid.rank])]
  rfl

/-- The owning program's block offset for global cell `k` is `k` itself:
`(k/BLOCK_SIZE)·BLOCK_SIZE + k%BLOCK_SIZE = k`. -/
theorem adamOwner_linearOffset {m : Nat} (BLOCK_SIZE : Nat) (hB : 0 < BLOCK_SIZE)
    (k : Nat) (hcov : k / BLOCK_SIZE < m) (s : BlockState) :
    linearOffset (s.withGridIndex (adamOwner BLOCK_SIZE k hcov)) BLOCK_SIZE
        (⟨k % BLOCK_SIZE, Nat.mod_lt k hB⟩ : Fin BLOCK_SIZE) = k := by
  show (s.withGridIndex (adamOwner BLOCK_SIZE k hcov)).pid * BLOCK_SIZE
      + (k % BLOCK_SIZE) = k
  rw [adamOwner_pid]
  have hmod := Nat.div_add_mod k BLOCK_SIZE
  have hcomm : k / BLOCK_SIZE * BLOCK_SIZE = BLOCK_SIZE * (k / BLOCK_SIZE) :=
    Nat.mul_comm _ _
  omega

/-- Whole-grid single-memory correctness for Python `update_fn`.

Given a disjoint ordinary launch (`hLaunch`) of `update_fn_kernel` over an
`m`-program 1-D grid that covers every in-bounds index (`hcover`), with each
program's write footprint pinned to the masked two-region block store
(`hFrames`), the single merged final memory `sFinal` realizes the Lion oracle
at every global index `k < n_elements`: `p_ptr` holds `lionParam` and
`exp_avg_ptr` holds `lionMomentum`, applied to the originally-loaded values. -/
theorem update_fn_kernel_grid_merged_correct
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE m : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hB : 0 < BLOCK_SIZE) (hRegions : p_ptr ≠ exp_avg_ptr)
    (s sFinal : BlockState)
    (hcover : ∀ k, k < n_elements → k / BLOCK_SIZE < m)
    (hLaunch : Kernel.GridLaunchedOrdinary
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel (adamGrid m) s sFinal)
    (hFrames : ∀ idx : GridIndex (adamGrid m),
      (hLaunch.frames idx).writes =
        adamWritesFP p_ptr exp_avg_ptr n_elements BLOCK_SIZE (s.withGridIndex idx))
    (P E G : Nat → ℝ)
    (hP : ∀ k, k < n_elements → s.readMem p_ptr k = Ext.fin (P k))
    (hE : ∀ k, k < n_elements → s.readMem exp_avg_ptr k = Ext.fin (E k))
    (hG : ∀ k, k < n_elements → s.readMem grad_ptr k = Ext.fin (G k)) :
    ∀ k, k < n_elements →
      sFinal.readMem p_ptr k =
        TiledOptimizer.lionParam (P k) (E k) (G k) lr wd beta1 ∧
      sFinal.readMem exp_avg_ptr k =
        TiledOptimizer.lionMomentum (E k) (G k) beta2 := by
  intro k hk
  -- The owning program and its lane for global cell k.
  set owner : GridIndex (adamGrid m) := adamOwner BLOCK_SIZE k (hcover k hk) with hOwner
  set lane : Fin BLOCK_SIZE := ⟨k % BLOCK_SIZE, Nat.mod_lt k hB⟩ with hLane
  have hoff : linearOffset (s.withGridIndex owner) BLOCK_SIZE lane = k :=
    adamOwner_linearOffset BLOCK_SIZE hB k (hcover k hk) s
  -- `s.withGridIndex owner` reads the same memory as `s`.
  have hmemEq : (s.withGridIndex owner).mem = s.mem := BlockState.withGridIndex_mem _ _
  have hread : ∀ (X : RegionName) (o : Nat),
      (s.withGridIndex owner).readMem X o = s.readMem X o := by
    intro X o; unfold BlockState.readMem; rw [hmemEq]
  -- The owner frame writes both cells (p_ptr, k) and (exp_avg_ptr, k).
  have hWriteP : (hLaunch.frames owner).writes (p_ptr, k) := by
    rw [hFrames owner]
    refine Or.inl ?_
    refine ⟨rfl, (lane, PUnit.unit), ?_, ?_⟩
    · show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val < n_elements
      rw [show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val = k from hoff]
      exact hk
    · show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val = k
      exact hoff
  have hWriteE : (hLaunch.frames owner).writes (exp_avg_ptr, k) := by
    rw [hFrames owner]
    refine Or.inr ?_
    refine ⟨rfl, (lane, PUnit.unit), ?_, ?_⟩
    · show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val < n_elements
      rw [show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val = k from hoff]
      exact hk
    · show (s.withGridIndex owner).pid * BLOCK_SIZE + lane.val = k
      exact hoff
  -- Per-program correctness applied at the owner program.
  have hPcorr := update_fn_kernel_p_correct (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr
    lr wd beta1 beta2 n_elements BLOCK_SIZE (s.withGridIndex owner)
    (hLaunch.frames owner).final hRegions (hLaunch.frames owner).h_exec lane
    (P k) (E k) (G k)
  have hEcorr := update_fn_kernel_exp_avg_correct (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr
    lr wd beta1 beta2 n_elements BLOCK_SIZE (s.withGridIndex owner)
    (hLaunch.frames owner).final (fun h => hRegions h.symm)
    (hLaunch.frames owner).h_exec lane (E k) (G k)
  rw [hoff] at hPcorr hEcorr
  simp only [hread, ite_eq_left hk] at hPcorr hEcorr
  replace hPcorr := hPcorr (fun hk' => ⟨hP k hk', hE k hk', hG k hk'⟩)
  replace hEcorr := hEcorr (fun hk' => ⟨hE k hk', hG k hk'⟩)
  constructor
  · -- p_ptr
    have hobs := hLaunch.observeOrdinaryCell owner p_ptr k hWriteP
    have hsf : sFinal.readMem p_ptr k =
        (hLaunch.frames owner).final.readMem p_ptr k := by
      unfold BlockState.readMem; rw [hobs]
    rw [hsf, hPcorr]
  · -- exp_avg_ptr
    have hobs := hLaunch.observeOrdinaryCell owner exp_avg_ptr k hWriteE
    have hsf : sFinal.readMem exp_avg_ptr k =
        (hLaunch.frames owner).final.readMem exp_avg_ptr k := by
      unfold BlockState.readMem; rw [hobs]
    rw [hsf, hEcorr]

/-- Progress: `update_fn_kernel` always executes to a defined state. -/
theorem adam_exec_isSome
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576) (s : BlockState) :
    (exec (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE) s).isSome := by
  simp [exec, update_fn_kernel, stepStmts, stepStmt, evalOp.eq_def,
        Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
        NumericDType.add, NumericDType.mul, NumericDType.sub,
        ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock']

/-- Distinct program blocks address distinct cells: `p₁·B + i = p₂·B + j` with
`i, j < B` forces `p₁ = p₂`. -/
theorem block_offset_inj (B : Nat) (hB : 0 < B) {p1 p2 i j : Nat}
    (hi : i < B) (hj : j < B) (h : p1 * B + i = p2 * B + j) : p1 = p2 := by
  have hd : (p1 * B + i) / B = (p2 * B + j) / B := by rw [h]
  rwa [Nat.add_comm (p1 * B) i, Nat.mul_comm p1 B, Nat.add_mul_div_left _ _ hB,
       Nat.div_eq_of_lt hi, Nat.zero_add, Nat.add_comm (p2 * B) j,
       Nat.mul_comm p2 B, Nat.add_mul_div_left _ _ hB, Nat.div_eq_of_lt hj,
       Nat.zero_add] at hd

/-- The per-program execution frame for `update_fn_kernel`. -/
noncomputable def adamFrame
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE m : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState)
    (idx : GridIndex (adamGrid m)) :
    Kernel.ExecFrame
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel
      (s.withGridIndex idx) :=
  { final := (exec (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE) (s.withGridIndex idx)).get
        (adam_exec_isSome (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
          n_elements BLOCK_SIZE (s.withGridIndex idx))
    writes := adamWritesFP p_ptr exp_avg_ptr n_elements BLOCK_SIZE
        (s.withGridIndex idx)
    h_exec := (Option.some_get _).symm
    h_writeWithin :=
      adam_writeWithin (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
        n_elements BLOCK_SIZE hRegions (s.withGridIndex idx) _
        (Option.some_get _).symm }

/-- A 1-D grid index is determined by its single axis-0 value. -/
theorem adamGrid_idx_ext {m : Nat} {idx₁ idx₂ : GridIndex (adamGrid m)}
    (h : (idx₁ ⟨0, by simp [Grid.rank]⟩) = (idx₂ ⟨0, by simp [Grid.rank]⟩)) :
    idx₁ = idx₂ := by
  funext a
  have ha : a = ⟨0, by simp [Grid.rank]⟩ := by
    apply Fin.ext
    have hlt := a.isLt
    have hr : (adamGrid m).rank = 1 := rfl
    omega
  subst ha; exact h

/-- Two distinct programs write disjoint cells. -/
theorem adamWritesFP_disjoint
    (p_ptr exp_avg_ptr : RegionName) (n_elements BLOCK_SIZE : Nat)
    (hRegions : p_ptr ≠ exp_avg_ptr) (hB : 0 < BLOCK_SIZE)
    {s₁ s₂ : BlockState} (hpid : s₁.pid ≠ s₂.pid) :
    WriteFootprint.disjoint
      (adamWritesFP p_ptr exp_avg_ptr n_elements BLOCK_SIZE s₁)
      (adamWritesFP p_ptr exp_avg_ptr n_elements BLOCK_SIZE s₂) := by
  rintro ⟨r, o⟩ h₁ h₂
  unfold adamWritesFP WriteFootprint.union WriteFootprint.activeTileImage at h₁ h₂
  rcases h₁ with ⟨hr₁, i₁, _, ho₁⟩ | ⟨hr₁, i₁, _, ho₁⟩ <;>
    rcases h₂ with ⟨hr₂, i₂, _, ho₂⟩ | ⟨hr₂, i₂, _, ho₂⟩
  · exact hpid (block_offset_inj BLOCK_SIZE hB i₁.1.isLt i₂.1.isLt (ho₁.trans ho₂.symm))
  · exact hRegions (hr₁.symm.trans hr₂)
  · exact hRegions (hr₂.symm.trans hr₁)
  · exact hpid (block_offset_inj BLOCK_SIZE hB i₁.1.isLt i₂.1.isLt (ho₁.trans ho₂.symm))

/-- Pairwise write-disjointness of all program frames. -/
theorem adamFrames_disjoint
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE m : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hB : 0 < BLOCK_SIZE) (hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState) :
    Kernel.GridWritesDisjoint
      (fun idx => adamFrame (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
        n_elements BLOCK_SIZE m hRegions s idx) := by
  intro idx₁ idx₂ hne
  apply adamWritesFP_disjoint p_ptr exp_avg_ptr n_elements BLOCK_SIZE hRegions hB
  -- distinct grid indices have distinct program ids
  rw [BlockState.withGridIndex_pid _ _ (by simp [Grid.rank]),
      BlockState.withGridIndex_pid _ _ (by simp [Grid.rank])]
  intro hval
  exact hne (adamGrid_idx_ext (Fin.ext hval))

/-- The constructed disjoint ordinary launch of `update_fn_kernel`. -/
noncomputable def adamLaunch
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE m : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hB : 0 < BLOCK_SIZE) (hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState) :
    Kernel.GridLaunchedOrdinary
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel (adamGrid m) s
      (Kernel.mergeFrames (adamGrid m) s
        (fun idx => adamFrame (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
          n_elements BLOCK_SIZE m hRegions s idx)) :=
  { frames := fun idx => adamFrame (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
      n_elements BLOCK_SIZE m hRegions s idx
    h_disjoint := adamFrames_disjoint (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr
      lr wd beta1 beta2 n_elements BLOCK_SIZE m hB hRegions s
    h_final := rfl }

/-- **Unconditional whole-grid single-memory correctness.** Launching
`update_fn_kernel` over the `cdiv n_elements BLOCK_SIZE`-program grid produces a
merged final memory in which every in-bounds global index realizes the Lion
oracle — `p_ptr` holds `lionParam`, `exp_avg_ptr` holds `lionMomentum` — with no
launch or footprint side hypotheses. -/
theorem update_fn_kernel_grid_correct_unconditional
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hB : 0 < BLOCK_SIZE) (hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState)
    (P E G : Nat → ℝ)
    (hP : ∀ k, k < n_elements → s.readMem p_ptr k = Ext.fin (P k))
    (hE : ∀ k, k < n_elements → s.readMem exp_avg_ptr k = Ext.fin (E k))
    (hG : ∀ k, k < n_elements → s.readMem grad_ptr k = Ext.fin (G k)) :
    let m := (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE
    let sFinal := Kernel.mergeFrames (adamGrid m) s
      (fun idx => adamFrame (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
        n_elements BLOCK_SIZE m hRegions s idx)
    ∀ k, k < n_elements →
      sFinal.readMem p_ptr k =
        TiledOptimizer.lionParam (P k) (E k) (G k) lr wd beta1 ∧
      sFinal.readMem exp_avg_ptr k =
        TiledOptimizer.lionMomentum (E k) (G k) beta2 := by
  intro m sFinal k hk
  exact update_fn_kernel_grid_merged_correct (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr
    lr wd beta1 beta2 n_elements BLOCK_SIZE m hB hRegions s sFinal
    (fun k hk => adam_cdiv_covers n_elements BLOCK_SIZE hB hk)
    (adamLaunch (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
      n_elements BLOCK_SIZE m hB hRegions s)
    (fun idx => rfl) P E G hP hE hG k hk

/-- **Unconditional `LaunchCorrect` packaging.** Both Python-observable outputs
of `update_fn` satisfy the reusable `Kernel.LaunchCorrect` contract outright (no
launch/footprint hypotheses): launching `update_fn_kernel` over the
`cdiv n_elements BLOCK_SIZE`-program grid yields a merged memory in which
`p_ptr` realizes `lionParam` and `exp_avg_ptr` realizes `lionMomentum` at every
in-bounds global index. The launch witness is the constructed `adamLaunch`. -/
theorem update_fn_kernel_launchCorrect
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hB : 0 < BLOCK_SIZE) (hRegions : p_ptr ≠ exp_avg_ptr) (s : BlockState)
    (P E G : Nat → ℝ)
    (hP : ∀ k, k < n_elements → s.readMem p_ptr k = Ext.fin (P k))
    (hE : ∀ k, k < n_elements → s.readMem exp_avg_ptr k = Ext.fin (E k))
    (hG : ∀ k, k < n_elements → s.readMem grad_ptr k = Ext.fin (G k)) :
    Kernel.LaunchCorrect
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel
      (adamGrid ((n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE)) s
      (fun k : Nat => if k < n_elements then some (p_ptr, k) else none)
      (fun k => TiledOptimizer.lionParam (P k) (E k) (G k) lr wd beta1) ∧
    Kernel.LaunchCorrect
      (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel
      (adamGrid ((n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE)) s
      (fun k : Nat => if k < n_elements then some (exp_avg_ptr, k) else none)
      (fun k => TiledOptimizer.lionMomentum (E k) (G k) beta2) := by
  set m := (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE with hm
  have hcorrect := update_fn_kernel_grid_correct_unconditional (hBlock := hBlock) (hBlock' := hBlock')
    p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2 n_elements BLOCK_SIZE hB hRegions s
    P E G hP hE hG
  refine ⟨⟨_, adamLaunch (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
      n_elements BLOCK_SIZE m hB hRegions s, ?_⟩,
    ⟨_, adamLaunch (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
      n_elements BLOCK_SIZE m hB hRegions s, ?_⟩⟩
  · intro k addr hwrite
    dsimp only at hwrite
    by_cases hk : k < n_elements
    · rw [ite_eq_left hk, Option.some.injEq] at hwrite
      subst hwrite
      exact (hcorrect k hk).1
    · rw [ite_eq_right hk] at hwrite; exact absurd hwrite (by simp)
  · intro k addr hwrite
    dsimp only at hwrite
    by_cases hk : k < n_elements
    · rw [ite_eq_left hk, Option.some.injEq] at hwrite
      subst hwrite
      exact (hcorrect k hk).2
    · rw [ite_eq_right hk] at hwrite; exact absurd hwrite (by simp)

open scoped VeriTile.Triton.MaskedKernelIO₃ₓ₂

/-- The full Lion-update surface sits inside the flat-memory bridge's
covered fragment (pointer arithmetic, masked loads/stores, `where`,
comparisons are all covered). -/
theorem update_fn_kernel_flattenOk
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) :
    ((update_fn_kernel p_ptr grad_ptr exp_avg_ptr
      lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel).FlattenOk := by
  unfold Kernel.FlattenOk
  simp [update_fn_kernel, ComputeKernel.toAlgKernel,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk, Op.FlattenOk.eq_def]

/-- Per-execution safety walk: all three masked loads and both masked
stores address the same window `pid * BLOCK_SIZE + j`, active only when
`< n_elements`, so the bounds contract is lane-wise — every *active* lane's
address is below the region bound of the buffer it touches. -/
theorem update_fn_kernel_traceSafe
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (hp : ∀ j : Fin BLOCK_SIZE, s.pid * BLOCK_SIZE + j.val < n_elements →
      s.pid * BLOCK_SIZE + j.val < bounds p_ptr)
    (hg : ∀ j : Fin BLOCK_SIZE, s.pid * BLOCK_SIZE + j.val < n_elements →
      s.pid * BLOCK_SIZE + j.val < bounds grad_ptr)
    (he : ∀ j : Fin BLOCK_SIZE, s.pid * BLOCK_SIZE + j.val < n_elements →
      s.pid * BLOCK_SIZE + j.val < bounds exp_avg_ptr) :
    Kernel.TraceSafe bounds
      ((update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel) s := by
  unfold Kernel.TraceSafe
  -- Computational unroll: walks all 19 statements, discharging every
  -- load-free `SafeAt` and reducing the five memory accesses' lane-wise
  -- address obligations to the bounds hypotheses below.
  simp [update_fn_kernel, ComputeKernel.toAlgKernel,
    Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt, Op.SafeAt.eq_def, MaskOpt.SafeAt,
    stepStmt, evalOp.eq_def,
    Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.ne,
    MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe, MemAccess.SafeAt,
    Op.PointerAddressesSafeOn, Op.MemorySafe, MaskOpt.Active,
    BlockState.setReg]
  exact ⟨fun a ha => hp a ha, fun a ha => hg a ha, fun a ha => he a ha,
    fun a ha => hp a ha, fun a ha => he a ha⟩

/-- Frame bridging lemma: `adam_writeWithin` pins the execution's write
footprint to `adamWritesFP` (the two active masked windows), so any cell
outside **both** active output windows — the exact frame condition shape of
`MaskedKernelIO₃ₓ₂.Implements.intro`'s `hrun` — is untouched. -/
theorem adamWritesFP_frame_cell
    (p_ptr grad_ptr exp_avg_ptr : RegionName)
    (lr wd beta1 beta2 : ℝ) (n_elements BLOCK_SIZE : Nat) (hBlock : BLOCK_SIZE.isPowerOfTwo) (hBlock' : BLOCK_SIZE ≤ 1048576)
    (hRegions : p_ptr ≠ exp_avg_ptr) (s s1 : BlockState)
    (hExec : exec (update_fn_kernel p_ptr grad_ptr exp_avg_ptr
        lr wd beta1 beta2 n_elements BLOCK_SIZE).toAlgKernel s = some s1)
    (r : RegionName) (o : Nat)
    (h1 : r ≠ p_ptr ∨ ∀ j : Fin BLOCK_SIZE,
      s.pid * BLOCK_SIZE + j.val < n_elements → o ≠ s.pid * BLOCK_SIZE + j.val)
    (h2 : r ≠ exp_avg_ptr ∨ ∀ j : Fin BLOCK_SIZE,
      s.pid * BLOCK_SIZE + j.val < n_elements → o ≠ s.pid * BLOCK_SIZE + j.val) :
    s1.mem r o = s.mem r o := by
  have hw := adam_writeWithin (hBlock := hBlock) (hBlock' := hBlock') p_ptr grad_ptr exp_avg_ptr lr wd beta1 beta2
    n_elements BLOCK_SIZE hRegions s s1 hExec
  refine (hw r o ?_).symm
  rintro (⟨rfl, i, hact, ho⟩ | ⟨rfl, i, hact, ho⟩)
  · rcases h1 with hne | hno
    · exact hne rfl
    · exact hno i.1 hact ho.symm
  · rcases h2 with hne | hno
    · exact hne rfl
    · exact hno i.1 hact ho.symm

/-- **The region-model masked Hoare triple** — termination, active-lane
values of both in-place outputs, and frame off the two active output
windows, from any launch state whose three input windows are loaded at the
**active lanes only** (`pid * B + j < n`). This is the `hrun` obligation of
the `⊨` headline; its three legs are the grid stack's per-program core. -/
theorem update_fn_kernel_region_run
    (lr wd beta1 beta2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (s₀ : BlockState) (xs ys zs : Fin B → ℝ)
    (hx : ∀ j : Fin B, s₀.pid * B + j.val < n →
      s₀.readMem ⟨"p"⟩ (s₀.pid * B + j.val) = xs j)
    (hy : ∀ j : Fin B, s₀.pid * B + j.val < n →
      s₀.readMem ⟨"grad"⟩ (s₀.pid * B + j.val) = ys j)
    (hz : ∀ j : Fin B, s₀.pid * B + j.val < n →
      s₀.readMem ⟨"exp_avg"⟩ (s₀.pid * B + j.val) = zs j) :
    ∃ s1, exec ((update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
        lr wd beta1 beta2 n B).toAlgKernel) s₀ = some s1
      ∧ (∀ j : Fin B, s₀.pid * B + j.val < n →
          s1.readMem ⟨"p"⟩ (s₀.pid * B + j.val)
            = TiledOptimizer.lionParam (xs j) (zs j) (ys j) lr wd beta1)
      ∧ (∀ j : Fin B, s₀.pid * B + j.val < n →
          s1.readMem ⟨"exp_avg"⟩ (s₀.pid * B + j.val)
            = TiledOptimizer.lionMomentum (zs j) (ys j) beta2)
      ∧ (∀ r o,
          (r ≠ ⟨"p"⟩ ∨ ∀ j : Fin B, s₀.pid * B + j.val < n →
            o ≠ s₀.pid * B + j.val) →
          (r ≠ ⟨"exp_avg"⟩ ∨ ∀ j : Fin B, s₀.pid * B + j.val < n →
            o ≠ s₀.pid * B + j.val) →
          s1.mem r o = s₀.mem r o) := by
  have hne : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
  obtain ⟨s1, hs1⟩ := Option.isSome_iff_exists.mp
    (adam_exec_isSome (hBlock := hBlock) (hBlock' := hBlock') ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩ lr wd beta1 beta2 n B s₀)
  have hs1' : exec ((update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B).toAlgKernel) s₀ = some s1 := hs1
  refine ⟨s1, hs1', ?_, ?_, ?_⟩
  · -- p window: the in-place parameter update realizes `lionParam`.
    intro j hj
    have h := update_fn_kernel_p_correct (hBlock := hBlock) (hBlock' := hBlock') ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B s₀ s1 hne hs1 j (xs j) (zs j) (ys j)
    rw [show linearOffset s₀ B j = s₀.pid * B + j.val from rfl] at h
    rw [h (fun hj' => ⟨hx j hj', hz j hj', hy j hj'⟩), ite_eq_left hj]
  · -- exp_avg window: the in-place momentum update realizes `lionMomentum`.
    intro j hj
    have h := update_fn_kernel_exp_avg_correct (hBlock := hBlock) (hBlock' := hBlock') ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B s₀ s1 (fun hc => hne hc.symm) hs1 j (zs j) (ys j)
    rw [show linearOffset s₀ B j = s₀.pid * B + j.val from rfl] at h
    rw [h (fun hj' => ⟨hz j hj', hy j hj'⟩), ite_eq_left hj]
  · -- frame off the two active output windows.
    intro r o h1 h2
    exact adamWritesFP_frame_cell (hBlock := hBlock) (hBlock' := hBlock') ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B hne s₀ s1 hs1' r o h1 h2

section Optimized

set_option maxHeartbeats 5000000

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

theorem optional_add_comm (a b : Ext) :
    Ext.realAdd a b = Ext.realAdd b a :=
  Ext.add_comm' a b

theorem optimized_exec (lr wd beta1 beta2 : ℝ) (n B : Nat) (s : BlockState) :
    exec (optimizedKernel lr wd beta1 beta2 n B).toAlgKernel s =
      exec (update_fn_kernel "p" "grad" "exp_avg" lr wd beta1 beta2 n B).toAlgKernel s := by
  simp [optimizedKernel, commuted_updateKernel, update_fn_kernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    NumericDType.add, Ext.add_comm', Tile.bop, Tile.ptrLanesValid_iff]

theorem optimized_flattenOk (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    (optimizedKernel lr wd beta1 beta2 n B).toAlgKernel.FlattenOk := by
  simp [optimizedKernel, commuted_updateKernel, Kernel.FlattenOk,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]

theorem optimized_traceSafe (lr wd beta1 beta2 : ℝ) (n B : Nat) (bounds : RegionBounds) (s : BlockState)
    (h1 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "p")
    (h2 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "grad")
    (h3 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "exp_avg") :
    (optimizedKernel lr wd beta1 beta2 n B).toAlgKernel.TraceSafe bounds s := by
  simpa [Kernel.TraceSafe, optimizedKernel, commuted_updateKernel, update_fn_kernel,
    Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def, MaskOpt.SafeAt,
    MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, Ext.add_comm', Tile.ptrLanesValid_iff]
    using update_fn_kernel_traceSafe "p" "grad" "exp_avg" lr wd beta1 beta2 n B bounds s h1 h2 h3

end Optimized

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
