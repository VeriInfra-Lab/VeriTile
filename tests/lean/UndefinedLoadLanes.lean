import VeriTile.Triton
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Meta.StatementAudit
/-! A lane that Triton leaves undefined has no known value. A masked load
without `other` gives such a lane on every element type, integers and Bool
included, and so does a block-pointer load outside its tensor. A statement about
every state must hold for each value the lane may have, and so must
`io ⊨[M] f`. -/

namespace VeriTile.Tests.UndefinedLoadLanes
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `tl.load(X, mask=m)`, on any element type. -/
def load (d : TileDType) (m : Bool) : Op d [] :=
  .load d (.ptr (.ptrBase (d := d) "X")) (.mask (.constBool m))

theorem masked_off (d : TileDType) (s : BlockState) :
    evalOp (load d Bool.false) s = some (Tile.scalar (s.unspecifiedValue d "X" 0)) := by
  simp [load, evalOp, Tile.ptrLanesValid]

theorem masked_offR (M : MachineModel) (d : TileDType) (s : BlockState) :
    evalOpR M (load d Bool.false) s = some (Tile.scalar (s.unspecifiedValue d "X" 0)) := by
  simp [load, evalOpR, Tile.ptrLanesValid]

/-- A lane the mask keeps reads its cell. -/
theorem masked_on (d : TileDType) (s : BlockState) :
    evalOp (load d Bool.true) s = some (Tile.scalar (s.readMemValue d "X" 0)) := by
  simp [load, evalOp, Tile.ptrLanesValid]

/-- Every integer, every natural number and both truth values occur. -/
theorem any_int (M : MachineModel) (v : Int) (s : BlockState) :
    evalOpR M (load .int Bool.false) { s with undef := fun _ _ => .fin (v : ℝ) } = some (Tile.scalar v) := by
  simp [masked_offR]

theorem any_nat (M : MachineModel) (v : Nat) (s : BlockState) :
    evalOpR M (load .nat Bool.false) { s with undef := fun _ _ => .fin (v : ℝ) } = some (Tile.scalar v) := by
  simp [masked_offR]

theorem any_bool (M : MachineModel) (v : Bool) (s : BlockState) :
    evalOpR M (load .bool Bool.false) { s with undef := fun _ _ => .fin (if v then 1 else 0) } =
      some (Tile.scalar v) := by
  cases v <;> simp [masked_offR]

/-- So the lane is not 0. No proof can use a 0. -/
theorem int_not_zero (M : MachineModel) :
    ¬ ∀ s : BlockState, evalOpR M (load .int Bool.false) s = some (Tile.scalar (0 : Int)) := fun h => by
  have := (any_int M 1 default).symm.trans (h _)
  exact absurd (congrFun (congrArg Tile.data (Option.some.inj this)) PUnit.unit) (by decide)

theorem nat_not_zero (M : MachineModel) :
    ¬ ∀ s : BlockState, evalOpR M (load .nat Bool.false) s = some (Tile.scalar (0 : Nat)) := fun h => by
  have := (any_nat M 1 default).symm.trans (h _)
  exact absurd (congrFun (congrArg Tile.data (Option.some.inj this)) PUnit.unit) (by decide)

theorem bool_not_false (M : MachineModel) :
    ¬ ∀ s : BlockState, evalOpR M (load .bool Bool.false) s = some (Tile.scalar Bool.false) := fun h => by
  have := (any_bool M Bool.true default).symm.trans (h _)
  exact absurd (congrFun (congrArg Tile.data (Option.some.inj this)) PUnit.unit) (by decide)

/-- Rows 2 and 3 of a tensor with 3 rows: the second lane is outside it. -/
def block : Op .blockPtr [2] :=
  .makeBlockPtrDynOffsets "X" (.constNat 5) [3] [2] [2] [.constNat 2]

/-- A checked block-pointer load gives such a lane too, unless it names a
`padding`. -/
theorem block_outside (M : MachineModel) (s : BlockState) :
    (evalOpR M (.load .int (.blockPtr block [0]) .none .unspecified) s).map
      (fun v => v.data (1, PUnit.unit)) = some (s.unspecifiedValue .int "X" 11) := by
  simp [evalOpR, block, Tile.blockLanesValid_iff, TileShape.indexToList, BlockState.paddingValue]

theorem block_outside_zero (M : MachineModel) (s : BlockState) :
    (evalOpR M (.load .int (.blockPtr block [0]) .none .zero) s).map
      (fun v => v.data (1, PUnit.unit)) = some 0 := by
  simp [evalOpR, block, Tile.blockLanesValid_iff, TileShape.indexToList, BlockState.defaultCarrier]

/-! ## Kernels -/

macro "kernel_simp" "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp [$ls,*, exec, shapeGuard, stepStmts, stepStmt, evalOp, Kernel.ShapesValid,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    Except.ok_bind_eq])

def copyInt (I J : RegionName) (N : Int) : ComputeKernel := triton (I : *i32, J : *i32, N : i32 := N) {
  tl.store(J, tl.load(I, mask=N > 0))
}

/-- The kernel stores the undefined value when the mask is off. -/
theorem copyInt_off (N : Int) (hN : ¬ 0 < N) (s : BlockState) :
    ∃ t, exec (copyInt "I" "J" N).toAlgKernel s = some t ∧
      t.readMemValue .int "J" 0 = s.unspecifiedValue .int "I" 0 (some .i32) := by
  kernel_simp [copyInt, hN]

/-- It copies the cell when the mask is on, whatever the undefined value is. -/
theorem copyInt_on (N : Int) (hN : 0 < N) (s : BlockState) :
    ∃ t, exec (copyInt "I" "J" N).toAlgKernel s = some t ∧
      t.readMemValue .int "J" 0 = s.readMemValue .int "I" 0 := by
  kernel_simp [copyInt, hN]

/-! ## `io ⊨[M] f` -/

/-- Stores the undefined value of a load whose mask is off. -/
def dropped (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X, mask=tl.program_id(0) < 0)
  tl.store(Y, x)
}

/-- The same load, with the undefined lane replaced. -/
def replaced (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  m = tl.program_id(0) < 0
  x = tl.load(X, mask=m)
  tl.store(Y, tl.where(m, x, 0.0))
}

/-- One element of `X` in, one element of `Y` out. -/
def io (k : RegionName → RegionName → ComputeKernel)
    (projection : (k "X" "Y").toAlgorithm? = .ok (k "X" "Y").toAlgKernel) : KernelIO₁ where
  kernel := k "X" "Y"
  projection := projection
  inp := "X"
  out := "Y"
  Bin := 1
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

def droppedIO : KernelIO₁ := io dropped (by rfl)
def replacedIO : KernelIO₁ := io replaced (by rfl)

/-- Two buffers of one element, side by side. -/
def tight : FlatAlloc where
  flat := "mem"
  regions := ["X", "Y"]
  base := fun r => if r = "X" then 0 else 1
  extent := fun r => if r = "X" ∨ r = "Y" then 1 else 0

/-- Program 0 on empty memory, with every undefined lane equal to `c`. -/
noncomputable def start (c : Ext) : BlockState where
  mem := fun _ _ => .real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  undef := fun _ _ => c

/-- The run stores the undefined value. -/
theorem dropped_run (M : TritonConfig) (s : BlockState) (hp : s.pids 0 = 0) :
    ∃ t, execR M.model (dropped "X" "Y").toAlgKernel s = some t ∧
      t.readMem "Y" 0 = s.undef "X" 0 := by
  cases M <;> kernel_simp [dropped, hp, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

theorem dropped_standard : droppedIO.StandardLaunch 0 := by
  refine ⟨⟨?_, ?_⟩, ?_⟩ <;>
    kernel_simp [droppedIO, io, dropped, Kernel.ConstantsFit, IntType.i32, IntType.hi, IntType.lo]

/-- No `f` is correct for it: the output changes with the undefined value while
the input stays the same. -/
theorem dropped_not_correct (M : TritonConfig) (f) : ¬ (droppedIO ⊨[M] f) := fun h => by
  have value (c : Ext) : c = Ext.fin (f (fun _ => 0) ⟨0, Nat.one_pos⟩) := by
    have hd : tight.Disjoint := by simp [FlatAlloc.Disjoint, tight]
    have hc : ∀ r, r ∉ tight.regions → tight.extent r = 0 := by intro r hr; simpa [tight] using hr
    have hu : tight.UndefShared (start c) := fun _ _ _ _ _ => rfl
    obtain ⟨u, run, safe, out, _⟩ := h tight hd rfl hc 0 dropped_standard
      (by simp [droppedIO, io, tight]) (by simp [droppedIO, io, tight]) (by simp [droppedIO, io])
      (fun _ => 0) (start c) rfl hu (fun _ => by simp [droppedIO, io, start, BlockState.readMem])
    obtain ⟨t, ht, value⟩ := dropped_run M (start c) rfl
    have flat := tight.execR_flatten hd hc M.model (dropped "X" "Y").toAlgKernel (start c) safe
      (by kernel_simp [dropped, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
        Op.FlattenOk.eq_def]) hu (shapesValid_of_execR ht)
    rw [ht] at flat
    obtain rfl := Option.some.inj (run.symm.trans flat)
    have read := tight.flattenState_readMem hd t (r := "Y") (by simp [tight]) (o := 0)
      (by simp [tight])
    exact value.symm.trans (read.symm.trans (out ⟨0, Nat.one_pos⟩))
  exact absurd (value .nan) (by simp)

theorem replaced_run (s : BlockState) :
    ∃ t, exec (replaced "X" "Y").toAlgKernel s = some t ∧ t.readMem "Y" 0 = 0 ∧
      ∀ (r : RegionName) (o : Nat), (r ≠ "Y" ∨ o ≠ 0) → t.mem r o = s.mem r o := by
  kernel_simp [replaced]
  refine ⟨by norm_num, fun r o h => ?_⟩
  simp [BlockState.writeMem, not_and_or.mpr h]

theorem replaced_safe (bounds : RegionBounds) (s : BlockState)
    (hx : 0 + 1 ≤ bounds "X") (hy : 0 + 1 ≤ bounds "Y") :
    (replaced "X" "Y").toAlgKernel.TraceSafe bounds s := by
  kernel_simp [replaced, Kernel.TraceSafe, Stmt.TraceSafeList, Stmt.TraceSafe,
    Op.SafeAt.eq_def, MaskOpt.SafeAt, MemAccess.SafeAt, memAccessActiveAddressSafe]
  exact ⟨fun _ _ => hx, fun _ _ => hy⟩

/-- With the lane replaced the output does not depend on it. -/
theorem replaced_correct (M : TritonConfig) : replacedIO ⊨[M] fun _ _ => 0 := by
  refine KernelIO₁.Implements.toTriton (fun _ _ => ?_) ?_ M
  · refine .intro _ ?_ ?_ ?_
    · kernel_simp [replacedIO, io, replaced, Kernel.FlattenOk, StmtList.FlattenOk,
        Stmt.FlattenOk, Op.FlattenOk.eq_def]
    · exact fun bounds s hx hy _ => replaced_safe bounds s hx hy
    · intro s xs hx
      obtain ⟨t, run, out, frame⟩ := replaced_run s
      refine ⟨t, run, fun j => ?_, fun r o h _ => frame r o (h.imp id fun h => h ⟨0, Nat.one_pos⟩)⟩
      obtain ⟨j, hj⟩ := j
      obtain rfl : j = 0 := Nat.lt_one_iff.mp hj
      exact out
  · refine .intro _ ?_ (fun bounds s _ hx hy _ => replaced_safe bounds s hx hy) fun _ s _ _ => ?_
    · kernel_simp [replacedIO, io, replaced, Kernel.FlattenOk, StmtList.FlattenOk,
        Stmt.FlattenOk, Op.FlattenOk.eq_def]
    · show Kernel.NoOverflow (replaced "X" "Y").toAlgKernel s
      no_overflow [replaced]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.UndefinedLoadLanes
