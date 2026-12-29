import VeriTile.Triton
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Meta.StatementAudit
/-! `io ⊨[M] f` includes memory safety. Both kernels below copy one element and
get it right, but each also accesses the element after its buffer. The first
drops the value it reads there, the second writes back what the cell holds, so
no output shows the access. The safety part of the statement excludes them. -/

namespace VeriTile.Tests.SafetyInCorrectness
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

def readsPast (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  extra = tl.load(X + 1)
  tl.store(Y, x)
}

def writesPast (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  after = tl.load(Y + 1)
  tl.store(Y, x)
  tl.store(Y + 1, after)
}

/-- One element of `X` in, one element of `Y` out. -/
def io (kernel : RegionName → RegionName → ComputeKernel)
    (projection : (kernel "X" "Y").toAlgorithm? = .ok (kernel "X" "Y").toAlgKernel) : KernelIO₁ where
  kernel := kernel "X" "Y"
  projection := projection
  inp := "X"
  out := "Y"
  Bin := 1
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

def readsPastIO : KernelIO₁ := io readsPast (by rfl)
def writesPastIO : KernelIO₁ := io writesPast (by rfl)

/-- Two buffers of one element, side by side. -/
def tight : FlatAlloc where
  flat := "mem"
  regions := ["X", "Y"]
  base := fun r => if r = "X" then 0 else 1
  extent := fun r => if r = "X" ∨ r = "Y" then 1 else 0

/-- Program 0 with every cell and register empty. -/
noncomputable def start : BlockState where
  mem := fun _ _ => .real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun _ _ => 0

/-- A correctness statement for a kernel with these windows makes its run on
the two one-element buffers safe. -/
theorem safe_of_correct {k h f} (M : TritonConfig) (std : (io k h).StandardLaunch 0)
    (correct : io k h ⊨[M] f) : (k "X" "Y").toAlgKernel.TraceSafeR M.model tight.extent start := by
  obtain ⟨_, _, safe, _⟩ := correct tight (by simp [FlatAlloc.Disjoint, tight]) rfl
    (by intro r hr; simpa [tight] using hr) 0 std (by simp [io, tight]) (by simp [io, tight])
    (by simp [io]) (fun _ => 0) start rfl (tight.undefShared_of_zero rfl)
    (fun _ => by simp [io, start, BlockState.readMem])
  exact safe

macro "standard" "[" k:ident "]" : tactic => `(tactic| (
  refine ⟨⟨?_, ?_⟩, ?_⟩ <;>
  simp [io, $k:ident, Kernel.ConstantsFit,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeKernel.eraseDType, ComputeKernel.surfaceBody,
      ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
      Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
      Except.ok_bind_eq, IntType.i32, IntType.hi, IntType.lo]))

macro "unsafe_run" "[" k:ident "]" : tactic => `(tactic| (
  cases ‹TritonConfig› <;>
  simp [$k:ident, tight, start, TritonConfig.model, Kernel.TraceSafeR, Stmt.TraceSafeListR.eq_def,
    Stmt.TraceSafeR.eq_def, Op.SafeAtR.eq_def, MemAccess.SafeAtR, MaskOpt.SafeAtR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, stepStmtR, evalOpR,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    Except.ok_bind_eq]))

/-- The run that reads past `X` is not safe, so no `f` is correct for it. -/
theorem readsPast_not_correct (M : TritonConfig) (f) : ¬ (readsPastIO ⊨[M] f) := fun h => by
  have safe := safe_of_correct M (by standard [readsPast]) h
  revert safe
  unsafe_run [readsPast]

/-- Neither is the run that writes past `Y`. -/
theorem writesPast_not_correct (M : TritonConfig) (f) : ¬ (writesPastIO ⊨[M] f) := fun h => by
  have safe := safe_of_correct M (by standard [writesPast]) h
  revert safe
  unsafe_run [writesPast]

macro "same_output" "[" k:ident "]" : tactic => `(tactic| (
  simp [$k:ident, exec, shapeGuard, stepStmts, stepStmt, evalOp, Kernel.ShapesValid,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    Except.ok_bind_eq]))

/-- Both kernels leave the right element in `Y` and the cell after it as it
reads before the run. -/
example (s : BlockState) : ∃ t, exec (readsPast "X" "Y").toAlgKernel s = some t ∧
    t.readMem "Y" 0 = s.readMem "X" 0 ∧ t.readMem "Y" 1 = s.readMem "Y" 1 := by
  same_output [readsPast]

example (s : BlockState) : ∃ t, exec (writesPast "X" "Y").toAlgKernel s = some t ∧
    t.readMem "Y" 0 = s.readMem "X" 0 ∧ t.readMem "Y" 1 = s.readMem "Y" 1 := by
  same_output [writesPast]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.SafetyInCorrectness
