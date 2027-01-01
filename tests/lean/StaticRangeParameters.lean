import tests.lean.UndefinedLoadLanes
import VeriTile.Triton.Semantics.ConstantsFit
import VeriTile.Triton.DSL.CallSignature

/-!
Triton 3.7.1 computes the product of two Python integers exactly. After
`k = i`, `k` is an int32 tensor. The two paths below both end with k = 3,
but their stores differ (confirmed in TTIR for sm_89).
-/
namespace VeriTile.Tests.StaticRangeParameters
open VeriTile.Triton

def touched (O : RegionName) (k m n : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(m, n):
    k = i
  tl.store(O, k * 2147483647)
}

theorem fits : (touched "O" 3 0 0).ConstantsFit := by
  simp [touched, evalOp, IntType.i32, IntType.hi, IntType.lo]

theorem empty (M : TritonConfig) (s : BlockState) (m n : Nat) (h : n ≤ m) :
    ∃ t, execR M.model (touched "O" 3 m n).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [touched, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model,
    ComparableDType.lt, Nat.not_lt.mpr h, NumericDType.mul]

theorem nonempty (s : BlockState) :
    ∃ t, execR TritonConfig.default.model (touched "O" 3 3 4).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 2147483645 := by
  kernel_simp [touched, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model,
    MachineModel.LoopEnds, IntMode.LoopEnds, IntCheck.fitAll, IntCheck.fit, IntType.i32, IntType.hi, IntType.lo]
  rw [stepForRangeAuxR]
  kernel_simp [stepStmtsR, stepStmtR, evalOpR, BlockState.setReg, IntCheck.fitAll, IntCheck.fit,
    IntType.i32, IntType.hi, IntType.lo, NumericDType.mul, IntType.wrap_def, Tile.bop]
  rw [stepForRangeAuxR]
  norm_num [BlockState.setReg, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped,
    BlockState.writeMemTyped, NumericDType.mul, IntType.wrap_def, IntType.hi, IntType.lo, Tile.bop]

def down (O : RegionName) (k m n : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(m, n, -2):
    k = i
  tl.store(O, k * 2147483647)
}

theorem emptyDown (M : TritonConfig) (s : BlockState) (m n : Nat) (h : m ≤ n) :
    ∃ t, execR M.model (down "O" 3 m n).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [down, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model,
    ComparableDType.lt, Nat.not_lt.mpr h, NumericDType.mul]

def single (O : RegionName) (k : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(0):
    k = i
  tl.store(O, k * 2147483647)
}

def plain (O : RegionName) (k : Nat) : ComputeKernel := triton (O : *i64) {
  tl.store(O, k * 2147483647)
}

example (O : RegionName) (k : Nat) : single O k = plain O k := rfl

def sig : CallSignature where
  pointers := [("O", .i64)]
  constexpr := ["k", "n"]
  writePorts := ["O"]

def call (O : RegionName) (k n : Nat) : ComputeKernel :=
  with_triton_call sig call_args [] in triton {
    for i in tl.static_range(n):
        k = i
    tl.store(O, k * 2147483647)
  }

theorem emptyCall (M : TritonConfig) (s : BlockState) :
    ∃ t, execR M.model (call "O" 3 0).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [call, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model, NumericDType.mul]

/-- The test for entering the loop reads the original argument. -/
def useBound (O : RegionName) (k : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(k, 3, 2):
    k = i
  tl.store(O, k * 2147483647)
}

theorem emptyBound (M : TritonConfig) (s : BlockState) :
    ∃ t, execR M.model (useBound "O" 3).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [useBound, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model, NumericDType.mul]

/-- Unrolling the outer loop must leave the empty inner loop harmless. -/
def nested (O : RegionName) (k n : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(1):
    for j in tl.static_range(n):
      k = j
  tl.store(O, k * 2147483647)
}

theorem nestedEmpty (M : TritonConfig) (s : BlockState) :
    ∃ t, execR M.model (nested "O" 3 0).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [nested, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model, NumericDType.mul]

/-- The first iteration reads a constexpr until the assignment. -/
def firstRead (O : RegionName) (k : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(1):
    if i == 0:
      tl.store(O, k * 2147483647)
      k = i
}

theorem beforeAssignment (M : TritonConfig) (s : BlockState) :
    ∃ t, execR M.model (firstRead "O" 3).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 6442450941 := by
  cases M <;> kernel_simp [firstRead, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model,
    NumericDType.mul, IntCheck.fitAll, IntCheck.fit, IntType.i32, IntType.hi, IntType.lo]

/-- error: `k` is a constexpr argument that this loop may read before assigning it or leave unchanged. Use a literal range of at most 64 iterations or assign `k` before the loop -/
#guard_msgs (error) in
example (O : RegionName) (k m n : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(m):
    for j in tl.static_range(n):
      k = j
  tl.store(O, k * 2147483647)
}

/-- error: tl.static_range: the step must not be zero (Python rejects range() with a zero step) -/
#guard_msgs (error) in
example (O : RegionName) (k : Nat) : ComputeKernel := triton (O : *i64) {
  for i in tl.static_range(1, 1, 0):
    k = i
  tl.store(O, k)
}

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.StaticRangeParameters
