import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Meta.StatementAudit

/-!
# Every value on the right is computed before a target is assigned

`x = x[1], x[0]` swaps the two components of the tuple `x`: Python evaluates
the whole right side first. The same holds for the results of one call,
`a, c = tl.broadcast(c, a)` and `x, i = tl.max(x, …, return_indices=True)`.
Triton 3.7.1 compiles the accepted kernels below and stores the values proved
here, and it rejects the rejected ones.
-/

open VeriTile.Triton

namespace VeriTile.Tests.ValuesBeforeTargets

macro "kernel_simp" "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp [$ls,*, exec, shapeGuard, stepStmts, stepStmt, evalOp, Kernel.ShapesValid,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    NumericDType.add, NumericDType.mul, NumericDType.sub, TileShape.allIndices, Tile.bop, Tile.ptrAdd,
    Tile.ptrLanesValid_iff,
    Except.ok_bind_eq])

/-! ## A variable that holds a tuple -/

def swap (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = A, 2
  x = x[1], x[0]
  tl.store(L, x[0])
  tl.store(L + 1, x[1])
}

theorem swap_stores (A : Int) (s : BlockState) :
    ∃ t, exec (swap "L" A).toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 2 ∧ t.readMemValue .int "L" 1 = A := by
  kernel_simp [swap]

/-- With parentheses, three components, and one that is computed. -/
def rotate (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = (A, 2, 3)
  x = (x[2], x[0] + 1, x[1])
  tl.store(L, x[0])
  tl.store(L + 1, x[1])
  tl.store(L + 2, x[2])
}

theorem rotate_stores (A : Int) (s : BlockState) :
    ∃ t, exec (rotate "L" A).toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 3 ∧ t.readMemValue .int "L" 1 = A + 1 ∧
      t.readMemValue .int "L" 2 = 2 := by
  kernel_simp [rotate]

/-- In a branch. -/
def branch (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = (A, 2)
  if A > 1:
      x = (7, x[0])
  tl.store(L, x[1])
}

theorem branch_stores (A : Int) (hA : 1 < A) (s : BlockState) :
    ∃ t, exec (branch "L" A).toAlgKernel s = some t ∧ t.readMemValue .int "L" 0 = A := by
  kernel_simp [branch, hA]

/-- In a loop: three swaps, each with one more. -/
def loop (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = (A, 2)
  for i in range(3):
      x = (x[1], x[0] + 1)
  tl.store(L, x[0])
  tl.store(L + 1, x[1])
}

theorem loop_stores (A : Int) (s : BlockState) :
    ∃ t, exec (loop "L" A).toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 3 ∧ t.readMemValue .int "L" 1 = A + 2 := by
  kernel_simp [loop]
  exact Int.add_assoc A 1 1

/-- Pointers. -/
def pointers (L : RegionName) : ComputeKernel := triton (L : *i32) {
  p = (L, L + 1)
  p = (p[1], p[0])
  tl.store(p[0], 5)
  tl.store(p[1], 6)
}

theorem pointers_store (s : BlockState) :
    ∃ t, exec (pointers "L").toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 6 ∧ t.readMemValue .int "L" 1 = 5 := by
  kernel_simp [pointers]

/-- Below a call signature. -/
def signature : CallSignature where
  pointers := [("L", .i32)]
  writePorts := ["L"]

def called (L : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    x = (1, 2)
    x = (x[1], x[0])
    tl.store(L, x[0])
    tl.store(L + 1, x[1])
  }

theorem called_stores (s : BlockState) :
    ∃ t, exec (called "L").toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 2 ∧ t.readMemValue .int "L" 1 = 1 := by
  kernel_simp [called]

/-! ## The results of one call -/

def broadcast (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  a = tl.full([1], A, tl.int32)
  c = tl.full([1], 2, tl.int32)
  a, c = tl.broadcast(c, a)
  tl.store(L + tl.arange(0, 1), a)
  tl.store(L + 1 + tl.arange(0, 1), c)
}

theorem broadcast_stores (A : Int) (s : BlockState) :
    ∃ t, exec (broadcast "L" A).toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 2 ∧ t.readMemValue .int "L" 1 = A := by
  kernel_simp [broadcast, List.finRange_succ]

/-- The index is that of the tensor `x` before the assignment. -/
def maximum (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i32) {
  x = tl.load(X + tl.arange(0, 2))
  x, i = tl.max(x, axis=0, return_indices=True)
  tl.store(X, x)
  tl.store(L, i)
}

/-- Both reductions read the tensor `x`, and then `x` and `i` are assigned. -/
theorem maximum_term (X L : RegionName) :
    ∃ v p : String, v ≠ "x" ∧ p ≠ "x" ∧ ((maximum X L).toAlgKernel.body.drop 1).take 3 =
      [.ifThen (.constBool Bool.true)
        [.assign .real [] v (.indexedMaxValue .real (0 : Fin (List.length [2])) (.ref .real [2] "x")),
          .assign .nat [] p (.argMaxTyped .real (0 : Fin (List.length [2])) (.ref .real [2] "x") (some .fp32))],
        .assign .real [] "x" (.ref .real [] v), .assign .nat [] "i" (.ref .nat [] p)] := by
  refine ⟨_, _, ?_, ?_, rfl⟩ <;> decide

/-- The components of a tuple variable are bound in the same way. -/
def minimumPair (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i32) {
  x = (tl.load(X + tl.arange(0, 2)), 1)
  x = tl.min(x[0], axis=0, return_indices=True)
  tl.store(X, x[0])
  tl.store(L, x[1])
}

theorem minimumPair_term (X L : RegionName) :
    ∃ v p : String, v ≠ "__tuple_x_0" ∧ p ≠ "__tuple_x_0" ∧ ((minimumPair X L).toAlgKernel.body.drop 2).take 2 =
      [.assign .real [] "__tuple_x_0" (.ref .real [] v), .assign .nat [] "__tuple_x_1" (.ref .nat [] p)] := by
  refine ⟨_, _, ?_, ?_, rfl⟩ <;> decide

#axiomsClean swap_stores
#axiomsClean rotate_stores
#axiomsClean branch_stores
#axiomsClean loop_stores
#axiomsClean pointers_store
#axiomsClean called_stores
#axiomsClean broadcast_stores
#axiomsClean maximum_term
#axiomsClean minimumPair_term

/-! ## Terms that stay as they are

A component that reads itself, or one that is assigned later, holds nothing. -/

def inPlace (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = (A, A)
  x = (x[0] + x[1], x[1] + 1)
  tl.store(L, x[0] * x[1])
}

def inPlaceWritten (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  __tuple_x_0, __tuple_x_1 = A, A
  __tuple_x_0, __tuple_x_1 = __tuple_x_0 + __tuple_x_1, __tuple_x_1 + 1
  tl.store(L, __tuple_x_0 * __tuple_x_1)
}

example (L : RegionName) (A : Int) :
    (inPlace L A).surfaceBody = (inPlaceWritten L A).surfaceBody := rfl

/-! ## Rejected, as by Triton -/

/-- error: index out of range for the tuple `x` of 2 values -/
#guard_msgs (error) in
def outOfRange (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i32, A : i32 := A) {
  x = (A, 2)
  x = (x[1], x[2])
  tl.store(L, x[0])
}

/-- error: loop: `x[1]` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal of at most 64. Give it one type before the loop -/
#guard_msgs (error) in
def typesSwapInLoop (X L : RegionName) (A : Int) : ComputeKernel := triton (X : *fp32, L : *i32, A : i32 := A) {
  x = (A, tl.load(X))
  for i in range(3):
      x = (x[1], x[0])
  tl.store(L, x[0])
}

/-- error: if: `x[1]` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
def typesSwapInBranch (X L : RegionName) (A : Int) : ComputeKernel := triton (X : *fp32, L : *i32, A : i32 := A) {
  x = (A, tl.load(X))
  if A > 1:
      x = (x[1], x[0])
  tl.store(L, x[0])
}

/-- error: loop: `p[1]` is pointer<int32> before the loop and pointer<fp32> after its body; Triton rejects that in a `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal -/
#guard_msgs (error) in
def pointerTypesSwapInLoop (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i32) {
  p = (X, L)
  for i in range(3):
      p = (p[1], p[0])
  tl.store(p[0], 1)
}

end VeriTile.Tests.ValuesBeforeTargets
