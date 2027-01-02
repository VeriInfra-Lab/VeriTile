import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Semantics.Integer

/-! An integer `//`, `%` or `tl.cdiv` by a runtime argument of the call has no
value where the argument is zero, as in a kernel that declares the argument
itself (`IntegerDivisionByZero`). The argument is a tensor in Triton and not a
number that Python knows, so the division is an LLVM instruction. The same
holds for a tensor of `tl.full`. The division of two constexpr integers is
Python's own. Its condition applies before the first statement. -/
namespace VeriTile.Tests.RuntimeArgumentDivision
open VeriTile.Triton
set_option linter.unusedVariables false

def signature : CallSignature where
  pointers := [("I", .i32)]
  scalars := [("A", .i32), ("W", .i64)]
  constexpr := ["n", "m"]

abbrev nonzeroInt {shape : TileShape} (bc : Broadcast shape [] shape) (d : Op .int shape) : Op .int shape :=
  .intRequire (.ne .int bc d (.constInt 0)) d
abbrev nonzeroNat (d : Op .nat []) : Op .nat [] := .natRequire (.ne .nat .nil d (.constNat 0)) d
abbrev fits (t : IntType) {shape : TileShape} (q : Op .int shape) : Op .int shape :=
  .intFit ⟨t, FitKind.undefined⟩ q

/-! ## The terms -/

def signed (I : RegionName) (A W : Int) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    a = 7 // A
    b = W % A
    c = tl.cdiv(W, A)
    d = 7 // tl.full([2], A, tl.int32)
    e = A // n
    f = tl.full([2], 7, tl.int32) // n
    g = n // m
    h = A // 3
  }

example (I : RegionName) (A W : Int) (n m : Nat) : (signed I A W n m).surfaceBody = [
    .ifThen (.lt .nat .nil (.natRequire
      (.constBool (decide (n ≤ 2147483647 ∧ ¬ m = 0 ∧ n / m ≤ 18446744073709551615)))
      (.constNat 1)) (.constNat 0)) [],
    .assign .int [] "a" (.alg (fits .i32 (Op.truncDiv .nil (.constInt 7) (nonzeroInt .nil (.constInt A))))),
    .assign .int [] "b" (.alg (.intRequire
      (.ge .int .nil (fits .i64 (Op.truncDiv .nil (.constInt W) (.constInt A)))
        (Op.truncDiv .nil (.constInt W) (.constInt A)))
      (Op.truncMod .nil (.constInt W) (nonzeroInt .nil (.constInt A))))),
    .assign .int [] "c" (.alg (fits .i64 (Op.tritonDiv .int .nil
      (.intFit IntType.i64 (.add .int .nil (.constInt W)
        (.intFit IntType.i64 (.sub .int .nil (.constInt A) (.constInt 1)))))
      (nonzeroInt .nil (.constInt A))))),
    .assign .int [2] "d" (.alg (fits .i32 (Op.tritonDiv .int .scalarL (.constInt 7)
      (nonzeroInt .scalarR (.full [2] (.constInt A)))))),
    .assign .int [] "e" (.alg (Op.truncDiv .nil (.constInt A)
      (nonzeroInt .nil (fits .i32 (.constInt (Int.ofNat n)))))),
    .assign .int [2] "f" (.alg (Op.tritonDiv .int .scalarR (.full [2] (.constInt 7))
      (nonzeroInt .nil (.castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat n)))))),
    -- Python divides two constexpr integers.
    .assign .nat [] "g" (.alg (.natFit ⟨IntType.i32, FitKind.undefined⟩
      (Op.tritonDiv .nat .nil (.constNat n) (.constNat m)))),
    .assign .int [] "h" (.alg (Op.truncDiv .nil (.constInt A) (.constInt 3)))] := rfl

/-- An argument given as a natural number, in an address and in a loop bound.
The loop keeps the form it has for any computed bound. -/
def places (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    y = tl.load(I + 6 // A)
    for i in range(5 % A, 12 // A):
        y += i
  }

example (I : RegionName) (A W n m : Nat) : (places I A W n m).surfaceBody = [
    .assign .int [] "y" (.alg (.load .int (.region (Region.cast I)
      (Op.tritonDiv .nat .nil (.constNat 6) (nonzeroNat (.constNat A)))) .none)),
    .forRangeDyn "i" (.mod .nat .nil (.constNat 5) (nonzeroNat (.constNat A)))
      (.floorDiv .nat .nil (.constNat 12) (nonzeroNat (.constNat A))) (.constNat 1)
      [.assign .int [] "y" (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "y")
        (.castNatToInt (.ref .nat [] "i")))))]] := rfl

/-- `tl.cdiv` in a loop bound, and quotients as the lengths of a block pointer.
They are signed expressions with the condition, not natural numbers of Lean. -/
def bounds (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    for i in range(tl.cdiv(9, A)):
        r = i
    for i in range(tl.cdiv(9, n)):
        r = i
    p = tl.make_block_ptr(I, shape=(8 // A,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  }

example (I : RegionName) (A W n m : Nat) : (bounds I A W n m).surfaceBody = [
    .ifThen (.lt .nat .nil (.natRequire
      (.boolAnd .nil (.ne .nat .nil (.constNat n) (.constNat 0))
        (.constBool (decide (Int.ofNat ((9 + n - 1) / n) ≤ 18446744073709551615))))
      (.constNat 1)) (.constNat 0)) [],
    .forRangeInt "i" (.constInt 0) (Op.tritonDiv .int .nil
        (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.constNat 9))
          (.intFit IntType.i32 (.sub .int .nil (.castNatToInt (.constNat A)) (.constInt 1)))))
        (nonzeroInt .nil (.castNatToInt (.constNat A)))) (.constNat 1)
      [.assign .int [] "r" (.alg (.ref .int [] "i"))],
    -- Python computes a bound of constexpr integers.
    .forLoop "i" ((9 + n - 1) / n) [.assign .nat [] "r" (.alg (.ref .nat [] "i"))],
    .assign .blockPtr [4] "p" (.alg (.makeBlockPtrDynShape I (.castNatToInt (.constNat 0))
      [.castNatToInt (Op.tritonDiv .nat .nil (.constNat 8) (nonzeroNat (.constNat A)))]
      [4] [.castNatToInt (.constNat 1)] [.castNatToInt (.constNat 0)]))] := rfl

/-- A runtime argument in the shape and the strides of a block pointer is a
tensor, whose arithmetic is checked. -/
def blockPointer (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    p = tl.make_block_ptr(I, shape=(A,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  }

example (I : RegionName) (A W n m : Nat) : (blockPointer I A W n m).surfaceBody = [
    .assign .blockPtr [4] "p" (.alg (.makeBlockPtrDynShape I (.castNatToInt (.constNat 0))
      [.castNatToInt (.constNat A)] [4] [.castNatToInt (.constNat 1)] [.castNatToInt (.constNat 0)]))] := rfl

/-- `~A`, and a seed of the type that the signature states. -/
def typed (I : RegionName) (A W : Nat) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    a = ~A
    b = 7 // ~A
    c = tl.rand(A, tl.arange(0, 4))
    d = tl.rand(W, tl.arange(0, 4))
  }

example (I : RegionName) (A W n m : Nat) : (typed I A W n m).surfaceBody.head? =
    some (.assign .int [] "a" (.alg (.sub .int .nil
      (.sub .int .nil (.constInt 0) (.intToSigned 32 (.castNatToInt (.constNat A)))) (.constInt 1)))) := rfl

/-- `~` of a choice between nonnegative numbers is the signed `~`. -/
def complements (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    tl.store(I, ~max(A, 2))
    tl.store(I, ~min(A, 2))
    tl.store(I, ~tl.maximum(A, 2))
    tl.store(I, ~tl.minimum(A, 2))
    tl.store(I, ~(A if n > 0 else 3))
    tl.store(I, ~tl.where(A > 0, A, 2))
  }

/- Triton needs a length, a count and an axis when it compiles the kernel. -/
/-- error: `A` is int32, and Triton needs this value while it compiles the kernel -/
#guard_msgs in
def plainLength (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    x = tl.zeros([A], tl.int32)
  }

/-- error: `A` is int32, and Triton needs this value while it compiles the kernel -/
#guard_msgs in
def programAxis (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    x = tl.program_id(A)
  }

/-- error: tl.static_range: Triton needs this number when it compiles the kernel, and a runtime argument is known only at the launch -/
#guard_msgs in
def count (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    for s in tl.static_range(A):
        x = s
  }

/- An assignment to the argument leaves a tensor in its name. -/
/-- error: tl.static_range: Triton needs this number when it compiles the kernel, and a runtime argument is known only at the launch -/
#guard_msgs in
def assignedCount (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    A = 4
    for s in tl.static_range(A):
        x = s
  }

/-- error: Triton rejects tl.arange from the Python integer 0 to int32: both ends must be Python integers -/
#guard_msgs in
def length (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    x = tl.arange(0, 8 // A)
  }

/-! ## The values -/

def quotient (I : RegionName) (A W : Int) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton { r = 7 // A }
def remainder (I : RegionName) (A W : Int) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton { r = W % A }
def ceiling (I : RegionName) (A W : Int) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton { r = tl.cdiv(W, A) }
def ceilingBound (I : RegionName) (A W n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    for i in range(tl.cdiv(9, A)):
        r = i
  }
def bound (I : RegionName) (A W : Int) (n m : Nat) : ComputeKernel :=
  with_triton_call signature call_args [A := A, W := W] in triton {
    for i in range(0, 12 // A):
        r = i
  }

noncomputable def run (k : ComputeKernel) (s : BlockState) : Option BlockState :=
  k.toAlgorithm?.toOption.bind fun a => VeriTile.Triton.exec a s

/-- The call signature specializes all three forms of `range` to natural
bounds. Python must evaluate the original divisions, even for an empty loop. -/
def countSignature : CallSignature where
  pointers := [("O", .i32)]
  constexpr := ["K", "BK"]

def stopOnly (O : RegionName) (K BK : Nat) : ComputeKernel :=
  with_triton_call countSignature call_args [] in triton {
    for k in range(tl.cdiv(K, BK)):
        tl.store(O + k, 5)
  }

def startStop (O : RegionName) (K BK : Nat) : ComputeKernel :=
  with_triton_call countSignature call_args [] in triton {
    for k in range(tl.cdiv(K, BK), 0):
        tl.store(O + k, 5)
  }

def withStep (O : RegionName) (K BK : Nat) : ComputeKernel :=
  with_triton_call countSignature call_args [] in triton {
    for k in range(0, 0, tl.cdiv(K, BK)):
        tl.store(O + k, 5)
  }

def optionalStop (O : RegionName) (K BK : Nat) : ComputeKernel :=
  with_triton_call countSignature call_args [] in triton {
    if K > 0:
        for k in range(0, tl.cdiv(K, BK)):
            tl.store(O + k, 5)
  }

example (s : BlockState) : exec (stopOnly "O" 7 0).toAlgKernel s = none := by
  simp [stopOnly, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (startStop "O" 7 0).toAlgKernel s = none := by
  simp [startStop, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (withStep "O" 7 0).toAlgKernel s = none := by
  simp [withStep, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (optionalStop "O" 7 0).toAlgKernel s = none := by
  simp [optionalStop, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (optionalStop "O" 0 0).toAlgKernel s = some s := by
  simp [optionalStop, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (stopOnly "O" 0 2).toAlgKernel s = some s := by
  simp [stopOnly, exec, stepStmts, stepStmt, evalOp]

/-- No division by a zero argument has a run. -/
theorem no_run_at_zero (I : RegionName) (W : Int) (w n m : Nat) (s : BlockState) :
    run (quotient I 0 W n m) s = none ∧ run (remainder I 0 W n m) s = none ∧
      run (ceiling I 0 W n m) s = none ∧ run (bound I 0 W n m) s = none ∧
      run (ceilingBound I 0 w n m) s = none := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [run, quotient, remainder, ceiling, bound, ceilingBound, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      Except.bind, Except.toOption, bind, VeriTile.Triton.exec, stepStmts, stepStmt, evalOp,
      Tile.bop, Tile.cop, ComparableDType.ne, TileShape.allIndices]

/-- A division by a nonzero argument keeps its value. -/
theorem quotient_run (I : RegionName) (A W : Int) (n m : Nat) (hA : A ≠ 0) (s : BlockState) :
    (run (quotient I A W n m) s).bind (·.regs .int [] "r") = some (Tile.scalar ((7 : Int).tdiv A)) := by
  simp only [run, quotient, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, Except.bind, Except.toOption, bind,
    Option.bind_some, VeriTile.Triton.exec]
  simp only [stepStmts, stepStmt, evalOp, eval_truncDiv]
  simp [BlockState.setReg, Tile.bop, Tile.scalar, -Tile.scalar_eta, TileShape.allIndices, Tile.cop,
    ComparableDType.ne, hA]

end VeriTile.Tests.RuntimeArgumentDivision
