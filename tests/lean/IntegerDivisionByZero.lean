import VeriTile.Triton

/-! An integer `//` or `%` by zero has no value. Triton 3.7.1 lowers them to
LLVM `sdiv`, `udiv`, `srem`, `urem`, undefined for a zero divisor, and stores
`poison` for `x // 0` ("integer division and remainder: the LLVM instruction"
in `experiments/floating_point/triton_source_facts/report.txt`). The divisor
is therefore `Op.natRequire` / `Op.intRequire`: it exists only when nonzero.
A nonzero literal divisor carries no condition. A division of two values
Python computes before compilation has its condition at the kernel entry. A signed runtime quotient
is also an undefined result outside its type, -2^31 // -1 (see
`IntegerOverflow`). -/
namespace VeriTile.Tests.IntegerDivisionByZero
open VeriTile.Triton

abbrev pid : Op .nat [] := .ref .nat [] "pid"
abbrev x : Op .int [] := .ref .int [] "x"

/-- A natural divisor that must be nonzero. -/
abbrev nonzero (d : Op .nat []) : Op .nat [] :=
  .natRequire (.ne .nat .nil d (.constNat 0)) d

def divisions (I : RegionName) (N B : Nat) : ComputeKernel := triton (I : *i32) {
  pid = tl.program_id(0)
  x = tl.load(I)
  a = pid // 4
  b = pid // B
  c = pid % B
  d = x // x
  e = x % 3
  f = N // B
  h = tl.cdiv(pid, B)
}

example (I : RegionName) (N B : Nat) :
    (divisions I N B).surfaceBody.take 3 = [
      .ifThen (.lt .nat .nil (.natRequire
        (.constBool (decide (¬ B = 0 ∧ N / B ≤ 18446744073709551615 ∧ B ≤ 2147483647)))
        (.constNat 1)) (.constNat 0)) [],
      .assign .nat [] "pid" (.alg (.programId 0)),
      .assign .int [] "x" (.alg (.load .int (.region (Region.cast I) (.constNat 0)) .none))] := rfl

example (I : RegionName) (N B : Nat) :
    ((divisions I N B).surfaceBody.drop 3).map (fun
      | .assign .nat [] _ (.alg e) => some (Sum.inl e)
      | .assign .int [] _ (.alg e) => some (Sum.inr e)
      | _ => none) =
      [some (.inl (Op.tritonDiv .nat .nil pid (.constNat 4))),
       some (.inl (Op.tritonDiv .nat .nil pid
         (nonzero (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat B))))),
       some (.inl (Op.tritonMod .nat .nil pid
         (nonzero (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat B))))),
       some (.inr (.intFit ⟨IntType.i32, FitKind.undefined⟩
         (Op.tritonDiv .int .nil x (.intRequire (.ne .int .nil x (.constInt 0)) x)))),
       some (.inr (Op.tritonMod .int .nil x (.constInt 3))),
       some (.inl (.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.tritonDiv .nat .nil (.constNat N) (.constNat B)))),
       some (.inr (Op.tritonDiv .int .nil (.intFit IntType.i32 (.add .int .nil (.castNatToInt pid)
           (.sub .int .nil (.castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat B)))
             (.constInt 1))))
         (.intRequire (.ne .int .nil
             (.castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat B))) (.constInt 0))
           (.castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat B))))))] := rfl

/-- The explicit cast makes this tensor division even though both
operands lower to constants. -/
def castNumerator (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.cast(7, tl.int64) // n)
}

example (L : RegionName) (s : BlockState) : exec (castNumerator L 0).toAlgKernel s = none := by
  simp [castNumerator, exec, stepStmts, stepStmt, evalOp, TileShape.allIndices, Tile.cop]

example (L : RegionName) (s : BlockState) : (exec (castNumerator L 2).toAlgKernel s).isSome = Bool.true := by
  simp [castNumerator, exec, stepStmts, stepStmt, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

/-- The backend sees constant tensor division before a runtime branch
can skip it. The same holds if a local name carries the constant. -/
def underPid (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cast(7, tl.int64) // n)
}

def localRemainder (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(7, tl.int64)
  if tl.program_id(0) > 0:
      tl.store(O, x % n)
}

def castDivisor (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(n, tl.int32))
}

def ceiling (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cdiv(tl.cast(7, tl.int64), n))
}

example (s : BlockState) : exec (underPid "O" 0).toAlgKernel s = none := by
  simp [underPid, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (localRemainder "O" 0).toAlgKernel s = none := by
  simp [localRemainder, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (castDivisor "O" 0).toAlgKernel s = none := by
  simp [castDivisor, exec, stepStmts, stepStmt, evalOp]

-- The cast can also turn a nonzero divisor into a zero tensor.
example (s : BlockState) : exec (castDivisor "O" 4294967296).toAlgKernel s = none := by
  simp [castDivisor, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (ceiling "O" 0).toAlgKernel s = none := by
  simp [ceiling, exec, stepStmts, stepStmt, evalOp]

/-- A constexpr branch can remove the operation at compile time. A cast
of a program id still has a runtime operand. -/
def underConst (O : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (O : *i64) {
  if b:
      tl.store(O, tl.cast(7, tl.int64) // n)
}

def fromPid (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cast(tl.program_id(0), tl.int64) // n)
}

example (s : BlockState) : exec (underConst "O" 0 Bool.false).toAlgKernel s = some s := by
  simp [underConst, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) (hp : s.pids 0 = 0) : exec (fromPid "O" 0).toAlgKernel s = some s := by
  simp [fromPid, exec, stepStmts, stepStmt, evalOp, hp]

/-- A nonzero literal divisor does not excuse a nested division. -/
def nested (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = 7
  if tl.program_id(0) > 0:
      tl.store(O, (x // n) % 2)
}

example (s : BlockState) : exec (nested "O" 0).toAlgKernel s = none := by
  simp [nested, exec, stepStmts, stepStmt, evalOp]

/-- A runtime assignment replaces the constant in a local name. -/
def reassigned (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = 7
  x = tl.program_id(0)
  if tl.program_id(0) > 0:
      tl.store(O, x // n)
}

example (s : BlockState) (hp : s.pids 0 = 0) :
    (exec (reassigned "O" 0).toAlgKernel s).isSome = Bool.true := by
  simp [reassigned, exec, stepStmts, stepStmt, evalOp, hp]

/-- A zero divisor has no value; a nonzero divisor is itself. -/
example (s : BlockState) : evalOp (nonzero (.constNat 0)) s = none := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]
example (s : BlockState) : evalOp (nonzero (.constNat 4)) s = some (Tile.scalar 4) := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

end VeriTile.Tests.IntegerDivisionByZero
