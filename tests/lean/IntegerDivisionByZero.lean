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

/-- error: integer tensor division or remainder by a constant zero -/
#guard_msgs in
def literalZero (O : RegionName) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(256, tl.int8), tl.int64))
}

/-- Triton 3.7.1 rejects the constant zero even when the program skips the
store. The widening cast sees the signed byte left by the first cast. -/
def widenByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(n, tl.int8), tl.int64))
}

example (M : TritonConfig) (s : BlockState) :
    execR M.model (widenByte "O" 256).toAlgKernel s = none := by
  cases M <;> simp [widenByte, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

example (s : BlockState) : exec (widenByte "O" 0).toAlgKernel s = none := by
  simp [widenByte, exec, stepStmts, stepStmt, evalOp]

-- 258 becomes 2 and 254 becomes -2. Check the actual stored quotient.
example (s : BlockState) (hp : s.pids 0 = 1) :
    (exec (widenByte "O" 258).toAlgKernel s).map (fun t => t.readMemValue .int "O" 0) = some 3 := by
  simp [widenByte, exec, stepStmts, stepStmt, evalOp, hp]
  exact ⟨_, rfl, rfl⟩

example (s : BlockState) (hp : s.pids 0 = 1) :
    (exec (widenByte "O" 254).toAlgKernel s).map (fun t => t.readMemValue .int "O" 0) = some (-3) := by
  simp [widenByte, exec, stepStmts, stepStmt, evalOp, hp]
  exact ⟨_, rfl, rfl⟩

-- A constant numerator also triggers the compile-time check.
def widenNumerator (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cast(tl.cast(7, tl.int32), tl.int64) // n)
}

example (s : BlockState) : exec (widenNumerator "O" 0).toAlgKernel s = none := by
  simp [widenNumerator, exec, stepStmts, stepStmt, evalOp]

/-- The constant can reach another cast through an assignment or a method. -/
def recastLocal (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = 7
  if tl.program_id(0) > 0:
      tl.store(O, tl.cast(x, tl.int64) // n)
}

def byteRemainder (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 % x.to(tl.int64))
}

def byteCeiling (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cdiv(7, tl.cast(tl.cast(tl.cast(n, tl.int16), tl.uint8), tl.int64)))
}

example (s : BlockState) : exec (recastLocal "O" 0).toAlgKernel s = none := by
  simp [recastLocal, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (byteRemainder "O" 256).toAlgKernel s = none := by
  simp [byteRemainder, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) : exec (byteCeiling "O" 256).toAlgKernel s = none := by
  simp [byteCeiling, exec, stepStmts, stepStmt, evalOp]

/-- int1 tests whether its input is nonzero, including even integers. -/
def widenBool (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(n, tl.int1), tl.int64))
}

example (s : BlockState) : exec (widenBool "O" 0).toAlgKernel s = none := by
  simp [widenBool, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) (hp : s.pids 0 = 1) :
    (exec (widenBool "O" 256).toAlgKernel s).map (fun t => t.readMemValue .int "O" 0) = some 7 := by
  simp [widenBool, exec, stepStmts, stepStmt, evalOp, hp]
  rfl

-- The same nonzero input becomes false if it first passes through int8.
def byteBool (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(tl.cast(n, tl.int8), tl.int1), tl.int64))
}

example (s : BlockState) : exec (byteBool "O" 256).toAlgKernel s = none := by
  simp [byteBool, exec, stepStmts, stepStmt, evalOp]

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

def excludedByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if n != 256:
      tl.store(O, 7 // tl.cast(tl.cast(n, tl.int8), tl.int64))
}

def runtimeByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, tl.cast(tl.cast(tl.program_id(0), tl.int8), tl.int64) // n)
}

example (s : BlockState) : exec (excludedByte "O" 256).toAlgKernel s = some s := by
  simp [excludedByte, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) (hp : s.pids 0 = 0) :
    exec (runtimeByte "O" 0).toAlgKernel s = some s := by
  simp [runtimeByte, exec, stepStmts, stepStmt, evalOp, hp]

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

/-- Tuple assignment must give the same check as separate assignments.
The check applies even to a program that does not enter the branch. -/
def pairDivisor (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x, y = tl.cast(n, tl.int8), 1
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

example (M : TritonConfig) (s : BlockState) :
    execR M.model (pairDivisor "O" 256).toAlgKernel s = none := by
  cases M <;> simp [pairDivisor, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

/-- Narrow before adding. For n = 255 the divisor is -1 + 1. -/
def bytePlusOne (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // (tl.cast(n, tl.int8) + 1))
}

example (M : TritonConfig) (s : BlockState) :
    execR M.model (bytePlusOne "O" 255).toAlgKernel s = none := by
  cases M <;> simp [bytePlusOne, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

example (s : BlockState) (hp : s.pids 0 = 1) :
    (exec (bytePlusOne "O" 254).toAlgKernel s).map (fun t => t.readMemValue .int "O" 0) = some (-7) := by
  simp [bytePlusOne, exec, stepStmts, stepStmt, evalOp, hp]
  exact ⟨_, rfl, rfl⟩

/-- The numerator stays constant through arithmetic as well. -/
def computedNumerator (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = 7
  if tl.program_id(0) > 0:
      tl.store(O, -(x + 1) % n)
}

example (s : BlockState) : exec (computedNumerator "O" 0).toAlgKernel s = none := by
  simp [computedNumerator, exec, stepStmts, stepStmt, evalOp]

/-- Repeating a conversion on one arm preserves the constant at the join. -/
def joinedByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

example (M : TritonConfig) (s : BlockState) :
    execR M.model (joinedByte "O" 256).toAlgKernel s = none := by
  cases M <;> simp [joinedByte, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

/-- The two operands of the join need not have identical syntax. -/
def specializedByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) == 2:
      x = tl.cast(0, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

example (s : BlockState) : exec (specializedByte "O" 256).toAlgKernel s = none := by
  simp [specializedByte, exec, stepStmts, stepStmt, evalOp]

example (s : BlockState) (hp : s.pids 0 = 0) :
    (exec (specializedByte "O" 2).toAlgKernel s).isSome = Bool.true := by
  simp [specializedByte, exec, stepStmts, stepStmt, evalOp, hp]

-- At n = 2 this fails during compilation on sm_89. Even when the
-- other arm has a nonzero value, only zero can reach the division.
/-- error: integer tensor division or remainder by a constant zero -/
#guard_msgs in
def repeatedZero (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(0, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

-- The middle test only replaces x on the false arm.
/-- error: integer tensor division or remainder by a constant zero -/
#guard_msgs in
def keptZero (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(0, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O + 1, 1)
  else:
      x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

/-- When the selected arm depends on n, check that arm after narrowing.
The other arm cannot rescue a zero, even for program 0. -/
def repeatedByte (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(O, 7 // x.to(tl.int64))
}

example (M : TritonConfig) (s : BlockState) :
    execR M.model (repeatedByte "O" 256).toAlgKernel s = none := by
  cases M <;> simp [repeatedByte, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model]

example (s : BlockState) (hp : s.pids 0 = 1) :
    (exec (repeatedByte "O" 254).toAlgKernel s).map (fun t => t.readMemValue .int "O" 0) = some (-3) := by
  simp [repeatedByte, exec, stepStmts, stepStmt, evalOp, hp]
  exact ⟨_, rfl, rfl⟩

/-- error: the DSL does not support a constant integer tensor division or remainder whose divisor was converted from a float -/
#guard_msgs in
def floatDivisor (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(n, tl.float32), tl.int64))
}

-- A runtime value converted through a float is still a runtime operand.
def runtimeFloat (O : RegionName) : ComputeKernel := triton (O : *i64) {
  if tl.program_id(0) > 0:
      tl.store(O, 7 // tl.cast(tl.cast(tl.program_id(0), tl.float32), tl.int64))
}

example (s : BlockState) (hp : s.pids 0 = 0) :
    exec (runtimeFloat "O").toAlgKernel s = some s := by
  simp [runtimeFloat, exec, stepStmts, stepStmt, evalOp, hp]

/-- A zero divisor has no value; a nonzero divisor is itself. -/
example (s : BlockState) : evalOp (nonzero (.constNat 0)) s = none := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]
example (s : BlockState) : evalOp (nonzero (.constNat 4)) s = some (Tile.scalar 4) := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

end VeriTile.Tests.IntegerDivisionByZero
