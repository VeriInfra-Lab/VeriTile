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
  simp [castNumerator, exec, stepStmts, stepStmt, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

example (L : RegionName) (s : BlockState) : (exec (castNumerator L 2).toAlgKernel s).isSome = Bool.true := by
  simp [castNumerator, exec, stepStmts, stepStmt, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

/-- A zero divisor has no value; a nonzero divisor is itself. -/
example (s : BlockState) : evalOp (nonzero (.constNat 0)) s = none := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]
example (s : BlockState) : evalOp (nonzero (.constNat 4)) s = some (Tile.scalar 4) := by
  simp [nonzero, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ne]

end VeriTile.Tests.IntegerDivisionByZero
