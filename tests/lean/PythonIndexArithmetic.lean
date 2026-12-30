import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.PythonInteger

/-!
# Arithmetic on the index of `tl.static_range`

Triton 3.7.1 unrolls the loop, so Python evaluates the arithmetic on its index:
`//` rounds toward minus infinity, `%` has the sign of the divisor and no step
overflows. The meaning is the same for a loop that stays a loop, and the number
is checked where it meets a tensor. The accepted and the rejected kernels were
compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.PythonIndexArithmetic

/-! ## The value -/

/-- The iterations store -2, -1, -1 and 0. -/
def floorDivision (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(4):
      tl.store(L + i, (i - 3) // 2)
}

/-- `Op.floorDiv` on integers rounds toward minus infinity for a positive divisor. -/
example (L : RegionName) :
    (floorDivision L).surfaceBody = [.forLoop "i" 4 [.store .int [] (.region (Region.cast L) (.ref .nat [] "i"))
      (.alg (.floorDiv .int .nil
        (.sub .int .nil (.castNatToInt (.ref .nat [] "i")) (.constInt 3)) (.constInt 2)))
      .none]] := rfl

example : [(0 - 3) / 2, (1 - 3) / 2, (2 - 3) / 2, (3 - 3) / 2] = [-2, -1, -1, (0 : Int)] := by decide

/-- The iterations that are written out store the same numbers. -/
def floorDivisionUnrolled (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(L + i, (i - 3) // 2)
      if A == i:
          return
}

/-- A negative divisor and one that may be negative. -/
def signedDivisor (L : RegionName) (m : Int) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(4):
      tl.store(L, 5 // (i - 4))
      tl.store(L + 1, 5 % (i - 4))
      tl.store(L + 2, i // m)
}

/-- A constexpr name is a Python integer, also when nothing else stands in the expression. -/
def constexprNames (L : RegionName) (n : Nat) (m : Int) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(n):
      tl.store(L, (i - n) // 2)
      tl.store(L + 1, tl.cdiv(i - n, 3))
      tl.store(L + 2, m // 3)
}

/-- The last statement stores the floor of the quotient. -/
example (L : RegionName) (n : Nat) (m : Int) : ∃ body, (constexprNames L n m).surfaceBody = [.forLoop "i" n
    (body ++ [.store .int [] (.region (Region.cast L) (.constNat 2)) (.alg (.constInt (Int.fdiv m 3))) .none])] :=
  ⟨[_, _], rfl⟩

/-- The quotient and the remainder of two signed registers are Python's. -/
example (R : MachineModel) (a b : Op .int []) (s : BlockState) (x y : Int)
    (ha : evalOpR R a s = some (Tile.scalar x)) (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (Op.pythonDiv a b) s = some (Tile.scalar (x.fdiv y)) ∧
      evalOpR R (Op.pythonMod a b) s = some (Tile.scalar (x.fmod y)) :=
  ⟨evalOpR_pythonDiv R a b s x y ha hb, evalOpR_pythonMod R a b s x y ha hb⟩

/-- An intermediate value has no width: the number that meets `A` is 0. -/
def unboundedIntermediate (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(4):
      tl.store(L, A - (i * 1000000 * 1000 // 4000000000))
}

/-- The address is a natural number in every iteration. -/
def address (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(4):
      tl.store(L + (i - 3) % 4, i)
}

/-! ## The check where the number meets a tensor -/

/- The last iterations give numbers outside int32. -/
/-- error: Triton rejects `-` between int32 and the Python integer 3000000000: int32 holds only -2147483648 to 2147483647 -/
#guard_msgs (error) in
def outsideInt32 (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(4):
      tl.store(L, A - (i * 1000000 * 1000))
}

/-- error: Triton rejects `-` between int32 and the Python integer 3000000000: int32 holds only -2147483648 to 2147483647 -/
#guard_msgs (error) in
def outsideInt32Unrolled (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(4):
      tl.store(L, A - (i * 1000000 * 1000))
      if A == i:
          return
}

/- The loop has more iterations than the DSL writes out; Triton compiles this one
up to iteration 21. -/
/-- error: a number computed from the index of this `tl.static_range` loop does not fit the type of the tensor beside it in every iteration. Triton checks each iteration; the DSL writes out at most 64 iterations and cannot check a longer loop or one with a named count -/
#guard_msgs (error) in
def manyIterations (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(100):
      tl.store(L, A - (i * 1000000 * 100))
}

/- The first iteration gives -1. -/
/-- error: Triton rejects `+` between uint32 and the Python integer -1: a negative number cannot become uint32; cast one of them -/
#guard_msgs (error) in
def negativeBesideUnsigned (U : RegionName) (a : Int) : ComputeKernel := triton (U : *u32, A : i32 := a) {
  x = tl.load(U)
  for i in tl.static_range(1):
      x = x + (i - 1)
      if A == i:
          return
  tl.store(U, x)
}

/-- error: Triton rejects `+` between uint32 and the Python integer -1: a negative number cannot become uint32; cast one of them -/
#guard_msgs (error) in
def negativeBesideUnsignedKept (U : RegionName) : ComputeKernel := triton (U : *u32) {
  x = tl.load(U)
  for i in tl.static_range(1):
      x = x + (i - 1)
  tl.store(U, x)
}

/-- error: Triton rejects `+` between uint64 and the Python integer -1: a negative number cannot become uint64; cast one of them -/
#guard_msgs (error) in
def negativeBesideUInt64 (V : RegionName) (a : Int) : ComputeKernel := triton (V : *u64, A : i32 := a) {
  x = tl.load(V)
  for i in tl.static_range(1, 3):
      x = x + (i - 2)
      if A == i:
          return
  tl.store(V, x)
}

/-- Every iteration gives a natural number. -/
def naturalBesideUnsigned (U : RegionName) (a : Int) : ComputeKernel := triton (U : *u32, A : i32 := a) {
  x = tl.load(U)
  for i in tl.static_range(1, 3):
      x = x + (i - 1)
      if A == i:
          return
  tl.store(U, x)
}

/-- error: Triton rejects `//` between the Python integer 4 and the Python integer 0: division by zero -/
#guard_msgs (error) in
def divisionByZero (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(4):
      tl.store(L, 4 // (i - 2))
}

/-- error: Triton rejects `%` between the Python integer 2 and the Python integer 0: division by zero -/
#guard_msgs (error) in
def remainderByZero (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2, 5):
      for j in tl.static_range(2):
          tl.store(L, A - (i % j))
}

/-! ## What the index is in other places -/

/- An offset of `tl.rand` must be a tensor. -/
/-- error: Triton rejects a random function with offsets of the Python integer 0: it needs a tensor -/
#guard_msgs (error) in
def randomOffset (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(X, tl.rand(A, i))
}

/-- error: Triton rejects the change of `i` in this loop: it is the Python integer 0 before the loop and cannot change in it -/
#guard_msgs (error) in
def indexAssignedInLoop (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      k = 0
      while k < A:
          i = 7
          k += 1
      tl.store(L, i)
}

end VeriTile.Tests.PythonIndexArithmetic
