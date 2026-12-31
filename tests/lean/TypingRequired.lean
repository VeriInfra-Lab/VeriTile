import VeriTile.Triton
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions

/-! A kernel that Triton 3.7.1 rejects for some values of its constexprs only
(`DSL/Typing/Required.lean`). It is accepted, begins with the condition of the other values, and
has no execution where the condition is false. -/

set_option linter.unusedVariables false

namespace VeriTile.Tests.TypingRequired
open VeriTile.Triton

/-- The first statement of such a kernel. -/
def requires (condition : Op .bool []) : ComputeStmt :=
  .ifThen (.lt .nat .nil (.natRequire condition (.constNat 1)) (.constNat 0)) []

/-! ## No execution for exactly these values -/

/-- `b and A > 0` is the constant `False` for `b = False`, and else a tensor. Triton rejects the
kernel in the second case, where `x` holds a tuple before the `if` and a number after it. -/
def tupleBeforeIf (L : RegionName) (b : Bool) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = (A, 2)
  if b and A > 0:
      x = 3
  tl.store(L, 1)
}

example (L : RegionName) (b : Bool) (a : Int) :
    (tupleBeforeIf L b a).surfaceBody.head? = some (requires (.boolNot (.constBool b))) := rfl

/-- In the semantics of the equivalence proofs, the condition changes nothing where it holds. -/
example {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) (rest : List ComputeStmt) (s : FP.Structural.State α) :
    FP.Structural.run M (requires (.boolNot (.constBool Bool.false)) :: rest) s = FP.Structural.run M rest s := by
  simp [requires, FP.Structural.run, FP.Structural.step, FP.Structural.evalOp_unfold,
    FP.Structural.natLt]

/-- There is no execution where it does not. -/
example {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) (rest : List ComputeStmt) (s : FP.Structural.State α) :
    FP.Structural.run M (requires (.boolNot (.constBool Bool.true)) :: rest) s = none := by
  simp [requires, FP.Structural.run, FP.Structural.step, FP.Structural.evalOp_unfold,
    FP.Structural.natLt]

/-- Where the condition is false, no launch has an execution. -/
theorem noExecution (L : RegionName) (a : Int) (s : BlockState) :
    exec (tupleBeforeIf L Bool.true a).toAlgKernel s = none := by
  simp [tupleBeforeIf, exec, stepStmts, stepStmt, evalOp]

/-- A kernel that Triton compiles for all values has no condition. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) { tl.store(L, n) } : ComputeKernel).surfaceBody.length = 1 := rfl

/-! ## The forms of the condition -/

example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      if n > 3 and n < 9:
          tl.store(L, 1.5 & 1)
    } : ComputeKernel).surfaceBody = [requires
      (.boolOr .nil (.le .nat .nil (.constNat n) (.constNat 3)) (.ge .nat .nil (.constNat n) (.constNat 9)))] := rfl

example (L : RegionName) (r : ℝ) (k : Int) : ComputeKernel := triton (L : *i64) {
  if r and k % 3 == 1:
      tl.store(L, 1.5 & 1)
}

example (L : RegionName) (mode : String) :
    (triton (L : *i64) {
      if mode == "max":
          tl.store(L, 1.5 & 1)
    } : ComputeKernel).surfaceBody.head? = some (requires (.boolNot (.constBool (mode == "max")))) := rfl

/-- The backend of Triton has no cast from fp64 to an 8-bit float. The condition asks for the dtype. -/
example (d : FloatDType) (X Z : RegionName) :
    (with_triton_signature ({ pointers := [("Z", .fp32)], floatingPointers := [("X", d)] } : CallSignature) in triton {
      x = tl.load(Z)
      x = x.to(tl.float64)
      x = x.to(X.dtype.element_ty)
      tl.store(X, x)
    } : ComputeKernel).surfaceBody.head? = some (requires
      (.constBool ([FloatDType.real, .fp32, .fp16, .bf16].contains d))) := rfl

/-! ## Values that fail only together -/

/-- error: Triton rejects tl.static_assert of the Python bool `b`: the test is false. This is so if `b` is false; Triton rejects the kernel in every other case too -/
#guard_msgs in
example (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  tl.static_assert(b)
  tl.static_assert(not b)
  tl.store(L, 1)
}

/-- error: `p` is not defined on every path to this place. This is so if `q - (q + 3)` is at least 0. The DSL lowers one kernel for every value of the constexprs, so give the name a value on every path -/
#guard_msgs in
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for q in tl.static_range(n):
      pass
  for p in tl.static_range(q, q + 3):
      pass
  tl.store(L, A + p * 5)
}

/-- A `tl.static_assert` that every run comes to is the condition itself. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      tl.static_assert(n < 5)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.length = 2 := rfl

/-- Triton evaluates this one also where the program does not come to it. -/
example (L : RegionName) (n : Nat) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      if A > 2:
          tl.static_assert(n == 3)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requires (.eq .nat .nil (.constNat n) (.constNat 3))) := rfl

/-! ## Parts that are left out -/

/-- For `b = True` Triton looks at a name without a value. No other case visits the arm. -/
example (L : RegionName) (b : Bool) :
    (triton (L : *i64) {
      if b:
          x, z = y, 1
      else:
          tl.store(L, 2)
      if not b:
          y = 1
    } : ComputeKernel).surfaceBody.head? = some (requires (.boolNot (.constBool b))) := rfl

/-- An arm with a `tl.static_assert` that always fails goes, and its test stays in the condition. -/
example (L : RegionName) (n : Nat) (b : Bool) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      x = A
      if n > 2 and b:
          x = y
          tl.static_assert(n == 2)
      tl.store(L, x & 1)
    } : ComputeKernel).surfaceBody.head? = some (requires
      (.boolOr .nil (.boolNot (.constBool b)) (.le .nat .nil (.constNat n) (.constNat 2)))) := rfl

/-- Triton looks for a `return` in the whole `if` at run time, also in an arm that it does not visit. -/
example (L : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (L : *i64) {
  for j in range(3):
      if b:
          return
      tl.store(L + j, 1)
}

/-- error: Triton rejects a `return` inside a `for` or `while` loop: the loop has no way out before its end -/
#guard_msgs in
example (L : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for j in range(3):
      if A > 0:
          if b:
              return
      tl.store(L + j, 1)
}

/-- The condition is the float 1.5 for `n > 3`, also where an annotation stands inside. -/
example (L : RegionName) (n : Nat) : (triton (L : *i64) {
      if (1.5 if n > 3 else 0) or True:
          J: tl.constexpr = 1
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requires (.le .nat .nil (.constNat n) (.constNat 3))) := rfl

/-! ## The index of a loop, and a constexpr -/

/-- error: `i` is the index of a `range` loop inside this loop; Triton leaves it undefined after that loop, so it has no value in the next iteration and after this loop. Use another name -/
#guard_msgs (error) in
example (X : RegionName) (A : Int) (n : Nat) : ComputeKernel := triton (X : *fp32, A : i32 := A) {
  i = A
  for i in tl.static_range(n):
      tl.store(X + i, 1.0)
  for j in range(2):
      for i in range(2):
          tl.store(X + 10 + i, 2.0)
  tl.store(X + 9, i)
}

/-- error: `i` is the index of a `range` loop inside this loop; Triton leaves it undefined after that loop, so it has no value in the next iteration and after this loop. Use another name -/
#guard_msgs (error) in
example (X : RegionName) (A : Int) (n : Nat) : ComputeKernel :=
    with_triton_call ({ pointers := [("X", .fp32)], scalars := [("A", .i32)], constexpr := ["n"] } : CallSignature)
      call_args [A := A] in triton {
  i = A
  for i in tl.static_range(n):
      tl.store(X + i, 1.0)
  for j in range(2):
      for i in range(2):
          tl.store(X + 10 + i, 2.0)
  tl.store(X + 9, i)
}

/-- Triton compiles the kernel where the loop has an iteration and its last index has 64 bits. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for s in tl.static_range(n):
          pass
      tl.store(L, s)
    } : ComputeKernel).surfaceBody.head? = some (requires (.boolAnd .nil (.ne .nat .nil (.constNat n) (.constNat 0))
      (.constBool (decide ((n : Int) - 1 ≤ 18446744073709551615))))) := rfl

/-- `K` has a value before its definition for `b = True`. -/
def twoDefinitions (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      K: tl.constexpr = 1
  K: tl.constexpr = 2
  tl.store(L, K)
}

example (L : RegionName) (b : Bool) :
    (twoDefinitions L b).surfaceBody.head? = some (requires (.boolNot (.constBool b))) := rfl

def signature : CallSignature where
  pointers := [("L", .i64)]
  constexpr := ["n"]

/-- error: Triton rejects the definition of `K`: it has a value already, and a constexpr is defined once -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  K: tl.constexpr = n
  K: tl.constexpr = n
  tl.store(L, K)
}

/-- error: Triton rejects the definition of `n`: it has a value already, and a constexpr is defined once -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  n: tl.constexpr = 4
  tl.store(L, n)
}

/-! ## A name that nothing defines -/

/-- Python asks for a name when Triton comes to it. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      if n > 3:
          tl.store(L, missing)
    } : ComputeKernel).surfaceBody = [requires (.le .nat .nil (.constNat n) (.constNat 3))] := rfl

/-! ## Masks and conditions -/

/-- For `n ≤ 3` the mask is the constant `False`, which this atomic does not take. -/
example (I : RegionName) (n : Nat) (a : Int) :
    (triton (I : *i32, A : i32 := a) {
      tl.atomic_add(I, 1, mask=n > 3 and A > 0)
    } : ComputeKernel).surfaceBody.head? = some (requires (.ge .nat .nil (.constNat n) (.constNat 4))) := rfl

/-- For `n > 3` the condition is the constant `True`. -/
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  x = tl.load(I)
  while x > 0 or n > 3:
      x = x - 1
  tl.store(I, x)
}

/-! ## Numbers in the condition -/

/-- An integer beside a float. -/
example (I : RegionName) (n : Nat) (a : Int) :
    (triton (I : *i32, A : i32 := a) {
      tl.atomic_add(I, 1, mask=n * 0.5 > 1.5 and A > 0)
    } : ComputeKernel).surfaceBody.length = 3 := rfl

example (L : RegionName) (n : Nat) (k : Int) (b : Bool) (r : ℝ) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if r + n > 3 and 1.5 * b > 1 or k * 0.1 < -0.2:
      K: tl.constexpr = 1
  K: tl.constexpr = 2
  if n * 0.1 == 0.3:
      tl.store(L, 1.5 & 1)
  if A > 0:
      tl.static_assert(1 / 3 * n > r)
  tl.store(L, K)
}

/-- The value of a Lean `let`, whose number has no type yet when the kernel is read. -/
example (I L : RegionName) (n : Nat) :
    (let m : Nat := n + 1
     triton (I : *i32, L : *i64) {
      tl.atomic_add(I, 1, mask=m > 3 and tl.load(L) > 0)
    } : ComputeKernel).surfaceBody.head? = some (requires (.ge .nat .nil (.constNat n) (.constNat 3))) := rfl

/-- The remainder has no value for `m = 0`. -/
example (L : RegionName) (n m : Nat) :
    (triton (L : *i64) {
      if n == 1:
          tl.store(L, 1.5 & 1)
      tl.store(L, n % m)
    } : ComputeKernel).surfaceBody.head? = some (requires
      (.boolAnd .nil (.ne .nat .nil (.constNat n) (.constNat 1)) (.boolAnd .nil (.ne .nat .nil (.constNat m) (.constNat 0))
        (.constBool (decide (Int.fmod n m ≤ 18446744073709551615)))))) := rfl

/-- Python does not come to the remainder for `m = 0`, so this kernel has a value there. -/
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  if m > 0 and n % m == 1:
      tl.store(L, 1.5 & 1)
  tl.store(L, 1)
}

/-- Each arm has three questions, and the condition does not write out their combinations. -/
example (I U L : RegionName) (n : Nat) (r : ℝ) (a : Int) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64, A : i32 := a) {
  x = tl.load(I)
  if A > 0:
      if r > 0.5 and r < 1.25 and n > 0:
          x = tl.load(U)
      if r > 1.5 and r < 2.25 and n > 1:
          x = tl.load(U)
      if r > 2.5 and r < 3.25 and n > 2:
          x = tl.load(U)
      if r > 3.5 and r < 4.25 and n > 3:
          x = tl.load(U)
      if r > 4.5 and r < 5.25 and n > 4:
          x = tl.load(U)
      if r > 5.5 and r < 6.25 and n > 5:
          x = tl.load(U)
  tl.store(L, 1)
}

/-- The questions of 64 iterations. -/
example (L : RegionName) (n m : Nat) (k : Int) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(64):
      if i * m == n + k:
          tl.store(L, missing)
  tl.store(L, 1)
}

/-! ## Assertions -/

/-- Triton evaluates the assertion also for the runs that have returned before. -/
example (L : RegionName) (n : Nat) (b : Bool) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      if A > 0:
          return
      if n > 3:
          tl.static_assert(b)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requires
      (.boolOr .nil (.constBool b) (.le .nat .nil (.constNat n) (.constNat 3)))) := rfl

/-- An assertion that is written as false has no term. Its arm goes. -/
example (L : RegionName) (b : Bool) :
    (triton (L : *i64) {
      if b:
          tl.static_assert(False)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody = [requires (.boolNot (.constBool b)),
      .store .int [] (.region L (.constNat 0)) (.alg (.castNatToInt (.constNat 1))) .none] := rfl

/-- For `b = False` the test is a tensor. For `b = True` it is the constant `True`. -/
example (L : RegionName) (b : Bool) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      tl.static_assert(b or A > 0)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requires (.constBool b)) := rfl

/-! ## The index after its loop -/

/-- The index is a Python integer after the loop too, here `n - 1`. -/
example (C L : RegionName) (n : Nat) :
    (triton (C : *i8, L : *i64) {
      for q in tl.static_range(n):
          pass
      tl.store(L, tl.load(C) * q + (q - 5) % 3)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (C : *i8, L : *i64) {
      tl.store(L, tl.load(C) * (n - 1) + ((n - 1) - 5) % 3)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- The last index may be a written number, here 1. -/
example (L : RegionName) (n : Nat) (k : Int) :
    (triton (L : *i64) {
      for q in tl.static_range(n, 0, -1):
          pass
      tl.store(L, q * k)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      tl.store(L, 1 * k)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- The loop may stand in a run-time `if` or loop. -/
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      for q in tl.static_range(n):
          pass
      tl.store(L, q)
  for j in range(2):
      for p in tl.static_range(1, n, 2):
          pass
      tl.store(L + j, p * 2147483647)
}

/-- The second loop may have no iteration, and the index keeps its number then. -/
example (L : RegionName) (n m : Nat) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          pass
      for q in tl.static_range(m):
          pass
      tl.store(L, q)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      tl.store(L, (m - 1 if 0 < m else n - 1))
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- A name that also has another value keeps it where the loop has no iteration: here a constexpr
argument of the kernel. -/
example (L : RegionName) (n m : Nat) :
    (triton (L : *i64) {
      for m in tl.static_range(n):
          pass
      tl.store(L, m * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      tl.store(L, (n - 1 if 0 < n else m) * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- A tensor and a number are two cases of the statement that reads the name. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      q = 4
      for q in tl.static_range(n):
          pass
      tl.store(L, q * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      q = 4
      if 0 < n:
          tl.store(L, (n - 1) * 2147483647)
      else:
          tl.store(L, q * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? := rfl

example (L : RegionName) (n : Nat) (b : Bool) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          pass
      if b:
          q = 7
      tl.store(L, q * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      q = 7
      if b:
          tl.store(L, q * 2147483647)
      else:
          tl.store(L, (n - 1) * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- The same for an argument of the call, with an assignment that reads the name. -/
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for A in tl.static_range(n):
      pass
  A += 1
  tl.store(L, A)
}

/-- A constexpr keeps the number of the loop before, inside a loop as well. -/
example (L : RegionName) (n m k : Nat) :
    (triton (L : *i64) {
      for j in tl.static_range(n):
          for m in tl.static_range(k):
              pass
      tl.store(L, m * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      tl.store(L, ((k - 1 if 0 < k else m) if 0 < n else m) * 2147483647)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-! ## A question about the index of a loop -/

/-- Triton visits an iteration that has the error if `m` is one of the indices. The first four are
numbers in the condition, and the others have a loop of their own. -/
example (L : RegionName) (n m : Nat) (b : Bool) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          if q == m and b:
              tl.store(L, missing)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody[1]? = some (.forRange "__required_index_0" 4 n 1 [requires
      (.boolOr .nil (.boolNot (.constBool b)) (.boolOr .nil (.le .nat .nil (.constNat n) (.constNat 4))
        (.ne .int .nil (.sub .int .nil (.castNatToInt (.constNat m)) (.castNatToInt (.ref .nat [] "__required_index_0")))
          (.constInt 0))))]) := rfl

/-- The first iteration has the start of the range as its index: with `n = m + 1` it is the only one. -/
example (L I : RegionName) (n m : Nat) (a : Int) :
    (triton (L : *i64, I : *i32, A : i32 := a) {
      for q in tl.static_range(n, m, -1):
          tl.atomic_add(I, 1, mask=(q == 1) or A > 0)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requires (.boolOr .nil (.ne .nat .nil (.constNat n) (.constNat 1))
      (.ge .int .nil (.sub .int .nil (.castNatToInt (.constNat m)) (.castNatToInt (.constNat n))) (.constInt 0)))) := rfl

/-- An error that does not depend on the index is not in the loop, which may have no iteration. The
error of the first iteration stands beside it. -/
example (L : RegionName) (n : Nat) (k : Int) :
    (triton (L : *i64) {
      for q in tl.static_range(n, 0, -1):
          if q == 5:
              tl.static_assert(k > 1)
      if q > 2:
          tl.store(L, 5)
    } : ComputeKernel).surfaceBody.head? = some (requires (.boolAnd .nil
      (.boolOr .nil (.ge .int .nil (.constInt k) (.constInt 2)) (.ne .nat .nil (.constNat n) (.constNat 5)))
      (.ne .nat .nil (.constNat n) (.constNat 0)))) := rfl

/-- Triton lets no run-time `if` make a number a tensor. After an empty loop, `A` is a tensor. -/
example (L : RegionName) (n : Nat) (a w : Int) :
    (triton (L : *i64, A : i32 := a, W : i32 := w) {
      for A in tl.static_range(n):
          pass
      if W > 0:
          A = 7
      tl.store(L, A)
    } : ComputeKernel).surfaceBody.head? = some (requires (.eq .nat .nil (.constNat n) (.constNat 0))) := rfl

/-- error: `q` is the index of a `tl.static_range` loop and has another value too. Here it may be the last index of the loop, which is a Python integer, or the other value, and the DSL does not tell them apart at this place; use another name for the index -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  q = 4
  for q in tl.static_range(n):
      pass
  for q in tl.static_range(q):
      tl.store(L + q, 1)
}

/-- error: the range of this `tl.static_range` loop reads `m`, and a loop around it gives the name another number for the next iteration; the DSL does not support this. Use another name for the index -/
#guard_msgs in
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  for j in tl.static_range(n):
      for m in tl.static_range(m):
          pass
  tl.store(L, 1)
}

/-- A loop that assigns its own index: the read after it does not find the index in its register. -/
example (L : RegionName) (n : Nat) (b : Bool) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          q = q + 1
      if b:
          q = 7
      tl.store(L, q)
    } : ComputeKernel).surfaceBody.any (fun | .forLoop index .. => index == "q" | _ => Bool.false) = Bool.false := rfl

/-- Triton leaves the index of a `range` loop undefined after the loop: no value there. -/
example (L : RegionName) (n : Nat) (b : Bool) :
    (triton (L : *i64) {
      for q in tl.static_range(n + 1):
          pass
      if b:
          for q in range(2):
              pass
      tl.store(L, q)
    } : ComputeKernel).surfaceBody.any (fun | .ifThen _ [.ifThen _ []] => Bool.true | _ => Bool.false) = Bool.true := rfl

/-- error: `q` was the index of a `range` loop that has ended; Triton leaves it undefined after the loop. Assign it before reading it -/
#guard_msgs in
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for q in tl.static_range(n):
      for q in range(2):
          pass
      tl.store(L, A + q)
}

/-- After an inner loop that may not run, the name is the index of the outer one again. The inner loop has
an index of its own. -/
example (L : RegionName) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      for q in tl.static_range(3):
          if A > 0:
              for q in tl.static_range(2):
                  pass
          tl.store(L + 2, q)
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64, A : i32 := a) {
      for q in tl.static_range(3):
          if A > 0:
              for __index_q_1 in tl.static_range(2):
                  pass
          tl.store(L + 2, q)
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- So it is in the next iteration of a loop in the kernel. -/
example (L : RegionName) :
    (triton (L : *i64) {
      for q in tl.static_range(3):
          for c in range(2):
              tl.store(L + 1, q)
              for q in tl.static_range(2):
                  pass
    } : ComputeKernel).surfaceBody.getLast? =
    (triton (L : *i64) {
      for q in tl.static_range(3):
          for c in range(2):
              tl.store(L + 1, q)
              for __index_q_1 in tl.static_range(2):
                  pass
    } : ComputeKernel).surfaceBody.getLast? := rfl

/-- The number of `h` is not followed here: how often the loop over `j` runs is not known. The loops of a name
share one register then, which has the number that Triton gives the name, also beside another index that
is followed. -/
def sharedIndex (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      tl.store(L + h, 1)
  for q in tl.static_range(2):
      for q in tl.static_range(3):
          pass
      tl.store(L + 13, q)
}

example (L : RegionName) (m : Nat) : (sharedIndex L m).surfaceBody.take 1 =
    (triton (L : *i64) {
      for h in tl.static_range(3):
          for j in tl.static_range(m):
              if h > 0:
                  for h in tl.static_range(5):
                      pass
          tl.store(L + h, 1)
    } : ComputeKernel).surfaceBody := rfl

/-! After an `if` at run time Triton has the earlier number of the name again, and the register does not. -/
/--
error: `h` is the index of a `tl.static_range` loop and has another value too. Here it may be the last index of the loop, which is a Python integer, or the other value, and the DSL does not tell them apart at this place; use another name for the index
-/
#guard_msgs in
example (L : RegionName) (m : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      if A > 0:
          for h in tl.static_range(2):
              pass
      tl.store(L + h, 1)
}

/-! So it is at the start of the next iteration of a loop in the kernel. -/
/--
error: `h` is the index of a `tl.static_range` loop and has another value too. Here it may be the last index of the loop, which is a Python integer, or the other value, and the DSL does not tell them apart at this place; use another name for the index
-/
#guard_msgs in
example (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      for c in range(2):
          tl.store(L + h, 1)
          for h in tl.static_range(2):
              pass
}

/-- An assignment after the inner loop gives the name one value in both. -/
example (L : RegionName) (m : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      tl.store(L + h, 1)
      if A > 0:
          for h in tl.static_range(2):
              tl.store(L + 9, h)
}

/-- Three names change places with the index, for some constants only. -/
example (L I : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, I : *i32) {
  z = tl.load(I)
  y = tl.program_id(0)
  for q in tl.static_range(n):
      x = q
      if n > 2:
          x, y, z = y, z, q
  tl.store(L + 7, z)
}

example (L I : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, I : *i32, A : i32 := a) {
  z = tl.load(I)
  y = A
  for q in tl.static_range(n):
      x = q
      for j in tl.static_range(n):
          if j != 0:
              x, y, z = y, z, x
          else:
              x, y, z = y, z, q
  tl.store(L + 7, z)
}

/-- The first inner iteration reads the index, and the later ones a tensor: the kernel has both arms. -/
example (L I : RegionName) (n : Nat) (a : Int) :
    (triton (L : *i64, I : *i32, A : i32 := a) {
      z = tl.load(I)
      y = A
      for x in tl.static_range(n):
          for j in tl.static_range(n):
              x, y, z = y, z, x
      tl.store(L + 7, z)
    } : ComputeKernel).surfaceBody.any (fun
      | .forLoop _ _ body => body.any fun
          | .forLoop _ _ [.ifThenElse ..] => Bool.true
          | _ => Bool.false
      | _ => Bool.false) = Bool.true := rfl

/-! ## The index as an argument of a helper function -/

def product : StatementJitFunction := triton_function (x, c) constexpr_args [c] {
  return x * c + 1
}

/-- The function gets the number. -/
example (L : RegionName) (n : Nat) :
    (with_triton_call signature call_args [] jit_functions [f := product] in triton {
      for q in tl.static_range(n):
          pass
      x = f(q, n)
      tl.store(L, x)
    } : ComputeKernel).surfaceBody.drop 2 =
    (with_triton_call signature call_args [] jit_functions [f := product] in triton {
      x = f(n - 1, n)
      tl.store(L, x)
    } : ComputeKernel).surfaceBody.drop 0 := rfl

/-- A question about the index after its loop is one about the count. -/
example (L : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  N: tl.constexpr = n
  for q in tl.static_range(N):
      pass
  if q == 2:
      tl.store(L, 1.5 & 1)
  tl.store(L, q)
}

/-! ## Numbers that Triton rejects -/

/-- Triton rejects an integer outside 64 bits where it becomes a tensor. The condition of a kernel
has the values for which a number is one. -/
def productAfterLoop (L : RegionName) (n R : Nat) : ComputeKernel := triton (L : *i64) {
  for q in tl.static_range(n):
      pass
  tl.store(L, q * R)
}

example (L : RegionName) (n R : Nat) :
    (productAfterLoop L n R).surfaceBody.head? = some (requires (.boolAnd .nil (.ne .nat .nil (.constNat n) (.constNat 0))
      (.constBool (decide ((R : Int) * ((n : Int) - 1) ≤ 18446744073709551615))))) := rfl

/-- `2 * 2 ^ 63` is one too many. -/
example (L : RegionName) (s : BlockState) : exec (productAfterLoop L 3 9223372036854775808).toAlgKernel s = none := by
  simp [productAfterLoop, exec, stepStmts, stepStmt, evalOp]

/-- A number of 64 bits is none. -/
example (L : RegionName) (s : BlockState) :
    (exec (productAfterLoop L 2 9223372036854775807).toAlgKernel s).isSome := by
  simp [productAfterLoop, exec, stepStmts, stepStmt, evalOp]

/-- Without another reason for a condition there is none: a public theorem leaves such constants
out by itself (`Kernel.ConstantsFit`). -/
example (L : RegionName) (n R : Nat) :
    (triton (L : *i64) { tl.store(L, n * R) } : ComputeKernel).surfaceBody.length = 1 := rfl

/-- Python computes with integers of any size, and only the number that meets the tensor counts. -/
example (L : RegionName) (n R : Nat) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          pass
      tl.store(L, (q * R) % 7)
    } : ComputeKernel).surfaceBody.head? =
    some (requires (.ne .nat .nil (.constNat n) (.constNat 0))) := rfl

/-- The number has to fit the type of the tensor beside it. -/
example (L I : RegionName) (n R : Nat) :
    (triton (L : *i64, I : *i32) {
      for q in tl.static_range(n):
          pass
      tl.store(L, tl.load(I) + R)
      tl.store(L + 1, q)
    } : ComputeKernel).surfaceBody.head? ≠ some (requires (.ne .nat .nil (.constNat n) (.constNat 0))) := by
  simp [requires]

/-- In a loop the number of the last iteration counts, which is the largest one here. -/
def shifts (L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      tl.store(L, 1.5 & 1)
  for i in tl.static_range(n):
      tl.store(L + i, 1 << (i * 20))
}

example (L : RegionName) (s : BlockState) : exec (shifts L 5 Bool.false).toAlgKernel s = none := by
  simp [shifts, exec, stepStmts, stepStmt, evalOp]

/-! Loops around each other, with sums and products of their indices: the condition asks for the first and
the last index of each loop, and the kernel is read within the usual limit of Lean. -/

example (L : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          tl.store(L + h * m + j, tl.load(L + j * n + h))
  tl.store(L + 1, x)
}

example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          tl.store(L + h * m + j, h * n + j)
  tl.store(L + 1, h)
}

example (L : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          for p in tl.static_range(n):
              tl.store(L + (h * m + j) * n + p, tl.load(L + j * n + h) + p)
  tl.store(L + 1, x)
}

/-! Conditions on an index, products of differences, and shifts in such loops take no more time. The first
indices are not visited one by one there. -/

example (L : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      t = 1
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          if j < m:
              tl.store(L + h + j, 1 << (h * n + j))
  tl.store(L + 1, t)
}

example (L : RegionName) (n m R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      t = 1
  for h in tl.static_range(n):
      for j in tl.static_range(n):
          if j < m:
              tl.store(L + h + j, (h * h - j) * R)
  tl.store(L + 1, t)
}

example (L I : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (L : *i64, I : *i32) {
  if b:
      t = 1
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          for q in tl.static_range(m):
              if h == q:
                  tl.store(L + h * n + j, tl.load(I + j * m + q))
  tl.store(L + 1, t)
}

/-- The first and the last index of both loops have the largest number of such a product. -/
def differences (L : RegionName) (n m R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      tl.store(L, 1.5 & 1)
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          tl.store(L, (h - j) * (h - j) * R)
}

example (L : RegionName) (s : BlockState) :
    exec (differences L 2 4 4611686018427387904 Bool.false).toAlgKernel s = none := by
  simp [differences, exec, stepStmts, stepStmt, evalOp]

/-- Three names that change places in nested loops have too many types with numbers of any size. The
condition has only the values that fail for another reason. -/
example (L I : RegionName) (n m : Nat) (b : Bool) :
    (triton (L : *i64, I : *i32) {
      if b:
          t = 1
      x = tl.load(I)
      y = n
      z = 0
      for h in tl.static_range(m):
          for j in tl.static_range(n):
              for q in tl.static_range(4):
                  if n % 2 == 0:
                      z, x, y = x, y, z
                  if h < m:
                      z, y, x = y, x, z
      tl.store(L + 1, t)
      tl.store(L + 22, z)
    } : ComputeKernel).surfaceBody.head? = some (requires (.constBool b)) := rfl

/-- The largest number of these loops is `n * m - 1`. -/
def productInLoops (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 5:
      x = missing
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          tl.store(L + 7, h * m + j)
}

/-- The run of its first statement, the condition. -/
noncomputable def productFits (L : RegionName) (n m : Nat) (s : BlockState) : Option BlockState :=
  stepStmts ((productInLoops L n m).toAlgKernel.body.take 1) s

example (L : RegionName) (s : BlockState) : (productFits L 2 9223372036854775808 s).isSome := by
  simp [productFits, productInLoops, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : productFits L 2 9223372036854775809 s = none := by
  simp [productFits, productInLoops, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : productFits L 3 9223372036854775808 s = none := by
  simp [productFits, productInLoops, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : productFits L 6 1 s = none := by
  simp [productFits, productInLoops, stepStmts, stepStmt, evalOp]

/-- The middle of three iterations has the largest number. It is not written with the first and the last. -/
def largestInMiddle (L : RegionName) (n R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      tl.store(L, 1.5 & 1)
  for h in tl.static_range(n):
      tl.store(L, (1 - (h - 1) * (h - 1)) * R)
}

example (L : RegionName) (s : BlockState) :
    exec (largestInMiddle L 3 18446744073709551616 Bool.false).toAlgKernel s = none := by
  simp [largestInMiddle, exec, stepStmts, stepStmt, evalOp]

/-- Outside int32 `x` is int64 from the start, and Triton compiles the loop. The kernel has the
int32 `x` of the other `n`, so it needs `n = 0` as without such numbers. -/
example (L : RegionName) (n : Nat) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      x = n
      for j in range(A):
          for s in tl.static_range(n):
              x -= tl.load(L)
      tl.store(L, x)
    } : ComputeKernel).surfaceBody.head? = some (requires (.eq .nat .nil (.constNat n) (.constNat 0))) := rfl

/-- For a large `R` the arms of the `if` give `x` two types. -/
def twoWidths (L I : RegionName) (n R : Nat) : ComputeKernel := triton (L : *i64, I : *i32) {
  if n == 0:
      tl.store(L, 1.5 & 1)
  if tl.load(I) > 0:
      x = R
  else:
      x = 5
  tl.store(L, x)
}

example (L I : RegionName) (s : BlockState) : exec (twoWidths L I 1 2147483648).toAlgKernel s = none := by
  simp [twoWidths, exec, stepStmts, stepStmt, evalOp]

/-! ## The condition has a value for all constants -/

/-- `n - m - 1` is negative where the statement is not compiled. The condition has a value there too. -/
def shiftUnderIf (L : RegionName) (n m R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  if n > m:
      tl.store(L, (R >> (n - m - 1)) * 2)
  tl.store(L + 1, x)
}

def shiftCondition (n m R : Nat) (b : Bool) : Op .bool [] :=
  .boolAnd .nil (.boolOr .nil (.ge .int .nil (.sub .int .nil (.castNatToInt (.constNat m)) (.castNatToInt (.constNat n))) (.constInt 0))
    (.le .nat .nil (.shiftRight .nil (.constNat R) (.castIntToNat (.sub .int .nil
      (.sub .int .nil (.castNatToInt (.constNat n)) (.castNatToInt (.constNat m))) (.constInt 1)))) (.constNat 9223372036854775807)))
    (.constBool b)

example (L : RegionName) (n m R : Nat) (b : Bool) :
    (shiftUnderIf L n m R b).surfaceBody.head? = some (requires (shiftCondition n m R b)) := rfl

example (L : RegionName) (R : Nat) (s : BlockState) :
    (exec (shiftUnderIf L 0 0 R Bool.true).toAlgKernel s).isSome = Bool.true := by
  simp [shiftUnderIf, exec, stepStmts, stepStmt, evalOp, NumericDType.sub]

/-- So it is for the last index of a loop without an iteration. -/
def shiftInLoop (L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  for h in tl.static_range(n):
      tl.store(L + h, (1 << h) * 2)
  tl.store(L + 20, x)
}

example (L : RegionName) (s : BlockState) : (exec (shiftInLoop L 0 Bool.true).toAlgKernel s).isSome = Bool.true := by
  simp [shiftInLoop, exec, stepStmts, stepStmt, evalOp]

/-- And for a divisor that is zero where the statement is not compiled. -/
def divisorUnderIf (L : RegionName) (n m R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  if min(n, m) > 0:
      tl.store(L, R // min(n, m))
  tl.store(L + 1, x)
}

example (L : RegionName) (R : Nat) (s : BlockState) :
    (exec (divisorUnderIf L 0 3 R Bool.true).toAlgKernel s).isSome = Bool.true := by
  simp [divisorUnderIf, exec, stepStmts, stepStmt, evalOp]

/-! ## An index name with another value, whose number is not followed -/

/-- The name is a number before the loop. The loops of the name share its register then too. -/
example (L : RegionName) (m : Nat) :
    (triton (L : *i64) {
      h = 7
      for h in tl.static_range(3):
          for j in tl.static_range(m):
              if h > 0:
                  for h in tl.static_range(5):
                      pass
          tl.store(L + h, 1)
    } : ComputeKernel).surfaceBody.getLast? = (sharedIndex L m).surfaceBody.head? := rfl

example (L : RegionName) (m : Nat) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      h = A
      for h in tl.static_range(3):
          for j in tl.static_range(m):
              if h > 0:
                  for h in tl.static_range(5):
                      pass
          tl.store(L + h, 1)
    } : ComputeKernel).surfaceBody.getLast? = (sharedIndex L m).surfaceBody.head? := rfl

/-- The loop is written out, because the name is used after it. The test of the `if` reads the index, and
the store in the second iteration has the number from the register, which the inner loop may have written. -/
example (L : RegionName) (m : Nat) :
    (triton (L : *i64) {
      for h in tl.static_range(3):
          for j in tl.static_range(m):
              if h > 0:
                  for h in tl.static_range(5):
                      pass
          tl.store(L + h, 1)
      h = 7
      tl.store(L + 14, h)
    } : ComputeKernel).surfaceBody.any (fun
      | .store _ _ (.region _ (.ref .nat [] name)) .. => name == "h"
      | _ => Bool.false) = Bool.true := rfl

/-! If the loop has no iteration, `h` is an int32 tensor after it, and else a Python integer. -/
/--
error: `h` is the index of a `tl.static_range` loop and has another value too. Here it may be the last index of the loop, which is a Python integer, or the other value, and the DSL does not tell them apart at this place; use another name for the index
-/
#guard_msgs in
example (L : RegionName) (n m : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  h = A
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
  tl.store(L, h * 2147483647)
}

/-! The inner loop is written out in the loop over `j`, and its last number is a tensor for the lowering. -/
/--
error: `h` is the index of a `tl.static_range` loop and has another value too. Here it may be the last index of the loop, which is a Python integer, or the other value, and the DSL does not tell them apart at this place; use another name for the index
-/
#guard_msgs in
example (L : RegionName) (m : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  h = A
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(1, 4):
                  pass
      tl.store(L, h * 2147483647)
}

end VeriTile.Tests.TypingRequired
