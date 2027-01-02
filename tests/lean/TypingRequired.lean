import VeriTile.Triton
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions

/-! A kernel that Triton 3.7.1 rejects for some values of its constexprs only
(`DSL/Typing/Required.lean`). It is accepted, begins with the condition of the other values, and
has no execution where the condition is false. The condition is `check` for the constants, written
shorter (`DSL/Typing/Condition.lean`). -/

set_option linter.unusedVariables false

namespace VeriTile.Tests.TypingRequired
open VeriTile.Triton

/-- The first statement of such a kernel. -/
def requires (condition : Op .bool []) : ComputeStmt :=
  .ifThen (.lt .nat .nil (.natRequire condition (.constNat 1)) (.constNat 0)) []

/-- The same, for a condition on the constants. -/
abbrev requiresThat (P : Prop) [Decidable P] : ComputeStmt := requires (.constBool (decide P))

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
    (tupleBeforeIf L b a).surfaceBody.head? = some (requiresThat (b = Bool.false)) := rfl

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
    } : ComputeKernel).surfaceBody = [requiresThat (n < 4 ∨ 8 < n)] := rfl

noncomputable example (L : RegionName) (r : ℝ) (k : Int) : ComputeKernel := triton (L : *i64) {
  if r and k % 3 == 1:
      tl.store(L, 1.5 & 1)
}

example (L : RegionName) (mode : String) :
    (triton (L : *i64) {
      if mode == "max":
          tl.store(L, 1.5 & 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (¬ mode = "max")) := rfl

/-- The backend of Triton has no cast from fp64 to an 8-bit float. The condition asks for the dtype. -/
example (d : FloatDType) (X Z : RegionName) :
    (with_triton_signature ({ pointers := [("Z", .fp32)], floatingPointers := [("X", d)] } : CallSignature) in triton {
      x = tl.load(Z)
      x = x.to(tl.float64)
      x = x.to(X.dtype.element_ty)
      tl.store(X, x)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat
      (d ∈ [FloatDType.real, .fp32, .fp16, .bf16])) := rfl

/-! ## Values that fail only together -/

/-- error: Triton rejects tl.static_assert of the Python bool `b`: the test is false. This is so if `b` is false; Triton rejects the kernel in every other case too -/
#guard_msgs in
example (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  tl.static_assert(b)
  tl.static_assert(not b)
  tl.store(L, 1)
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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n = 3)) := rfl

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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (b = Bool.false)) := rfl

/-- An arm with a `tl.static_assert` that always fails goes, and its test stays in the condition. -/
example (L : RegionName) (n : Nat) (b : Bool) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      x = A
      if n > 2 and b:
          x = y
          tl.static_assert(n == 2)
      tl.store(L, x & 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 3 ∨ b = Bool.false)) := rfl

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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 4)) := rfl

/-! ## The index of a loop, and a constexpr -/

/-- error: `i` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has at this place; use another name for the index -/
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

/-- error: `i` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has at this place; use another name for the index -/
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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (0 < n ∧ n ≤ 18446744073709551616)) := rfl

/-- `K` has a value before its definition for `b = True`. -/
def twoDefinitions (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      K: tl.constexpr = 1
  K: tl.constexpr = 2
  tl.store(L, K)
}

example (L : RegionName) (b : Bool) :
    (twoDefinitions L b).surfaceBody.head? = some (requiresThat (b = Bool.false)) := rfl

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
    } : ComputeKernel).surfaceBody = [requiresThat (n < 4)] := rfl

/-! ## Masks and conditions -/

/-- For `n ≤ 3` the mask is the constant `False`, which this atomic does not take. -/
example (I : RegionName) (n : Nat) (a : Int) :
    (triton (I : *i32, A : i32 := a) {
      tl.atomic_add(I, 1, mask=n > 3 and A > 0)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (4 ≤ n)) := rfl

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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (3 ≤ n)) := rfl

/-- A nonzero divisor is required even without another reason to emit a condition. -/
def quotient (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i32) {
  K: tl.constexpr = 7 // n
  tl.store(L, K)
}

def remainder (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i32) {
  tl.store(L, 7 % n)
}

example (L : RegionName) (s : BlockState) : exec (quotient L 0).toAlgKernel s = none := by
  simp [quotient, exec, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : exec (remainder L 0).toAlgKernel s = none := by
  simp [remainder, exec, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : (exec (quotient L 2).toAlgKernel s).isSome = Bool.true := by
  simp [quotient, exec, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : (exec (remainder L 1).toAlgKernel s).isSome = Bool.true := by
  simp [remainder, exec, stepStmts, stepStmt, evalOp]

/-- True division of two integers and of a float by an integer both run in Python. -/
noncomputable def trueDivision (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 7 / n)
}

noncomputable def floatDivision (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 7.5 / n)
}

example (X : RegionName) (s : BlockState) : exec (trueDivision X 0).toAlgKernel s = none := by
  simp [trueDivision, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?]

example (X : RegionName) (s : BlockState) : exec (floatDivision X 0).toAlgKernel s = none := by
  simp [floatDivision, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?]

/-- Python visits only the chosen arm. -/
def conditionalRemainder (L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i32) {
  if b:
      K: tl.constexpr = 7 % n
      tl.store(L, K)
}

example (L : RegionName) (s : BlockState) : exec (conditionalRemainder L 0 Bool.false).toAlgKernel s = some s := by
  simp [conditionalRemainder, exec, stepStmts, stepStmt, evalOp]

example (L : RegionName) (s : BlockState) : exec (conditionalRemainder L 0 Bool.true).toAlgKernel s = none := by
  simp [conditionalRemainder, exec, stepStmts, stepStmt, evalOp]

/-- The loop count is lowered to a Lean number. Python still evaluates its
divisors before it can know whether there are any iterations. -/
def modRange (O : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (O : *i32) {
  if b:
      for i in tl.static_range(7 % n):
          tl.store(O + i, 5)
}

def multiRange (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i32) {
  for i in tl.static_range(7 // n, 10, 2):
      tl.store(O + i, 5)
}

def cdivRange (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i32) {
  for i in tl.static_range(tl.cdiv(7, n)):
      tl.store(O + i, 5)
}

example (s : BlockState) : exec (modRange "O" 0 Bool.true).toAlgKernel s = none := by
  simp [modRange, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck]

example (s : BlockState) : exec (modRange "O" 0 Bool.false).toAlgKernel s = some s := by
  simp [modRange, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck]

example (s : BlockState) : exec (multiRange "O" 0).toAlgKernel s = none := by
  simp [multiRange, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck]

example (s : BlockState) : exec (cdivRange "O" 0).toAlgKernel s = none := by
  simp [cdivRange, exec, stepStmts, stepStmt, evalOp, conditionNotFromCheck]

/-- The remainder has no value for `m = 0`. -/
example (L : RegionName) (n m : Nat) :
    (triton (L : *i64) {
      if n == 1:
          tl.store(L, 1.5 & 1)
      tl.store(L, n % m)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat ((n = 0 ∨ 1 < n) ∧ ¬ m = 0 ∧ n % m ≤ 18446744073709551615)) := rfl

/-- Python does not come to the remainder for `m = 0`, so this kernel has a value there. -/
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  if m > 0 and n % m == 1:
      tl.store(L, 1.5 & 1)
  tl.store(L, 1)
}

/-- Each arm has three questions, and the condition does not write out their combinations. -/
noncomputable example (I U L : RegionName) (n : Nat) (r : ℝ) (a : Int) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64, A : i32 := a) {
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
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 4 ∨ b = Bool.true)) := rfl

/-- An assertion that is written as false has no term. Its arm goes. -/
example (L : RegionName) (b : Bool) :
    (triton (L : *i64) {
      if b:
          tl.static_assert(False)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody = [requiresThat (b = Bool.false),
      .store .int [] (.region L (.constNat 0)) (.alg (.castNatToInt (.constNat 1))) .none] := rfl

/-- For `b = False` the test is a tensor. For `b = True` it is the constant `True`. -/
example (L : RegionName) (b : Bool) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      tl.static_assert(b or A > 0)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (b = Bool.true)) := rfl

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

/-- Triton visits an iteration that has the error if `m` is one of the indices. -/
example (L : RegionName) (n m : Nat) (b : Bool) :
    (triton (L : *i64) {
      for q in tl.static_range(n):
          if q == m and b:
              tl.store(L, missing)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (∀ k < n, ¬ m = k ∨ b = Bool.false)) := rfl

/-- An index of a range that goes down. -/
example (L I : RegionName) (n m : Nat) (a : Int) :
    (triton (L : *i64, I : *i32, A : i32 := a) {
      for q in tl.static_range(n, m, -1):
          tl.atomic_add(I, 1, mask=(q == 1) or A > 0)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (∀ k < n - m, ¬ (n : Int) - k = 1)) := rfl

/-- The loop has no iteration for `n = 0`, and the name of its index no value then. -/
example (L : RegionName) (n : Nat) (k : Int) :
    (triton (L : *i64) {
      for q in tl.static_range(n, 0, -1):
          if q == 5:
              tl.static_assert(k > 1)
      if q > 2:
          tl.store(L, 5)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat ((∀ i < n, ¬ (n : Int) - i = 5 ∨ 2 ≤ k) ∧ 0 < n)) := rfl

/-- Triton lets no run-time `if` make a number a tensor. After an empty loop, `A` is a tensor. -/
example (L : RegionName) (n : Nat) (a w : Int) :
    (triton (L : *i64, A : i32 := a, W : i32 := w) {
      for A in tl.static_range(n):
          pass
      if W > 0:
          A = 7
      tl.store(L, A)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n = 0)) := rfl

/-- error: `q` is the index of a `tl.static_range` loop, and the DSL reads a constant of the kernel at this place; use another name for the index, or write its number here -/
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

/-! ## An index name that a loop around has too

Triton gives the name the number of the inner loop (`tests/lean/ReusedIndexNames.lean`). -/

example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for q in tl.static_range(n):
      for q in range(2):
          pass
      tl.store(L, A)
}

example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for q in range(3):
      tl.store(L + q, 1)
      for q in tl.static_range(2):
          pass
}

/-! The errors of such a kernel are those of Triton. -/
/-- error: Triton rejects the values of `n` after this `if`: it was int32 before and becomes the Python integer 3 -/
#guard_msgs in
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel :=
    with_triton_call ({ pointers := [("L", .i64)], scalars := [("A", .i32)], constexpr := ["n"] } : CallSignature)
      call_args [A := a] in triton {
  for n in tl.static_range(3):
      n = 4
      for j in tl.static_range(2):
          if A > 0:
              for n in tl.static_range(1, 5, 2):
                  pass
      tl.store(L + n, 1)
}

/-- error: Triton rejects the definition of `K`: it has a value already, and a constexpr is defined once -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for s in tl.static_range(2):
      while tl.load(L) > 0:
          for s in tl.static_range(2):
              K: tl.constexpr = s
              tl.store(L, K)
}

/-- Loops after each other may have one name, also inside another loop. -/
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  for j in tl.static_range(m):
      for q in tl.static_range(n):
          tl.store(L + q, 1)
      for q in range(2):
          tl.store(L + q, 2)
      for q in tl.static_range(3):
          tl.store(L + q, 3)
      tl.store(L + 9, q)
  for j in range(2):
      tl.store(L + j, 4)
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
    (productAfterLoop L n R).surfaceBody.head? = some (requiresThat
      (0 < n ∧ -9223372036854775808 ≤ ((n * R : Nat) : Int) - R ∧ ((n * R : Nat) : Int) - R ≤ 18446744073709551615)) := rfl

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
    some (requiresThat (0 < n)) := rfl

/-- The number has to fit the type of the tensor beside it. -/
example (L I : RegionName) (n R : Nat) :
    (triton (L : *i64, I : *i32) {
      for q in tl.static_range(n):
          pass
      tl.store(L, tl.load(I) + R)
      tl.store(L + 1, q)
    } : ComputeKernel).surfaceBody.head? =
    some (requiresThat (R ≤ 2147483647 ∧ 0 < n ∧ n ≤ 18446744073709551616)) := rfl

/-- In a loop the number of the last iteration counts, which is the largest one here. -/
def shifts (L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      tl.store(L, 1.5 & 1)
  for i in tl.static_range(n):
      tl.store(L + i, 1 << (i * 20))
}

example (L : RegionName) (s : BlockState) : exec (shifts L 5 Bool.false).toAlgKernel s = none := by
  simp +decide [shifts, exec, stepStmts, stepStmt, evalOp]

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
  simp +decide [differences, exec, stepStmts, stepStmt, evalOp]

/-- Three names that change places in nested loops have too many types for a formula. The condition of the
kernel is `check` itself, which computes. -/
def threeNames (L I : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (L : *i64, I : *i32) {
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
}

/-- The condition with which a kernel begins, for given constants. -/
def firstCondition (k : ComputeKernel) : Option Bool := match k.surfaceBody.head? with
  | some (.ifThen (.lt _ _ (.natRequire (.constBool b) _) _) _) => some b
  | _ => none

#guard firstCondition (threeNames "L" "I" 2 3 Bool.true) == some Bool.true
#guard firstCondition (threeNames "L" "I" 2 3 Bool.false) == some Bool.false

/-- The largest number of these loops is `n * m - 1`. -/
def productInLoops (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 5:
      x = missing
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          tl.store(L + 7, h * m + j)
}

theorem productInLoops_condition (L : RegionName) (n m : Nat) : (productInLoops L n m).surfaceBody.head? = some (requiresThat
    (n < 6 ∧ ∀ h < n, ∀ j < m, m * h + j ≤ 18446744073709551615)) := rfl

/-- So the kernel has a value if `n * m - 1` has 64 bits. -/
example (n m : Nat) : (n < 6 ∧ ∀ h < n, ∀ j < m, m * h + j ≤ 18446744073709551615) ↔
    n < 6 ∧ n * m ≤ 18446744073709551616 := by
  refine and_congr_right fun h1 => ⟨fun h2 => ?_, fun h2 h hn j hj => ?_⟩
  · rcases Nat.eq_zero_or_pos m with rfl | hm
    · simp
    · rcases Nat.eq_zero_or_pos n with rfl | hn
      · simp
      · have := h2 (n - 1) (by omega) (m - 1) (by omega)
        interval_cases n <;> omega
  · interval_cases n <;> interval_cases h <;> omega

/-- The middle of three iterations has the largest number. It is not written with the first and the last. -/
def largestInMiddle (L : RegionName) (n R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      tl.store(L, 1.5 & 1)
  for h in tl.static_range(n):
      tl.store(L, (1 - (h - 1) * (h - 1)) * R)
}

example (L : RegionName) (s : BlockState) :
    exec (largestInMiddle L 3 18446744073709551616 Bool.false).toAlgKernel s = none := by
  simp +decide [largestInMiddle, exec, stepStmts, stepStmt, evalOp]

/-- Outside int32 `x` is int64 from the start, and Triton compiles the loop. The kernel has the
int32 `x` of the other `n`, so it needs `n = 0` as without such numbers. -/
example (L : RegionName) (n : Nat) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      x = n
      for j in range(A):
          for s in tl.static_range(n):
              x -= tl.load(L)
      tl.store(L, x)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n = 0)) := rfl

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

example (L : RegionName) (n m R : Nat) (b : Bool) :
    (shiftUnderIf L n m R b).surfaceBody.head? = some (requiresThat
      ((n ≤ m ∨ R / 2 ^ ((n : Int) - m - 1).toNat ≤ 9223372036854775807) ∧ b = Bool.true)) := rfl

example (L : RegionName) (R : Nat) (s : BlockState) :
    (exec (shiftUnderIf L 0 0 R Bool.true).toAlgKernel s).isSome = Bool.true := by
  simp [shiftUnderIf, exec, stepStmts, stepStmt, evalOp, NumericDType.sub]

/-- The condition of the walk is written without the requirements of its operations. `check` does not answer
this kernel: the count of the loop is a number of Lean, which does not say that Python divides. -/
def shiftInMarked (L : RegionName) (n m R : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      x = 1
  for q in tl.static_range(7 // n):
      tl.store(L + 2, 1)
  if n > m:
      tl.store(L, (R >> (n - m - 1)) * 2)
  tl.store(L + 1, x)
}

example (L : RegionName) (n m R : Nat) (b : Bool) : ∃ reason condition,
    (shiftInMarked L n m R b).surfaceBody.head? = some (conditionNotFromCheck reason condition) := ⟨_, _, rfl⟩

example (L : RegionName) (R : Nat) (s : BlockState) :
    (exec (shiftInMarked L 8 8 R Bool.true).toAlgKernel s).isSome = Bool.true := by
  simp [shiftInMarked, exec, stepStmts, stepStmt, evalOp, NumericDType.sub]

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

/-- The DSL does not compute `^` of an integer that may be negative. The condition asks about it as a number of Lean. -/
example (L : RegionName) (n m : Nat) (k J : Int) (b : Bool) : ComputeKernel := triton (L : *i64) {
  if b:
      y = 1
  if n * m > 0:
      tl.store(L + 14, ((n << m) ^ ((m << k) - 1)) if n > 2 else J // (k - n))
  tl.store(L + 1, y)
}

/-! What the name of an index holds, where parts of the kernel give it another value. -/

/-- The reads of a register `name` after the condition, and the numbers that are stored. -/
def stores (k : ComputeKernel) : List ComputeStmt := k.surfaceBody.drop (k.surfaceBody.length - 1)

/-- The loop over `n` is written out, and `n` is the constexpr after it if `m = 0`. -/
example (L : RegionName) (n m : Nat) : stores (triton (L : *i64) {
      for h in tl.static_range(m):
          for n in tl.static_range(3, 0, -1):
              tl.store(L + 31, n)
      tl.store(L, n)
    }) = stores (triton (L : *i64) {
      tl.store(L, 1 if 0 < m else n)
    }) := rfl

/-- A loop that never runs leaves the constexpr too. -/
example (L : RegionName) (n : Nat) : stores (triton (L : *i64) {
      for h in tl.static_range(0):
          for n in tl.static_range(3):
              tl.store(L + h, 10)
      tl.store(L, n)
    }) = stores (triton (L : *i64) {
      tl.store(L, n)
    }) := rfl

/-- For `b = False` and `m = 0`, `j` is `A`, and not the number of the loop in the other arm. -/
example (L : RegionName) (m : Nat) (b : Bool) (a : Int) : stores (triton (L : *i64, A : i32 := a) {
      j = A
      if b:
          for j in tl.static_range(1, 4):
              pass
      else:
          for j in tl.static_range(m):
              pass
      tl.store(L, j)
    }) = stores (triton (L : *i64, A : i32 := a) {
      j = A
      if b:
          tl.store(L, 3)
      else:
          if 0 < m:
              tl.store(L, m - 1)
          else:
              tl.store(L, j)
    }) := rfl

/-- `j` is the Python integer 4, and its product no int32, also after two loops. -/
example (L : RegionName) (a : Int) : stores (triton (L : *i64, A : i32 := a) {
      j = A
      for q in tl.static_range(3):
          for j in tl.static_range(5):
              pass
      tl.store(L, j * 2147483647)
    }) = stores (triton (L : *i64) {
      tl.store(L, 8589934588)
    }) := rfl

/-- The same where only some iterations have the inner loop. -/
example (L : RegionName) (a : Int) : stores (triton (L : *i64, A : i32 := a) {
      h = A
      for t in tl.static_range(3):
          if t > 0:
              for h in tl.static_range(3):
                  pass
      tl.store(L, h * 2147483647)
    }) = stores (triton (L : *i64) {
      tl.store(L, 4294967294)
    }) := rfl

/-! The `range` loop leaves `i` undefined, so the second iteration of the loop over `j` has no value for it. -/
/-- error: `i` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has at this place; use another name for the index -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  i = 7
  for i in tl.static_range(n):
      tl.store(L + i, 1)
  for j in range(2):
      tl.store(L + 20 + j, i)
      for i in range(2):
          tl.store(L + 10 + i, 2)
}

/-- `x` has a value on both paths, also where a pass writes the loop out. -/
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for x in tl.static_range(1, 4):
      if n > 2:
          x = tl.program_id(0)
      tl.atomic_add(L + 3, x)
}

/-- `j` is 2 in the first iteration and `A - 1` after it. The body assigns `h`, so the test for the first
iteration is on the number of the loop, and not on the value of `h`. -/
example (L : RegionName) (a : Int) : stores (triton (L : *i64, A : i32 := a) {
      for j in tl.static_range(3):
          pass
      for h in tl.static_range(5):
          h = A - 1
          tl.store(L + 34, j)
          j = h
    }) = stores (triton (L : *i64, A : i32 := a) {
      j = A
      for __index_h_1 in tl.static_range(5):
          h = A - 1
          if __index_h_1 != 0:
              tl.store(L + 34, j)
          else:
              tl.store(L + 34, 2)
          j = h
    }) := rfl

/-- error: `h` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has at this place; use another name for the index -/
#guard_msgs in
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  h = 7
  for t in tl.static_range(m):
      if t == n:
          for h in tl.static_range(3):
              pass
  tl.store(L, h)
}

/-! For `b = False` Triton knows the test, and `j` is 1. For `b = True` it is the number from before. -/
/-- error: `j` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has at this place; use another name for the index -/
#guard_msgs in
example (L : RegionName) (b : Bool) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for j in tl.static_range(5):
      pass
  if A > 2 and b:
      for j in tl.static_range(3):
          pass
  else:
      for j in tl.static_range(2):
          pass
  tl.store(L, j)
}

/-- `h = -1` stands in the loop only, and `h` is 1 if it never runs. -/
example (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(2):
      pass
  for t in tl.static_range(m):
      h = -1
  tl.store(L, h)
}

/-- `y = k` is no index, also if `k` is the number of a loop that is written out. -/
example (L : RegionName) (k : Int) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(m, 5):
      for k in tl.static_range(3, 0, -1):
          pass
  y = k
  tl.store(L, y)
}

/-- After an empty loop `h` is a Bool, which `//` does not take. Only `n = 0` with `b = False` leads there. -/
example (L : RegionName) (n : Nat) (b : Bool) (a : Int) : (triton (L : *i64, A : i32 := a) {
      h = A > 0
      for h in tl.static_range(n):
          pass
      if not b:
          tl.store(L + 39, h // 2)
      tl.store(L + 20, h * 2)
    } : ComputeKernel).surfaceBody[4]? =
    (triton (L : *i64) {
      if not b:
          tl.store(L + 39, (n - 1) // 2)
    } : ComputeKernel).surfaceBody[0]? := rfl

/-- The last index stands in arithmetic as the number that Python computes: `h - 1` is `1` beside the constant `n`. -/
def computesWithLastIndex (L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i64) {
  h = 7
  for h in tl.static_range(3):
      pass
  if h - 1 > n:
      tl.store(L + 5, 1)
  if b:
      h = 7
  tl.store(L + 6, h)
}

end VeriTile.Tests.TypingRequired
