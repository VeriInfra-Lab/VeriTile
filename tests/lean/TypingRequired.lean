import VeriTile.Triton
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.DSL.CallSignature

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

/-- Triton compiles the kernel where the loop has an iteration. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for s in tl.static_range(n):
          pass
      tl.store(L, s)
    } : ComputeKernel).surfaceBody.head? = some (requires (.ne .nat .nil (.constNat n) (.constNat 0))) := rfl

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

end VeriTile.Tests.TypingRequired
