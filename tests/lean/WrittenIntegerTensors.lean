import VeriTile.Triton
import VeriTile.Meta.StatementAudit

/-!
Some functions of Triton 3.7.1 make a tensor of a Python operand before they
look at anything else (`to_tensor`). An integer written there is an int32,
uint32, int64 or uint64 tensor, the first that holds it. `tl.abs`,
`tl.maximum`, `tl.minimum` and `tl.umulhi` follow that one rule here. The two
branches of `tl.where` are not among them: they convert to their common type.
A comparison follows the rule too, and a written float is an fp32 tensor.
-/

namespace VeriTile.Tests.WrittenIntegerTensors

open VeriTile.Triton

/-- The register is an int32 one, so integer operators take it. -/
def absolute (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  a = tl.abs(-3)
  q = i // a
}

example (I : RegionName) : ((absolute I).surfaceBody[1]?.map fun
    | .assign dtype shape name _ => (dtype, shape, name)
    | _ => (.real, [], "")) = some (.int, [], "a") := rfl

/-- 16777217 is not an fp32 number: an integer tensor keeps its last digit. -/
def exactDigits (L : RegionName) : ComputeKernel := triton (L : *i64) {
  v = tl.abs(16777217)
  tl.store(L, v)
}

/-- The int32 tensor of a written integer. -/
abbrev word (n : Nat) : Op .int [] := .intToSigned 32 (.castNatToInt (.constNat n))

/-- `math.absi` of an int32 operand. -/
abbrev absi (e : Op .int []) : Op .int [] :=
  .intFit ⟨IntType.i32, FitKind.wraps⟩ (.where (.lt .int .nil e (.constInt 0)) (.sub .int .nil (.constInt 0) e) e)

example (L : RegionName) : (exactDigits L).surfaceBody[0]? =
    some (.assign .int [] "v" (.alg (absi (word 16777217)))) := rfl

theorem exact_digits (s : BlockState) :
    evalOpR (triton RoundingModel.triv) (absi (word 16777217)) s = some ⟨fun _ => 16777217⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.sub, NumericDType.mul, ComparableDType.lt, Tile.bop,
    IntType.wrap_def]

/-- Beside an fp16 tensor the integer tensor converts to fp16. -/
def besideHalf (H X : RegionName) : ComputeKernel := triton (H : *fp16, X : *fp32) {
  tl.store(X, tl.load(H) + tl.abs(40005))
}

example (H X : RegionName) : (besideHalf H X).surfaceBody =
    (triton (H : *fp16, X : *fp32) {
      tl.store(X, tl.load(H) + tl.abs(tl.cast(40005, tl.int32)))
    }).surfaceBody := rfl

/-- An integer outside int32 is a uint32 tensor, and a loop keeps it one. -/
def unsignedInLoop (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = tl.abs(3000000000)
  for i in range(3):
    x = x + 1
  tl.store(L, x)
}

example (L : RegionName) : (unsignedInLoop L).surfaceBody.take 2 =
    [.assign .nat [] "x" (.alg (.natToUnsigned 32 (.constNat 3000000000))),
     .forRangeDyn "i" (.constNat 0) (.constNat 3) (.constNat 1) [.assign .nat [] "x"
       (.alg (.natFit IntType.u32 (.add .nat .nil (.ref .nat [] "x") (.constNat 1))))]] := rfl

/-- `tl.umulhi` of two written integers, of a named one, and of a Python Bool. -/
def highHalves (L : RegionName) (n : Nat) (flag : Bool) : ComputeKernel := triton (L : *i64) {
  x = tl.load(L)
  a = tl.umulhi(3, 5)
  b = tl.umulhi(3000000000, 4000000000)
  c = tl.umulhi(x, n)
  d = tl.umulhi(flag, 5)
  e = tl.maximum(True, 3)
}

/-- Two written integers have the term of the two tensors. -/
example (L : RegionName) : (triton (L : *i64) { a = tl.umulhi(3, 5) }).surfaceBody =
    (triton (L : *i64) {
      a = tl.umulhi(tl.full([], 3, tl.int32), tl.full([], 5, tl.int32))
    }).surfaceBody := rfl

/-- A named integer is an int32 tensor, which converts to uint32 beside
3000000000: -2 is 4294967294 there, the greater of the two. -/
def namedBesideUnsigned (L : RegionName) (n : Int) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.maximum(n, 3000000000))
}

example (L : RegionName) (n : Int) : (namedBesideUnsigned L n).surfaceBody =
    (triton (L : *i64) {
      tl.store(L, tl.maximum(tl.cast(tl.to_tensor(n), tl.int32), 3000000000))
    }).surfaceBody := rfl

/-- `tl.cdiv` is integer arithmetic of its operands. -/
def ceilings (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.cdiv(tl.abs(-7), 3))
}

/-- Without a negative branch the common type may be unsigned. -/
def unsignedBranches (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = tl.load(L)
  tl.store(L, tl.where(p > 1, 3000000000, 1))
}

/-- An int64 result holds both. -/
def wideBranches (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = tl.load(L)
  tl.store(L, tl.where(p > 1, 5000000000, -1))
}

/-- error: Triton rejects tl.where between the Python integer 3000000000 and the Python integer -1: a negative number cannot become uint32; cast one of them -/
#guard_msgs in
def negativeBranch (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = tl.load(L)
  tl.store(L, tl.where(p > 1, 3000000000, -1))
}

/-- error: Triton rejects tl.where between the Python integer -5 and the Python integer 3000000000: a negative number cannot become uint32; cast one of them -/
#guard_msgs in
def negativeFirstBranch (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = tl.load(L)
  tl.store(L, tl.where(p > 1, -5, 3000000000))
}

/-- error: Triton rejects tl.abs on the Python integer 18446744073709551616: the integer does not fit 64 bits -/
#guard_msgs in
def tooWide (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.abs(18446744073709551616))
}

/-- error: Triton rejects tl.math.umulhi between the Python integer 3 and the Python float 5.0: it cannot compute in fp32 -/
#guard_msgs in
def floatHighHalf (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.umulhi(3, 5.0))
}

/-- error: Triton rejects tl.math.sqrt on int32: it needs fp32 or fp64 -/
#guard_msgs in
def rootOfInteger (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.sqrt(tl.abs(3)))
}

/-- error: Triton rejects tl.math.umulhi between int1 and the Python integer 5: a tensor operand must be int32 or int64 or uint32 or uint64 -/
#guard_msgs in
def boolTensorHighHalf (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.store(L, tl.umulhi(tl.load(L) > 1, 5))
}

/-- Beside an fp64 tensor a written or a named integer keeps its last digit. -/
def besideDouble (G I : RegionName) (n : Nat) : ComputeKernel := triton (G : *fp64, I : *i32) {
  g = tl.load(G)
  a = tl.maximum(16777217, g)
  p = g == 16777217
  q = g < n
  r = tl.clamp(g, n, 16777219)
  f = g < 0.1
}

/-- The fp64 tensor of an integer. -/
abbrev double (v : ℝ) : Op .real [] := .withPrecision .real .fp64 (.const v)

example (G I : RegionName) (n : Nat) : (besideDouble G I n).surfaceBody.tail = [
    .assign .real [] "a" (.compute (.alg .fp64 (.maximumFloat .real .nil (.const 16777217) (.ref .real [] "g")))),
    .assign .bool [] "p" (.alg (.eq .real .nil (.ref .real [] "g") (double 16777217))),
    .assign .bool [] "q" (.alg (.lt .real .nil (.ref .real [] "g") (double n))),
    .assign .real [] "r" (.compute (.alg .fp64 (.minimumFloat .real .nil
      (.maximumFloat .real .nil (.ref .real [] "g") (.const n)) (.const 16777219)))),
    .assign .bool [] "f" (.alg (.lt .real .nil (.ref .real [] "g")
      (.castFloat .fp32 .real (.constFloat .fp32 0.1))))] := rfl

/-- A Bool beside a Python number is a tensor of the number's type. -/
def booleans (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  a = tl.maximum(True, False)
  b = tl.maximum(True, 2.5)
  c = tl.minimum(n, True)
}

example (I : RegionName) (n : Nat) : (booleans I n).surfaceBody[0]? = some
    (.assign .bool [] "a" (.alg (.boolOr .nil (.constBool Bool.true) (.constBool Bool.false)))) := rfl

example (I : RegionName) (n : Nat) : (booleans I n).surfaceBody[1]? = some
    (.assign .real [] "b" (.compute (.alg .fp32
      (.maximumFloat .real .nil (.intToReal (.boolToInt (.constBool Bool.true))) (.const 2.5))))) := rfl

/-- The first bound is an fp32 number before it meets the fp16 tensor. -/
example (H X : RegionName) :
    (triton (H : *fp16, X : *fp32) {
      tl.store(X, tl.clamp(tl.load(H), 2049, 3000.5))
    } : ComputeKernel).surfaceBody =
    (triton (H : *fp16, X : *fp32) {
      tl.store(X, tl.clamp(tl.load(H), tl.cast(2049, tl.float32), 3000.5))
    } : ComputeKernel).surfaceBody := rfl

/-- The first statement: a required condition. -/
abbrev requiresCond (c : Op .bool []) : ComputeStmt :=
  .ifThen (.lt .nat .nil (.natRequire c (.constNat 1)) (.constNat 0)) []

/-- `tl.fdiv` takes no fp32 tensor beside an fp64 one, and a Python float is an
fp32 tensor: there the kernel has no value. -/
def quotientOfChoice (G X : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64, X : *fp32) {
  g = tl.load(G)
  x = tl.load(X)
  q = tl.fdiv(g, (g if b else 3.0))
}

example (G X : RegionName) (b : Bool) : (quotientOfChoice G X b).surfaceBody =
    requiresCond (.constBool (decide (b = Bool.true))) :: ((lowered_triton (G : *fp64, X : *fp32) {
      g = tl.load(G)
      x = tl.load(X)
      q = g / (g if b else tl.cast(tl.__python_integer(-1, tl.uint32), tl.float64))
    } : ComputeKernel).surfaceBody) := rfl

def choiceOfDividend (G X : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64, X : *fp32) {
  g = tl.load(G)
  x = tl.load(X)
  r = tl.fdiv((x if b else g), g)
}

example (G X : RegionName) (b : Bool) : (choiceOfDividend G X b).surfaceBody =
    requiresCond (.constBool (decide (b = Bool.false))) :: ((lowered_triton (G : *fp64, X : *fp32) {
      g = tl.load(G)
      x = tl.load(X)
      r = (tl.cast(tl.__python_integer(-1, tl.uint32), tl.float64) if b else g) / g
    } : ComputeKernel).surfaceBody) := rfl

/-- A computed Python float is a float too. -/
def quotientOfComputed (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  a = tl.fdiv(tl.load(X), n * 0.5)
  b = tl.fdiv(n * 1.0, 3.0)
}

/-- error: Triton rejects tl.fdiv between fp32 and fp64: fp32 and fp64 are not the same type; cast one of them -/
#guard_msgs in
def mixedQuotient (G X : RegionName) : ComputeKernel := triton (G : *fp64, X : *fp32) {
  q = tl.fdiv(tl.load(X), tl.load(G))
}

/-- Triton promotes the two bounds with each other first: beside the uint32 literal
the int32 bound -1 is 4294967295. -/
def mixedBounds (X U : RegionName) (k : Int) : ComputeKernel := triton (X : *fp32, U : *u32) {
  x = tl.load(X)
  a = tl.clamp(x, -1, 3000000000)
  b = tl.clamp(x, -1, tl.load(U))
  c = tl.clamp(x, k, 3000000000)
}

example (X U : RegionName) (k : Int) : (mixedBounds X U k).surfaceBody =
    (lowered_triton (X : *fp32, U : *u32) {
      x = tl.load(X)
      a = tl.clamp(x, tl.cast(-1, tl.uint32), 3000000000)
      b = tl.clamp(x, tl.cast(-1, tl.uint32), tl.load(U))
      c = tl.clamp(x, tl.cast(tl.__python_integer(k, tl.int32), tl.uint32), 3000000000)
    } : ComputeKernel).surfaceBody := rfl

/-- A written integer that is clamped takes the type of the bounds. -/
example (G : RegionName) :
    (triton (G : *fp64) {
      tl.store(G, tl.clamp(16777217, 0.5, tl.load(G)))
    } : ComputeKernel).surfaceBody =
    (triton (G : *fp64) {
      tl.store(G, tl.clamp(tl.cast(16777217, tl.float64), 0.5, tl.load(G)))
    } : ComputeKernel).surfaceBody := rfl

/-- A float outside the normal fp32 range is an fp64 tensor wherever Triton makes a
tensor of it: beside an integer tensor, beside another number in `tl.where`, stored. -/
def doubles (G I : RegionName) : ComputeKernel := triton (G : *fp64, I : *i32) {
  i = tl.load(I)
  a = i * 1e-50
  b = tl.where(i > 0, 1e300, 0.1)
  c = tl.fma(1e-50, 3.0, 2.0)
  tl.store(G, 1e300)
}

example (G I : RegionName) : (doubles G I).surfaceBody =
    (triton (G : *fp64, I : *i32) {
      i = tl.load(I)
      a = i * tl.full([], 1e-50, tl.float64)
      b = tl.where(i > 0, tl.full([], 1e300, tl.float64), 0.1)
      c = tl.fma(tl.full([], 1e-50, tl.float64), 3.0, 2.0)
      tl.store(G, tl.full([], 1e300, tl.float64))
    } : ComputeKernel).surfaceBody := rfl

/-- Beside a floating tensor that float takes the type of the tensor, in `%` too. -/
def remainders (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  a = x % 1e39
  b = -1e-39 % x
  x %= (1e-39)
  tl.store(X, x % 1e-39)
}

example (X : RegionName) : (remainders X).surfaceBody[4]? =
    (triton (X : *fp32) {
      x = tl.load(X)
      tl.store(X, tl.fma(-(tl.where(tl.abs(tl.div_rn(x, tl.full([], 1e-39, tl.float32))) < 9223372036854775808.0,
        tl.cast(tl.cast(tl.div_rn(x, tl.full([], 1e-39, tl.float32)), tl.int64), tl.float32),
        tl.div_rn(x, tl.full([], 1e-39, tl.float32)))), tl.full([], 1e-39, tl.float32), x))
    } : ComputeKernel).surfaceBody[1]? := rfl

/-- error: tl.div_rn requires FP32 operands -/
#guard_msgs in
def quotientByDouble (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.div_rn(tl.load(X), 1e39)
}

/-- error: tl.fdiv: operands must both be fp32 or both fp64 (a Python float is fp32, or fp64 outside the normal fp32 range, and has no known type where a constexpr decides that); Triton rejects integer operands and does not compile fp16 or bf16 -/
#guard_msgs in
def quotientOfEitherType (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  q = tl.fdiv(tl.load(X), n * 1e300)
}

/-- error: conditional expression: under a condition that is a tensor the two branches must have one float type, and the value of this number decides whether it is fp32 or fp64 in Triton; give it a type with tl.full([], ..., tl.float32) or tl.float64 -/
#guard_msgs in
def branchOfEitherType (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, n * 1e300 if x > 0.0 else x)
}

/-- `tl.floor` and `tl.ceil` take a Python float, an fp32 tensor. -/
example (X : RegionName) :
    (triton (X : *fp32) {
      tl.store(X, tl.floor(2.5))
    } : ComputeKernel).surfaceBody =
    (triton (X : *fp32) {
      tl.store(X, tl.floor(tl.full([], 2.5, tl.float32)))
    } : ComputeKernel).surfaceBody := rfl

/-- error: Triton rejects the change of `x` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs in
def absoluteInLoop (G : RegionName) : ComputeKernel := triton (G : *fp64) {
  x = tl.abs(3.5)
  for i in range(3):
    x = x + tl.load(G)
}

/-- error: Triton rejects the change of `x` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs in
def rootInLoop (G : RegionName) : ComputeKernel := triton (G : *fp64) {
  x = tl.sqrt(tl.maximum(1, 2.5))
  for i in range(3):
    x = x + tl.load(G)
}

#axiomsClean exact_digits

end VeriTile.Tests.WrittenIntegerTensors
