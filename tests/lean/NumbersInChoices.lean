import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

/-! A Python number in a choice on constexprs, `x if b else 0.1`, has the type that
Triton 3.7.1 gives the number alone in the same place. Each accepted kernel is
compared with one that writes the type at every value or, where Triton gives the values
types that differ, with an `if` that has one value on each path. Expected conversions
were read from the IR of Triton 3.7.1. -/

namespace VeriTile.Tests.NumbersInChoices
open VeriTile.Triton
set_option maxRecDepth 6000

/-! ### A tensor of its own first: the number is fp32, and fp64 widens it -/

/-- A stored value. -/
example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    tl.store(G + 8, g if b else 0.1)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    if b:
        tl.store(G + 8, g)
    else:
        tl.store(G + 8, 0.1)
  }).surfaceBody := rfl

/-- The number is not the double: `tl.full` at fp64 stores another value. -/
example (G : RegionName) : (triton (G : *fp64) { tl.store(G, tl.cast(0.1, tl.float64)) }).surfaceBody ≠
    (triton (G : *fp64) { tl.store(G, tl.full([], 0.1, tl.float64)) }).surfaceBody := by
  intro h; cases h

/-- A float outside the normal range of fp32 is the double. -/
example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    tl.store(G + 8, g if b else 1e39)
    r = tl.maximum(g, 1e-60)
    v = 1e40
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    if b:
        tl.store(G + 8, g)
    else:
        tl.store(G + 8, tl.full([], 1e39, tl.float64))
    r = tl.maximum(g, tl.full([], 1e-60, tl.float64))
    v = tl.full([], 1e40, tl.float64)
  }).surfaceBody := rfl

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, g if b else 0.1)
    s = tl.where(g < (0.3 if b else g), g, g)
    q = tl.load(G, mask=g > 0, other=(g if b else 0.1))
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    if b:
        r = tl.maximum(g, g)
    else:
        r = tl.maximum(g, 0.1)
    if b:
        s = tl.where(g < 0.3, g, g)
    else:
        s = tl.where(g < g, g, g)
    if b:
        q = tl.load(G, mask=g > 0, other=g)
    else:
        q = tl.load(G, mask=g > 0, other=0.1)
  }).surfaceBody := rfl

/-- An integer stays one on its path, also beyond the integers that fp64 holds. -/
example (G L : RegionName) (b : Bool) : (triton (G : *fp64, L : *i64) {
    g = tl.load(G)
    tl.store(L, g if b else 9007199254740993)
  }).surfaceBody = (triton (G : *fp64, L : *i64) {
    g = tl.load(G)
    if b:
        tl.store(L, g)
    else:
        tl.store(L, 9007199254740993)
  }).surfaceBody := rfl

/-- Every atomic with an operand to convert takes the choice. -/
example (G : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64) {
  g = tl.load(G)
  tl.atomic_add(G + 1, g if b else 0.1)
  z = tl.atomic_xchg(G + 2, g if b else 0.1)
}

/-! ### Arithmetic: the number has the type of the tensor beside it -/

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = g * (g if b else 0.1)
    g -= 0.1 if b else g
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = g * (tl.cast(g, tl.float64) if b else tl.full([], 0.1, tl.float64))
    g = g - (tl.full([], 0.1, tl.float64) if b else tl.cast(g, tl.float64))
  }).surfaceBody := rfl

/-- Beside fp16 the number is fp16, and `/` makes both fp32. -/
example (H : RegionName) (b : Bool) : (triton (H : *fp16) {
    h = tl.load(H)
    r = h * (h if b else 0.1)
    s = h / (h if b else 0.1)
  }).surfaceBody = (triton (H : *fp16) {
    h = tl.load(H)
    r = h * (tl.cast(h, tl.float16) if b else tl.full([], 0.1, tl.float16))
    s = h / (tl.cast(h, tl.float32) if b else tl.full([], 0.1, tl.float32))
  }).surfaceBody := rfl

/-- Python computes arithmetic on the chosen number in double precision. -/
example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = g * ((0.1 if b else 0.2) * 3)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = g * (0.1 * 3 if b else 0.2 * 3)
  }).surfaceBody := rfl

/-- A condition decides all the choices under it, so nine of them give two values. -/
example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = g * (0.1 + (0.1 if b else 0.7) + (0.1 if b else 0.7) + (0.1 if b else 0.7) + (0.1 if b else 0.7)
      + (0.7 if not b else 0.1) + (0.1 if b else 0.7) + (0.1 if b else 0.7) + (0.1 if b else 0.7) + (0.1 if b else 0.7))
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = g * (0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 if b
      else 0.1 + 0.7 + 0.7 + 0.7 + 0.7 + 0.7 + 0.7 + 0.7 + 0.7 + 0.7)
  }).surfaceBody := rfl

/-- One path of this product is integer arithmetic. -/
example (X I : RegionName) (b : Bool) : (triton (X : *fp32, I : *i32) {
    i = tl.load(I)
    tl.store(X, i * (0.1 if b else 2))
  }).surfaceBody = (triton (X : *fp32, I : *i32) {
    i = tl.load(I)
    if b:
        tl.store(X, i * 0.1)
    else:
        tl.store(X, i * 2)
  }).surfaceBody := rfl

/-- Named integers, Bools and integer tensors beside a float. -/
example (X I : RegionName) (b : Bool) (n : Nat) : (triton (X : *fp32, I : *i32) {
    x = tl.load(X)
    i = tl.load(I)
    tl.store(X, x * (n if b else 0.3))
    tl.store(I, i + (True if b else 2))
    tl.store(I, i < (0.1 if b else 3))
    tl.store(X, tl.full([], i if b else 0.1, tl.float32))
  }).surfaceBody = (triton (X : *fp32, I : *i32) {
    x = tl.load(X)
    i = tl.load(I)
    if b:
        tl.store(X, x * n)
    else:
        tl.store(X, x * 0.3)
    if b:
        tl.store(I, i + True)
    else:
        tl.store(I, i + 2)
    if b:
        tl.store(I, i < 0.1)
    else:
        tl.store(I, i < 3)
    if b:
        tl.store(X, tl.full([], i, tl.float32))
    else:
        tl.store(X, tl.full([], 0.1, tl.float32))
  }).surfaceBody := rfl

/-! ### A comparison of Python numbers is one of doubles -/

/-- `0.1 * 3` is greater than `0.3` in double precision, and equal to it in fp32. -/
example (X I : RegionName) (b : Bool) : (triton (X : *fp32, I : *i32) {
    x = tl.load(X)
    tl.store(X, x * (0.7 if 0.1 * 3 > 0.3 else 0.5))
    if (0.1 if b else 0.05) * 3 > 0.3:
        tl.store(I, 1)
  }).surfaceBody = (triton (X : *fp32, I : *i32) {
    x = tl.load(X)
    tl.store(X, x * (0.7 if True else 0.5))
    if (True if b else False):
        tl.store(I, 1)
  }).surfaceBody := rfl

/-- A constexpr float is compared as a double. -/
example (I : RegionName) (r : ℝ) : (triton (I : *i32) {
    if r > 0.3:
        tl.store(I, 1)
  }).surfaceBody.map (fun s => match s with | .ifThen c _ => some c | _ => none) = [some (
    .gt .real .nil (.withPrecision .real .fp64 (.const r)) (.withPrecision .real .fp64 (.const 0.3)))] := rfl

/-- Python rounds `n * 0.1` to a double before it compares, and compares an integer with a
float exactly. -/
example (I : RegionName) (n : Nat) (k : Int) : (triton (I : *i32) {
    if n * 0.1 > 0.3:
        tl.store(I, 1)
    if k > 9007199254740992.0:
        tl.store(I, 1)
  }).surfaceBody.map (fun s => match s with | .ifThen c _ => some c | _ => none) = [
    some (.gt .real .nil (.withPrecision .real .fp64 (.mul .real .nil (.const (n : ℝ)) (.const 0.1)))
      (.withPrecision .real .fp64 (.const 0.3))),
    some (.constBool (decide (k > 9007199254740992)))] := rfl

/-- Python integers have no limit: neither side is a constant of the kernel. -/
example (I : RegionName) (n : Nat) : (triton (I : *i32) {
    if n < 1e20:
        tl.store(I, 1)
  }).surfaceBody.map (fun s => match s with | .ifThen c _ => some c | _ => none) =
    [some (.constBool (decide ((n : Int) < 100000000000000000000)))] := rfl

/-- A comparison of floats is the integer 0 or 1 in arithmetic. -/
example (I : RegionName) (n : Nat) : (triton (I : *i32) {
    i = tl.load(I)
    tl.store(I, (n > 2.5) & (i > 1))
    tl.store(I, (n > 2.5) + 1)
    tl.store(I, -(True > 0.5) + i)
  }).surfaceBody.length = 4 := rfl

/-! ### `tl.fma` of Python numbers is an fp32 operation -/

example (X : RegionName) (b : Bool) : (triton (X : *fp32) {
    x = tl.load(X)
    tl.store(X, tl.fma(x if b else 2.0, x if b else 3, 0.1))
  }).surfaceBody = (triton (X : *fp32) {
    x = tl.load(X)
    if b:
        tl.store(X, tl.fma(x, x, 0.1))
    else:
        tl.store(X, tl.fma(tl.cast(2.0, tl.float32), tl.cast(3, tl.float32), tl.cast(0.1, tl.float32)))
  }).surfaceBody := rfl

/-! ### Beside a tensor each number has the type of the tensor, also outside the fp32 range -/

example (X G : RegionName) (b : Bool) : (triton (X : *fp32, G : *fp64) {
    x = tl.load(X)
    tl.store(G, x * (1e300 if b else 0.1))
  }).surfaceBody = (triton (X : *fp32, G : *fp64) {
    x = tl.load(X)
    tl.store(G, x * (tl.full([], 1e300, tl.float32) if b else tl.full([], 0.1, tl.float32)))
  }).surfaceBody := rfl

/-- The product is int8 for the number 2 and int32 for a tensor, under two conditions too. -/
example (C I : RegionName) (b : Bool) (n : Nat) : (triton (C : *i8, I : *i32) {
    c = tl.load(C)
    i = tl.load(I)
    tl.store(I, c * (i if b else (i if n > 3 else 2)))
  }).surfaceBody = (triton (C : *i8, I : *i32) {
    c = tl.load(C)
    i = tl.load(I)
    if b:
        tl.store(I, c * i)
    else:
        if n > 3:
            tl.store(I, c * i)
        else:
            tl.store(I, c * 2)
  }).surfaceBody := rfl

/-! ### Python has no quotient by zero, and that path has no value -/

example (X : RegionName) (b : Bool) : (triton (X : *fp32) {
    tl.store(X, 0.1 / (0 if b else 2))
  }).surfaceBody = [.ifThenElse (.constBool b)
    [.store .real [] (.region X (.constNat 0))
      (.compute (.alg .fp32 (.castFloat .real .real
        (.intToReal (.intRequire (.constBool Bool.false) (.constInt 0)))))) .none]
    (triton (X : *fp32) { tl.store(X, 0.1 / 2) }).surfaceBody] := rfl

/-- error: Triton rejects `/` between the Python float 0.1 and the Python integer 0: division by zero -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) { tl.store(X, 0.1 / 0) }

/-- `//` and `%` of integers too. -/
example (I : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  tl.store(I, i + 7 // (0 if b else 2))
  tl.store(I, i + 7 % (0 if b else 2))
}



/-! ### The value of `tl.full` -/

example (X : RegionName) (b : Bool) : (triton (X : *fp32) {
    x = tl.load(X)
    r = tl.full([], x if b else 0.1, tl.float32)
    s = tl.full([4], 3 if b else x, tl.float64)
  }).surfaceBody = (triton (X : *fp32) {
    x = tl.load(X)
    r = tl.full([], tl.cast(x, tl.float32) if b else tl.full([], 0.1, tl.float32), tl.float32)
    s = tl.full([4], tl.full([], 3, tl.float64) if b else tl.cast(x, tl.float64), tl.float64)
  }).surfaceBody := rfl

/-! ### An fp32 choice is written as before -/

example (X : RegionName) (b : Bool) : (triton (X : *fp32) {
    x = tl.load(X)
    r = x * (x if b else 0.1)
  }).surfaceBody.drop 1 = [
    .assign .real [] "r" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.ite (.constBool b) (.ref .real [] "x") (.const 0.1)))))] := rfl

/-! ### An integer that fp32 does not hold stays exact beside fp64 -/

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, 0.1 if b else 16777217)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    if b:
        r = tl.maximum(g, 0.1)
    else:
        r = tl.maximum(g, 16777217)
  }).surfaceBody := rfl

example (G : RegionName) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, 16777217)
  }).surfaceBody.drop 1 = [.assign .real [] "r" (.compute (.alg .fp64
    (.maximumFloat .real .nil (.ref .real [] "g") (.const 16777217))))] := rfl

/-! ### Beside fp16, `tl.maximum` keeps the type for an integer and not for a float -/

example (H : RegionName) (b : Bool) : ComputeKernel := triton (H : *fp16) {
  h = tl.load(H)
  tl.store(H, tl.maximum(h, 3001 if b else 2))
  tl.store(H, tl.where(h == (1 if b else 2), h, 0.0))
}

/-- The result is fp32 for the float and fp16 for the integer, and the product too. -/
example (H X : RegionName) (b : Bool) : (triton (H : *fp16, X : *fp32) {
    h = tl.load(H)
    tl.store(H, tl.maximum(h, 0.1 if b else 2) * h)
    tl.store(X, tl.clamp(h, 0.1 if b else 0, 0.7))
  }).surfaceBody = (triton (H : *fp16, X : *fp32) {
    h = tl.load(H)
    if b:
        tl.store(H, tl.maximum(h, 0.1) * h)
    else:
        tl.store(H, tl.maximum(h, 2) * h)
    if b:
        tl.store(X, tl.clamp(h, 0.1, 0.7))
    else:
        tl.store(X, tl.clamp(h, 0, 0.7))
  }).surfaceBody := rfl

/-! ### The type of the result depends on the constexpr -/

/-- `v = (g if b else 0.1)`, then two statements, of which the second reads `v`. -/
def readOnce (X G : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  g = tl.load(G)
  v = g if b else 0.1
  tl.store(X, 1.0)
  tl.store(G, v * 0.7)
}

def readTensor (X G : RegionName) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  g = tl.load(G)
  v = g
  tl.store(X, 1.0)
  tl.store(G, v * 0.7)
}

def readNumber (X G : RegionName) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  g = tl.load(G)
  v = 0.1
  tl.store(X, 1.0)
  tl.store(G, v * 0.7)
}

/-- Only a statement that reads the variable is expanded for each type. -/
example (X G : RegionName) (b : Bool) :
    let tensor := (readTensor X G).surfaceBody
    let number := (readNumber X G).surfaceBody
    (readOnce X G b).surfaceBody = tensor.take 1 ++
      [.ifThenElse (.constBool b) ((tensor.drop 1).take 1) ((number.drop 1).take 1)] ++
      (tensor.drop 2).take 1 ++
      [.ifThenElse (.constBool b) (tensor.drop 3) (number.drop 3)] := rfl

/-- The number of statements in a kernel, those of both paths of an `if` included. -/
def statements : List ComputeStmt → Nat
  | [] => 0
  | .ifThenElse _ a b :: rest => statements a + statements b + statements rest + 1
  | _ :: rest => statements rest + 1

/-- Eight such assignments: the kernel grows with their number, not with that of the
values that the conditions have together. -/
example (X : RegionName) (n m k : Nat) : statements (triton (X : *fp32) {
    f = tl.load(X)
    v0 = 1 if n > 0 else 0.5
    v1 = 2 if n > 1 else 0.5
    v2 = 3 if n > 2 else 0.5
    v3 = 4 if m > 1 else 0.5
    v4 = 5 if m > 2 else 0.5
    v5 = 6 if k > 0 else 0.5
    v6 = 7 if k > 1 else 0.5
    v7 = 8 if n > 7 else 0.5
    tl.store(X, f * v0 * v1 * v2 * v3 * v4 * v5 * v6 * v7)
  }).surfaceBody = 50 := by simp [ComputeKernel.surfaceBody, statements]

/-- Choices of one type do not count where another choice decides a type. -/
example (H X : RegionName) (b : Bool) (n m k : Nat) : ComputeKernel := triton (H : *fp16, X : *fp32) {
  h = tl.load(H)
  f = tl.load(X)
  tl.store(X, tl.maximum(h, 0.0 if b else 1) + (f if n > 0 else 0.5) + (f if n > 1 else 0.5) + (f if n > 2 else 0.5)
    + (f if m > 1 else 0.5) + (f if m > 2 else 0.5) + (f if k > 0 else 0.5) + (f if k > 1 else 0.5))
  tl.store(X, tl.maximum(h, 0.5 if n > 0 else 1) + tl.maximum(h, 0.5 if n > 1 else 1) + tl.maximum(h, 0.5 if n > 2 else 1)
    + tl.maximum(h, 0.5 if m > 1 else 1) + tl.maximum(h, 0.5 if m > 2 else 1) + tl.maximum(h, 0.5 if k > 0 else 1))
}

/-- A Python number from choices under nine conditions. -/
example (X : RegionName) (n m k : Nat) : ComputeKernel := triton (X : *fp32) {
  f = tl.load(X)
  tl.store(X, f + (0.1 + (0.1 if n > 0 else 0.7) + (0.1 if n > 1 else 0.7) + (0.1 if n > 2 else 0.7)
    + (0.1 if m > 1 else 0.7) + (0.1 if m > 2 else 0.7) + (0.1 if k > 0 else 0.7) + (0.1 if k > 1 else 0.7)
    + (0.1 if n > 7 else 0.7) + (0.1 if m > 7 else 0.7)))
}

/-! ### A path that Triton rejects has no value -/

/-- What stands in place of the statement on that path: a required condition that is false. -/
def rejected : ComputeStmt :=
  .alg (.ifThen (.lt .nat .nil (.natRequire (.constBool Bool.false) (.constNat 1)) (.constNat 0)) [])

/-- The integer becomes a float in the loop. -/
example (X : RegionName) (b : Bool) : ((triton (X : *fp32) {
    f = tl.load(X)
    v = 1 if b else 0.5
    for j in range(3):
        v = v * f
    tl.store(X, v)
  }).surfaceBody[2]?.map fun s => match s with | .ifThenElse c a _ => some (c, a) | _ => none) =
    some (some (.constBool b, [rejected])) := rfl

/-- The paths of an `if` on a tensor join for each value of the constexpr. -/
example (G : RegionName) (b : Bool) : ((triton (G : *fp64) {
    g = tl.load(G)
    if g > 1:
        v = g if b else 0.1
    else:
        v = g
    tl.store(G, v * 0.7)
  }).surfaceBody[1]?.map fun s => match s with | .ifThenElse c _ a => some (c, a) | _ => none) =
    some (some (.constBool b, [rejected])) := rfl

/-- A block pointer to fp64 takes no fp32 number. -/
example (G : RegionName) (b : Bool) : ((triton (G : *fp64) {
    p = tl.make_block_ptr(G, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
    tl.store(p, tl.load(G + tl.arange(0, 4)) if b else 0.1)
  }).surfaceBody.getLast?.map fun s => match s with | .ifThenElse c _ a => some (c, a) | _ => none) =
    some (some (.constBool b, [rejected])) := rfl

/-- `tl.clamp` takes no integers, `tl.broadcast_to` no number, and int32 no 3000000000. -/
example (I X : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, X : *fp32) {
  tl.store(X, tl.clamp(tl.load(I), 0 if b else 0.5, 5))
}

example (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  v = tl.broadcast_to(x if b else 0.1, [4])
}

example (I X : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, X : *fp32) {
  tl.store(X, tl.load(I) + (3000000000 if b else 0.5))
}

/-- error: Triton rejects tl.store of fp16 to a block pointer to fp64: the value is fp16 and memory holds fp64; cast the value. This is so if `b` is true; Triton rejects the kernel in every other case too -/
#guard_msgs in
example (H G : RegionName) (b : Bool) : ComputeKernel := triton (H : *fp16, G : *fp64) {
  h = tl.load(H + tl.arange(0, 4))
  p = tl.make_block_ptr(G, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  tl.store(p, h if b else 0.1)
}

/-! ### Two tensors of different types -/

example (X G : RegionName) (b : Bool) : (triton (X : *fp32, G : *fp64) {
    f = tl.load(X)
    g = tl.load(G)
    tl.store(G, (g if b else f) * 0.1)
  }).surfaceBody = (triton (X : *fp32, G : *fp64) {
    f = tl.load(X)
    g = tl.load(G)
    if b:
        tl.store(G, g * 0.1)
    else:
        tl.store(G, f * 0.1)
  }).surfaceBody := rfl

/-! ### Python computes on two integers without a limit, and rounds down -/

example (I L : RegionName) (b : Bool) : (triton (I : *i32, L : *i64) {
    i = tl.load(I)
    tl.store(L, (-7 if b else i) // 2)
    tl.store(L, (-7 if b else i) % 3)
    tl.store(L, (2147483647 if b else i) + 1)
    tl.store(L, -(-2147483648 if b else i))
  }).surfaceBody = (triton (I : *i32, L : *i64) {
    i = tl.load(I)
    if b:
        tl.store(L, -7 // 2)
    else:
        tl.store(L, i // 2)
    if b:
        tl.store(L, -7 % 3)
    else:
        tl.store(L, i % 3)
    if b:
        tl.store(L, 2147483647 + 1)
    else:
        tl.store(L, i + 1)
    if b:
        tl.store(L, 2147483648)
    else:
        tl.store(L, -i)
  }).surfaceBody := rfl

/-- A small number gives the same as a tensor, and the choice stays in its place. -/
example (I L : RegionName) (b : Bool) : (triton (I : *i32, L : *i64) {
    i = tl.load(I)
    tl.store(L, (5 if b else i) + 1)
  }).surfaceBody.length = 2 := rfl

/-- A block pointer converts no stored value: only a choice in fp32 has one type. -/
example (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  x = tl.load(p)
  tl.store(p, x if b else 0.1)
}

/-! ### An integer beside a Bool tensor is a tensor of its own type -/

example (T L : RegionName) : (triton (T : *i1, L : *i64) {
    t = tl.load(T)
    tl.store(L, t & 3000000000)
    tl.store(L, t - 5000000000)
    tl.store(L, tl.where(t, 3000000000, t))
    tl.store(L, t // 3000000000)
  }).surfaceBody = (triton (T : *i1, L : *i64) {
    t = tl.load(T)
    tl.store(L, t.to(tl.uint32) & 3000000000)
    tl.store(L, t.to(tl.int64) - 5000000000)
    tl.store(L, tl.where(t, 3000000000, t.to(tl.uint32)))
    tl.store(L, t.to(tl.uint32) // 3000000000)
  }).surfaceBody := rfl

/-- error: Triton rejects `//` between int1 and the Python integer 5: int1 and int32 differ in signedness; cast one of them -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, t // 5)
}

/-- `tl.cdiv(x, div)` is `(x + (div - 1)) // div`: `t - 1` is int32, and so is the dividend. -/
example (T L : RegionName) (b : Bool) : (triton (T : *i1, L : *i64) {
    t = tl.load(T)
    tl.store(L, tl.cdiv(t, 3000000000 if b else 4000000000))
  }).surfaceBody = (triton (T : *i1, L : *i64) {
    t = tl.load(T)
    if b:
        tl.store(L, tl.cdiv(t, 3000000000))
    else:
        tl.store(L, tl.cdiv(t, 4000000000))
  }).surfaceBody := rfl

/-- error: Triton rejects tl.cdiv between the Python integer 3000000000 and int1: int32 holds only -2147483648 to 2147483647 -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, tl.cdiv(3000000000, t))
}

/-- error: Triton rejects `//` between int1 and the Python integer 5000000000: int1 and int64 differ in signedness; cast one of them -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, t // 5000000000)
}

/-- error: Triton rejects `&` between int1 and the Python integer 99999999999999999999: the integer does not fit 64 bits -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, t & 99999999999999999999)
}

/-! ### A `tl.static_range` loop is written out where an iteration changes a type

Triton unrolls the loop, so both values of `b` have a kernel. -/

example (L : RegionName) (b : Bool) : (triton (L : *i64, W : i64) {
    y = W
    for s in tl.static_range(2):
        if b:
            y = 2
    tl.store(L, 3)
  }).surfaceBody = (triton (L : *i64, W : i64) {
    y = W
    s = 0
    if b:
        y = 2
    s = 1
    if b:
        y = 2
    tl.store(L, 3)
  }).surfaceBody := rfl

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.NumbersInChoices
