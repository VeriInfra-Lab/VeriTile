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

/-! ### Python has no quotient by zero, and that path has no value -/

example (X : RegionName) (b : Bool) : (triton (X : *fp32) {
    tl.store(X, 0.1 / (0 if b else 2))
  }).surfaceBody = [.ifThenElse (.constBool b)
    [.store .real [] (.region X (.constNat 0))
      (.compute (.alg .fp32 (.castFloat .real .real
        (.intToReal (.intRequire (.constBool Bool.false) (.constInt 0)))))) .none]
    (triton (X : *fp32) { tl.store(X, 0.1 / 2) }).surfaceBody] := rfl

/-- error: division by zero: Python raises ZeroDivisionError when Triton compiles this -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) { tl.store(X, 0.1 / 0) }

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

/-! ### An integer that fp32 does not hold is converted once -/

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, 0.1 if b else 16777217)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    if b:
        r = tl.maximum(g, 0.1)
    else:
        r = tl.maximum(g, tl.cast(16777217, tl.float64))
  }).surfaceBody := rfl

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

/-- The statements after the assignment are expanded for each type. -/
example (X G : RegionName) (b : Bool) (n : Nat) : (triton (X : *fp32, G : *fp64) {
    x = tl.load(X)
    g = tl.load(G)
    v = g if b else 0.1
    w = x * (g if n > 3 else 0.1)
    tl.store(G, v * 0.7 + w * 0.7)
  }).surfaceBody = (triton (X : *fp32, G : *fp64) {
    x = tl.load(X)
    g = tl.load(G)
    if b:
        v = g
        if n > 3:
            w = x * g
            tl.store(G, v * 0.7 + w * 0.7)
        else:
            w = x * 0.1
            tl.store(G, v * 0.7 + w * 0.7)
    else:
        v = 0.1
        if n > 3:
            w = x * g
            tl.store(G, v * 0.7 + w * 0.7)
        else:
            w = x * 0.1
            tl.store(G, v * 0.7 + w * 0.7)
  }).surfaceBody := rfl

/-- Also where the choice stands in a path of another condition, or an `if` makes it. -/
example (X G : RegionName) (b : Bool) (n : Nat) : (triton (X : *fp32, G : *fp64) {
    g = tl.load(G)
    if b:
        v = g if n > 3 else 0.1
        w = v
    else:
        v = g
    tl.store(G, v * 0.7)
  }).surfaceBody = (triton (X : *fp32, G : *fp64) {
    g = tl.load(G)
    if b:
        if n > 3:
            v = g
            w = v
            tl.store(G, v * 0.7)
        else:
            v = 0.1
            w = v
            tl.store(G, v * 0.7)
    else:
        v = g
        tl.store(G, v * 0.7)
  }).surfaceBody := rfl

/-- error: if: a compile-time condition inside this `if` gives `v` values of different types, and the DSL needs one type where the paths of this `if` join. Convert them explicitly -/
#guard_msgs in
example (G : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64) {
  g = tl.load(G)
  if g > 1:
      v = g if b else 0.1
  else:
      v = g
  tl.store(G, v * 0.7)
}

/-- error: conditional expression: under a condition that is a tensor the two branches must have one float type; Triton rejects this (inconsistent types) -/
#guard_msgs in
example (G : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64) {
  g = tl.load(G)
  v = g if g > 1 else (g if b else 0.1)
}

/-- A block pointer converts no stored value: only a choice in fp32 has one type. -/
example (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  x = tl.load(p)
  tl.store(p, x if b else 0.1)
}

/-- error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly -/
#guard_msgs in
example (G : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64) {
  p = tl.make_block_ptr(G, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  g = tl.load(p)
  tl.store(p, g if b else 0.1)
}

/-- error: tl.broadcast_to: this is a compile-time constant for some values of the constexprs, and Triton rejects those kernels. Assign it to a variable first -/
#guard_msgs in
example (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  v = tl.broadcast_to(x if b else 0.1, [4])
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

/-- error: runtime integer division: Triton rejects `/`, `//` and `%` between a Bool, which is unsigned, and a signed integer. Convert one of them explicitly -/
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

/-- error: tl.cdiv: with a Bool divisor the dividend becomes a signed integer, and Triton rejects a signed integer divided by a Bool. Convert the divisor with .to(...) -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, tl.cdiv(3000000000, t))
}

/-- error: runtime integer division: Triton rejects `/`, `//` and `%` between a Bool, which is unsigned, and a signed integer. Convert one of them explicitly -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, t // 5000000000)
}

/-- error: Python integer 99999999999999999999 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs in
example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T)
  tl.store(L, t & 99999999999999999999)
}

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.NumbersInChoices
