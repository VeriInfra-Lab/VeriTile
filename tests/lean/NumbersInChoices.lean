import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

/-! A Python number in a choice on constexprs, `x if b else 0.1`, has the type that
Triton 3.7.1 gives the number alone in the same place. Each accepted kernel is
compared with one that writes the type at every value. Expected conversions were read
from the IR of Triton 3.7.1. -/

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
    tl.store(G + 8, g if b else tl.cast(0.1, tl.float64))
  }).surfaceBody := rfl

/-- The number is not the double: `tl.full` at fp64 stores another value. -/
example (G : RegionName) : (triton (G : *fp64) { tl.store(G, tl.cast(0.1, tl.float64)) }).surfaceBody ≠
    (triton (G : *fp64) { tl.store(G, tl.full([], 0.1, tl.float64)) }).surfaceBody := by
  intro h; cases h

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, g if b else 0.1)
    s = tl.where(g < (0.3 if b else g), g, g)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.maximum(g, g if b else tl.cast(0.1, tl.float64))
    s = tl.where(g < (tl.cast(0.3, tl.float64) if b else g), g, g)
  }).surfaceBody := rfl

example (G : RegionName) (b : Bool) : (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.load(G, mask=g > 0, other=(g if b else 0.1))
    s = tl.load(G, mask=g > 0, other=(0.2 if b else 0.1))
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = tl.load(G, mask=g > 0, other=tl.cast(g if b else tl.cast(0.1, tl.float64), tl.float64))
    s = tl.load(G, mask=g > 0, other=tl.cast(0.2 if b else 0.1, tl.float64))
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
    r = tl.maximum(g, tl.cast(0.1, tl.float64) if b else tl.cast(16777217, tl.float64))
  }).surfaceBody := rfl

/-! ### Beside fp16, `tl.maximum` keeps the type for an integer and not for a float -/

example (H : RegionName) (b : Bool) : ComputeKernel := triton (H : *fp16) {
  h = tl.load(H)
  tl.store(H, tl.maximum(h, 3001 if b else 2))
  tl.store(H, tl.where(h == (1 if b else 2), h, 0.0))
}

/-- error: conditional expression: for some values of the constexprs this is a Python float and for others a Python integer, and beside a tl.float16 tensor the result is fp32 for the float and fp16 for the integer; write the integer as a float -/
#guard_msgs in
example (H : RegionName) (b : Bool) : ComputeKernel := triton (H : *fp16) {
  h = tl.load(H)
  tl.store(H, tl.maximum(h, 0.1 if b else 2) * h)
}

/-! ### The type of the result depends on the constexpr -/

/-- error: conditional expression: for some values of the constexprs this is a Python number and for others a tl.float64 tensor, so the type of the result would depend on them; write `tl.full([], …, tl.float64)` for the number -/
#guard_msgs in
example (G : RegionName) (b : Bool) : ComputeKernel := triton (G : *fp64) {
  g = tl.load(G)
  v = g if b else 0.1
}

/-- error: conditional expression: for some values of the constexprs this is a Python number and for others a tl.float64 tensor, so the type of the result would depend on them; write `tl.full([], …, tl.float64)` for the number -/
#guard_msgs in
example (X G : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  x = tl.load(X)
  g = tl.load(G)
  v = x * (g if b else 0.1)
}

/-- error: conditional expression: for some values of the constexprs this is a Python number and for others a tl.float64 tensor, so the type of the result would depend on them; write `tl.full([], …, tl.float64)` for the number -/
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

/-- error: conditional expression: for some values of the constexprs this is a Python number and for others a tl.float64 tensor, so the type of the result would depend on them; write `tl.full([], …, tl.float64)` for the number -/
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
