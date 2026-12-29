import VeriTile.Triton

/-!
Long sums, differences and products, and long chains of conversions. Each operand
is expanded once, also where a rule asks for its type or converts it, so the work
grows with the number of operands and does not double with each one. If it
doubled, the kernels with 64 operands here would never finish.
-/

namespace VeriTile.Tests.LongArithmetic

open VeriTile.Triton VeriTile.Triton.DSL

set_option maxRecDepth 4000

def floatSum (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y)
}

def floatDifference (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y)
}

def floatProduct (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y)
}

def integerSum (X Y : RegionName) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y + x + y
    + x + y + x + y + x + y + x + y + x + y + x + y + x + y)
}

def integerDifference (X Y : RegionName) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y - x - y
    - x - y - x - y - x - y - x - y - x - y - x - y - x - y)
}

def integerProduct (X Y : RegionName) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  z = (x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y * x * y
    * x * y * x * y * x * y * x * y * x * y * x * y * x * y)
}

/-- A pointer minus uint8 values: every one is negated in its own type. -/
def pointerDifference (I E : RegionName) : ComputeKernel := triton (I : *i32, E : *u8) {
  q = tl.load(E)
  p = I + 8
  p = (p - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q)
  v = tl.load(I + 8 - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q
    - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q - q)
}

/-- `x`, `y`, `x`, … with `n` operators between them, grouped from the left as
Python groups them. -/
def leftToRight {α : Type} (op : α → α → α) (x y : α) : Nat → α
  | 0 => x
  | n + 1 => op (leftToRight op x y n) (if n % 2 = 0 then y else x)

/-- The expression is one fp32 sum per operator, from the left. -/
example (X Y : RegionName) : (floatSum X Y).surfaceBody[2]? = some (.assign .real [] "z" (.compute (.alg .fp32
    (leftToRight (.add .real .nil) (.ref .real [] "x") (.ref .real [] "y") 63)))) := rfl

/-- The other operations that hand their operands on, in one kernel. -/
def mixed (X Y : RegionName) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  bits = x ^ y ^ x ^ y ^ x ^ y ^ x ^ y ^ x ^ y ^ x ^ y ^ x ^ y ^ x ^ y
  quotients = x // y // x // y // x // y // x // y // x // y // x // y // x // y // x // y
  shifts = x >> y >> x >> y >> x >> y >> x >> y >> x >> y >> x >> y >> x >> y >> x >> y
  largest = tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(x, y), y), y), y), y), y), y), y), y), y), y), y)
  chosen = tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, tl.where(x > y, x, y), y), y), y), y), y), y), y), y), y), y), y)
  negative = -(-(-(-(-(-(-(-(-(-(-(-(x))))))))))))
}

def booleanOrder (X Y : RegionName) (b : Bool) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  p = x > y
  below = p < b
  chain = ((((((((((p < p) < p) < p) < p) < p) < p) < p) < p) < p) < p) < p
}

/-- Bool operands are compared as 0 and 1; each is converted once. -/
example (X Y : RegionName) (b : Bool) : (booleanOrder X Y b).surfaceBody[3]? = some (.assign .bool [] "below" (.alg
    (.lt .int .nil (.boolToInt (.ref .bool [] "p")) (.boolToInt (.constBool b))))) := rfl

/-- A named integer: a rule asks for the type of everything to its left. -/
def namedSum (I X : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, X : *fp32) {
  i = tl.load(I)
  x = tl.load(X)
  a = i + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n
  b = x + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n
  c = tl.program_id(0) + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n + n
}

example (I X : RegionName) (n : Nat) : (namedSum I X n).surfaceBody[3]? = some (.assign .real [] "b"
    (.compute (.alg .fp32 ((List.replicate 24 (.const n)).foldl (.add .real .nil) (.ref .real [] "x"))))) := rfl

/-- The index is a signed tensor there, and the operation is read a second time
with it written as one. -/
def indexBits (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  for s in range(0, 4):
    r = i ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s ^ s
}

/-- Every level converts what is inside it. -/
def conversions (I H T X U : RegionName) : ComputeKernel :=
    triton (I : *i32, H : *fp16, T : *i1, X : *fp32, U : *u32) {
  i = tl.load(I)
  h = tl.load(H)
  t = tl.load(T)
  x = tl.load(X)
  u = tl.load(U)
  a = ((((((((((i / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32) / 2).to(tl.int32)
  b = ((((((((((h / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16) / 2.0).to(tl.float16)
  c = ((((((((((((((((((((t + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0) + 1) > 0)
  d = ((((((((((((((((((((t * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0) * x) > 0.0)
  e = ((((((((((((((((((((t + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1) + u) > 1)
  f = tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(tl.sigmoid(x))))))))))
  g = tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(tl.clamp(x, 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5), 1, 2.5)
  j = tl.where(tl.where(tl.where(tl.where(tl.where(tl.where(tl.where(tl.where(tl.where(tl.where(x, x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0), x, 1.0)
  k = (x).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32).to(tl.int1).to(tl.float32)
  l = tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(tl.cdiv(u, 3), 3), 3), 3), 3), 3), 3), 3), 3), 3)
}

end VeriTile.Tests.LongArithmetic
