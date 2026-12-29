import VeriTile.Triton

/-!
Long sums, differences and products. Each operand is expanded once, so the work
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

end VeriTile.Tests.LongArithmetic
