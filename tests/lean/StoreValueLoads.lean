import VeriTile.Triton

/-!
A `tl.load` written inside the value of `tl.store`, or as `other`, reads its
own region's element type, as in Triton 3.7.1. It used to be read at the
type of the store's destination.
-/

namespace VeriTile.Tests.StoreValueLoads

open VeriTile.Triton

def stores (X H I U : RegionName) : ComputeKernel :=
    triton (X : *fp32, H : *bf16, I : *i32, U : *u8) {
  o = tl.arange(0, 4)
  tl.store(X + o, tl.load(I + o) + 1)
  tl.store(X + o, tl.load(H + o))
  r = tl.load(X + o, mask=o < 2, other=tl.load(H + o))
  b = tl.load(U + o, mask=o < 2, other=300)
}

/-- The int32 load is an integer load, the sum is integer, and the store
converts the result to fp32. -/
example (X H I U : RegionName) : (stores X H I U).surfaceBody[1]? = some
    (.store .real [4] (.region X (.ref .nat [4] "o"))
      (.compute (.alg .fp32 (.intToReal (.intFit IntType.i32 (.add .int .scalarR
        (.load .int (.region (Region.cast I) (.ref .nat [4] "o")) .none) (.constInt 1))))))
      .none) := rfl

/-- The bf16 load is a bf16 load, widened for the fp32 store. -/
example (X H I U : RegionName) : (stores X H I U).surfaceBody[2]? = some
    (.store .real [4] (.region X (.ref .nat [4] "o"))
      (.compute (.alg .fp32 (.castFloat .bf16 .real
        (.load .bf16 (.region (Region.cast H) (.ref .nat [4] "o")) .none))))
      .none) := rfl

/-- A bf16 load as `other` beside fp32 storage is a bf16 load, widened. -/
example (X H I U : RegionName) : (stores X H I U).surfaceBody[3]? = some
    (.assign .real [4] "r" (.compute (.load .fp32 (.region X (.ref .nat [4] "o"))
      (.maskOther (.lt .nat .scalarR (.ref .nat [4] "o") (.constNat 2))
        (.castFloat .bf16 .real
          (.load .bf16 (.region (Region.cast H) (.ref .nat [4] "o")) .none)))))) := rfl

/-- 300 as `other` beside uint8 storage is 44. -/
example (X H I U : RegionName) : (stores X H I U).surfaceBody[4]? = some
    (.assign .nat [4] "b" (.alg (.load .nat (.region (Region.cast U) (.ref .nat [4] "o"))
      (.maskOther (.lt .nat .scalarR (.ref .nat [4] "o") (.constNat 2))
        (.broadcast (.constNat 44) [4]))))) := rfl

/-- error: Triton rejects tl.arange from the Python integer 0 to the Python integer 6: the length is not a power of two -/
#guard_msgs (error) in
def oddLength : ComputeKernel := triton {
  o = tl.arange(0, 6)
}

/-- error: Triton rejects tl.arange from the Python integer 4 to the Python integer 4: the end must be greater than the start -/
#guard_msgs (error) in
def emptyRange : ComputeKernel := triton {
  o = tl.arange(4, 4)
}

/-- error: Triton rejects tl.arange from the Python integer -4 to the Python integer 4: both ends must lie between 0 and 4294967295 -/
#guard_msgs (error) in
def negativeStart : ComputeKernel := triton {
  o = tl.arange(-4, 4)
}

/-- error: Triton rejects tl.arange from the Python integer 4294967296 to the Python integer 4294967300: both ends must lie between 0 and 4294967295 -/
#guard_msgs (error) in
def wideBounds : ComputeKernel := triton {
  o = tl.arange(4294967296, 4294967300)
}

/-- error: tl.program_id: the axis must be 0, 1 or 2 but got 3: Triton rejects this -/
#guard_msgs (error) in
def gridAxis : ComputeKernel := triton {
  p = tl.program_id(3)
}

/-- error: tl.num_programs: the axis must be 0, 1 or 2 but got 3: Triton rejects this -/
#guard_msgs (error) in
def gridCount : ComputeKernel := triton {
  p = tl.num_programs(axis=3)
}

/-- error: tl.arange: missing a required argument: 'end' -/
#guard_msgs (error) in
def oneArgument : ComputeKernel := triton {
  o = tl.arange(4)
}

/-- error: tensor shape: the dimension 3 is not a power of 2: Triton rejects this -/
#guard_msgs (error) in
def oddFull : ComputeKernel := triton {
  z = tl.full([3], 0.0, dtype=tl.float32)
}

/-- error: tensor shape: 2097152 elements exceed Triton's maximum of 1048576: Triton rejects this -/
#guard_msgs (error) in
def largeFull : ComputeKernel := triton {
  z = tl.full([1024, 2048], 0.0, dtype=tl.float32)
}

/-- error: Triton rejects tl.arange from the Python integer 0 to the Python integer 2097152: a block has at most 1048576 elements -/
#guard_msgs (error) in
def largeRange : ComputeKernel := triton {
  o = tl.arange(0, 2097152)
}

/-- A zero dimension passes Triton's power-of-2 test (`0 & -1 = 0`). -/
def zeroFull : ComputeKernel := triton {
  z = tl.full([0], 0.0, dtype=tl.float32)
}

def positionalFull : ComputeKernel := triton {
  z = tl.full([4], 0.0, tl.float32)
}

def keywordFull : ComputeKernel := triton {
  z = tl.full([4], 0.0, dtype=tl.float32)
}

/-- Triton's `full(shape, value, dtype)` takes the dtype positionally too. -/
example : positionalFull = keywordFull := rfl

/-- error: tl.dot: operands of rank 4: Triton rejects this (both inputs must be 2D or 3D) -/
#guard_msgs (error) in
def rankFourDot : ComputeKernel := triton {
  a = tl.zeros([2, 2, 16, 16], dtype=tl.float32)
  b = tl.zeros([2, 2, 16, 16], dtype=tl.float32)
  c = tl.dot(a, b)
}

def lastAxisNegative : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sum(x, axis=-1)
  m = tl.max(x, axis=-2)
  c = tl.cumsum(x, axis=-1)
}

def lastAxisPositive : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sum(x, axis=1)
  m = tl.max(x, axis=0)
  c = tl.cumsum(x, axis=1)
}

/-- Triton wraps a negative reduction or scan axis by the rank. -/
example : lastAxisNegative = lastAxisPositive := rfl

def argAxisNegative : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  a = tl.argmax(x, axis=-1)
  b = tl.argmin(x, -2)
  c = tl.argmax(x, -1, tie_break_left=True)
}

def argAxisPositive : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  a = tl.argmax(x, axis=1)
  b = tl.argmin(x, 0)
  c = tl.argmax(x, 1, tie_break_left=True)
}

/-- `tl.argmax` and `tl.argmin` wrap a negative axis the same way. -/
example : argAxisNegative = argAxisPositive := rfl

/-- error: tl.argmin: axis `-3` out of bounds for rank 2: Triton rejects this -/
#guard_msgs (error) in
def argAxisBelowRank : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  b = tl.argmin(x, axis=-3)
}

/-- error: tl.sum: axis `-3` out of bounds for rank 2: Triton rejects this -/
#guard_msgs (error) in
def axisBelowRank : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sum(x, axis=-3)
}

def negativeViewAxes : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  e = tl.expand_dims(x, -1)
  f = tl.expand_dims(x, axis=-3)
  g = tl.flip(x, -1)
  h = tl.flip(x, dim=-2)
}

def positiveViewAxes : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  e = tl.expand_dims(x, 2)
  f = tl.expand_dims(x, axis=0)
  g = tl.flip(x, 1)
  h = tl.flip(x, dim=0)
}

/-- Triton wraps a negative `expand_dims` axis by the result rank and a
negative `flip` dim by the input rank. -/
example : negativeViewAxes = positiveViewAxes := rfl

/-- error: tl.expand_dims: axis `-4` out of bounds for rank 2: Triton rejects this -/
#guard_msgs (error) in
def expandBelowRank : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  e = tl.expand_dims(x, -4)
}

/-- error: tl.flip: axis `-3` out of bounds for rank 2 -/
#guard_msgs (error) in
def flipBelowRank : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  g = tl.flip(x, -3)
}

/-- error: Triton rejects `//` between fp32 and fp32: it needs integers, and the common type is fp32 -/
#guard_msgs (error) in
def floatFloorDiv : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.zeros([4], dtype=tl.float32)
  z = x // y
}

/-- error: Triton rejects `&` between fp32 and fp32: it needs integers, and the common type is fp32 -/
#guard_msgs (error) in
def floatBitAnd : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.zeros([4], dtype=tl.float32)
  z = x & y
}

/-- error: Triton rejects `<<` between fp32 and fp32: it needs integers, and the common type is fp32 -/
#guard_msgs (error) in
def floatShift : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.zeros([4], dtype=tl.float32)
  z = x << y
}

/-- error: Triton rejects `~` on fp32: it needs an integer -/
#guard_msgs (error) in
def floatInvert : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.zeros([4], dtype=tl.float32)
  z = ~x
}

/-- error: tl.flip: got an unexpected keyword argument 'axis' -/
#guard_msgs (error) in
def flipAxisKeyword : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  g = tl.flip(x, axis=0)
}

/-- error: tl.argmax: missing a required argument: 'axis' -/
#guard_msgs (error) in
def argmaxNoAxis : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  i = tl.argmax(x)
}

/-- error: tl.sort: got an unexpected keyword argument 'axis' -/
#guard_msgs (error) in
def sortAxisKeyword : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  s = tl.sort(x, axis=0)
}

/-- error: tl.sort: dim 0 is not the last dimension 1: Triton sorts only along the last dimension -/
#guard_msgs (error) in
def sortLeadingDim : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sort(x, dim=0)
}

/-- error: tl.sort: dim -1 is not the last dimension 1: Triton sorts only along the last dimension -/
#guard_msgs (error) in
def sortNegativeDim : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sort(x, -1)
}

def sortDefault : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sort(x)
}

def sortLast : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  s = tl.sort(x, dim=1, descending=False)
}

/-- Triton sorts along the last dimension when `dim` is omitted. -/
example : sortDefault = sortLast := rfl

/-- error: tl.load: got an unexpected keyword argument 'dtype'; the element type of a pointer stands in the header, `triton (X : *fp32)`, or in the call signature -/
#guard_msgs (error) in
def loadDTypeConflict (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o, dtype=tl.float16)
  tl.store(Y + o, x.to(tl.float32))
}

/-- error: tl.load: got an unexpected keyword argument 'dtype'; the element type of a pointer stands in the header, `triton (X : *fp32)`, or in the call signature -/
#guard_msgs (error) in
def loadDTypeConflictCast (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  tl.store(Y + o, tl.load(X + o, dtype=tl.float16).to(tl.float32))
}

/-- error: tl.store: got an unexpected keyword argument 'dtype' -/
#guard_msgs (error) in
def storeDType (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  tl.store(Y + o, tl.load(X + o), dtype=tl.float32)
}

/-- An int64 load nested in an address keeps the signed channel when the
region is declared, as Triton's int64 arithmetic does. -/
def nestedInt64Index (x p o : RegionName) : ComputeKernel :=
    triton (x : *fp32, p : *i64, o : *fp32) {
  z = tl.arange(0, 4)
  v = tl.load(x + (z + (tl.load(p + z) % 1024)))
  tl.store(o + z, v)
}

theorem nested_int64_index_signed (x p o : RegionName) :
    (nestedInt64Index x p o).surfaceBody[1]? = some
      (.assign .real [4] "v" (.compute (.load .fp32
        (.region x (Op.accessOffset (.intFit IntType.i64 (.add .int (.consSame .nil)
          (.castNatToInt (.ref .nat [4] "z"))
          (.tritonMod .int .scalarR
            (.load .int (.region (Region.cast p) (.ref .nat [4] "z")) .none)
            (.constInt 1024))))))
        .none))) := rfl

-- Triton 3.7.1 `tl.fma` turns a Python float literal into an fp32 tensor
-- and an integer literal into an int32 tensor before promotion.
def fmaFloatLiterals : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(x, 2.0, 1.0)
}

def fmaFloatLiteralsExplicit : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(tl.cast(x, tl.float32), tl.cast(2.0, tl.float32), tl.cast(1.0, tl.float32))
}

example : fmaFloatLiterals = fmaFloatLiteralsExplicit := rfl

def fmaIntegerLiteralsHalf : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(x, 3, 1)
}

def fmaIntegerLiteralsHalfExplicit : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(x, tl.cast(3, tl.float16), tl.cast(1, tl.float16))
}

example : fmaIntegerLiteralsHalf = fmaIntegerLiteralsHalfExplicit := rfl

def fmaIntegerLiteralsBF16 : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.bfloat16)
  y = tl.fma(x, 3, 1)
}

def fmaIntegerLiteralsBF16Explicit : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.bfloat16)
  y = tl.fma(tl.cast(x, tl.float32), tl.cast(3, tl.float32), tl.cast(1, tl.float32))
}

example : fmaIntegerLiteralsBF16 = fmaIntegerLiteralsBF16Explicit := rfl

/-- Beside both bf16 and fp16 the order of the operands decides: bf16 meets fp16
first here, and the literal becomes fp16. -/
def fmaIntegerLiteralMixedNarrow : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.bfloat16)
  h = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(x, h, 1)
  z = tl.fma(1, x, h)
}

def fmaIntegerLiteralMixedNarrowExplicit : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.bfloat16)
  h = tl.zeros([4], dtype=tl.float16)
  y = tl.fma(x.to(tl.float16), h, tl.cast(1, tl.float16))
  z = tl.fma(tl.cast(1, tl.float32), x.to(tl.float32), h.to(tl.float32))
}

example : fmaIntegerLiteralMixedNarrow = fmaIntegerLiteralMixedNarrowExplicit := rfl

end VeriTile.Tests.StoreValueLoads
