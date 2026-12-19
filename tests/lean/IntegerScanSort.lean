import VeriTile.Triton.DSL
import VeriTile.Triton.Semantics.TileOps

/-! `tl.cumsum`, `tl.cumprod` and `tl.sort` of integer tiles, as in Triton
3.7.1. `tl.cumsum` accumulates an element type narrower than 32 bits in 32
bits (`_sum_combine__u32_u32` for uint8) and keeps int32 and int64;
`tl.cumprod` keeps the element type (`_prod_combine__u8_u8`); `tl.sort`
moves the elements. The scans and the sort are exact on model integers, and
the result records the Triton type. -/
namespace VeriTile.Tests.IntegerScanSort
open VeriTile.Triton

example : ScanOp.evalInt .sum [1, 2, 3, -10] = -4 := by decide
example : ScanOp.evalInt .prod [2, -3, 4] = -24 := by decide

/-! ### `tl.cumsum` -/

def cumsumUInt8 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint8, O = tl.uint32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, 0))
}

/-- A uint8 running sum is a uint32 value: the exact scan, checked at 32 bits. -/
example (A O : RegionName) : (cumsumUInt8 A O).surfaceBody[2]? = some
    (.store .nat [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.natFit { ty := .u32 } (.castIntToNat
        (.scanInt .sum ⟨0, by simp⟩ .forward (.castNatToInt (.ref .nat [8] "x"))))))
      .none) := rfl

def cumsumInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, 0))
}

def cumsumInt32Axis (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, axis=0, reverse=False))
}

example (A O : RegionName) :
    (cumsumInt32 A O).surfaceBody = (cumsumInt32Axis A O).surfaceBody := rfl

def cumsumInt64IntoInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, 0, reverse=True))
}

def cumsumInt64IntoInt32Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(tl.cumsum(x, 0, reverse=True), tl.int32))
}

/-- An int64 running sum is an int64 value, truncated by the int32 store. -/
example (A O : RegionName) :
    (cumsumInt64IntoInt32 A O).surfaceBody = (cumsumInt64IntoInt32Explicit A O).surfaceBody := rfl

def cumsumAsFloat (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, 0, dtype=tl.float32))
}

def cumsumAsFloatExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x.to(tl.float32), 0))
}

example (A O : RegionName) :
    (cumsumAsFloat A O).surfaceBody = (cumsumAsFloatExplicit A O).surfaceBody := rfl

/-! ### `tl.cumprod` -/

#guard_msgs in
def cumprodInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumprod(x, 0))
}

def cumprodUInt8 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint8, O = tl.uint8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  y = tl.cumprod(x, 0)
  tl.store(O + o, y)
}

/-- A uint8 running product stays uint8: storing it into uint8 converts nothing. -/
example (A O : RegionName) : (cumprodUInt8 A O).surfaceBody[3]? = some
    (.store .nat [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .nat [8] "y")) .none) := rfl

/-! ### `tl.sort` -/

def sortUInt8 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint8, O = tl.uint8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.sort(x))
}

example (A O : RegionName) : (sortUInt8 A O).surfaceBody[2]? = some
    (.store .nat [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.castIntToNat (.sortInt ⟨0, by simp⟩ (.castNatToInt (.ref .nat [8] "x")))))
      .none) := rfl

def sortInt64Descending (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int64
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.sort(x, descending=True))
}

def sortInt64Flipped (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int64
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.flip(tl.sort(x), 0))
}

example (A O : RegionName) :
    (sortInt64Descending A O).surfaceBody = (sortInt64Flipped A O).surfaceBody := rfl

/-! ### Still rejected -/

/-- error: tl.cumsum: dtype mismatch -/
#guard_msgs in
def cumsumBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int1, O = tl.uint32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cumsum(x, 0))
}

end VeriTile.Tests.IntegerScanSort
