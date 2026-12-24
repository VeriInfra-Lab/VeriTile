import VeriTile.Triton

/-!
Forms whose expansion was corrected against Triton 3.7.1 running on a GPU
(`experiments/triton_differential`). Each is stated as the equality of the
kernel with the one that spells Triton's reading out.
-/

namespace VeriTile.Tests.GpuCheckedForms

open VeriTile.Triton

/-- Two Python integers in `tl.where`: 3000000000 is uint32 and 1 is int32,
and the result is uint32. -/
def whereLiterals (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(X + o)
  r = tl.where(i > 0, 3000000000, 1) + 2147483647
  tl.store(O + o, r.to(tl.int64))
}

def whereLiteralsWritten (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(X + o)
  r = tl.where(i > 0, tl.full([], 3000000000, tl.uint32), tl.full([], 1, tl.int32)) + 2147483647
  tl.store(O + o, r.to(tl.int64))
}

example (X O : RegionName) :
    (whereLiterals X O).surfaceBody = (whereLiteralsWritten X O).surfaceBody := rfl

/-- 2^63 is uint64. -/
def whereWide (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(X + o)
  r = tl.where(i > 0, 9223372036854775808, 0)
  tl.store(O + o, r.to(tl.int64))
}

def whereWideWritten (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(X + o)
  r = tl.where(i > 0, tl.full([], 9223372036854775808, tl.uint64), tl.full([], 0, tl.int32))
  tl.store(O + o, r.to(tl.int64))
}

example (X O : RegionName) :
    (whereWide X O).surfaceBody = (whereWideWritten X O).surfaceBody := rfl

/-- `tl.cdiv` on an unsigned tensor is `(x + (div - 1)) // div` in its type:
for uint8 200 and 127 the sum wraps and the quotient is 0. -/
def unsignedCdiv (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8, O = tl.int64
  o = tl.arange(0, 4)
  b = tl.load(B + o)
  r = tl.cdiv(b, 127)
  tl.store(O + o, r.to(tl.int64))
}

def unsignedCdivWritten (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8, O = tl.int64
  o = tl.arange(0, 4)
  b = tl.load(B + o)
  r = (b + 126) // 127
  tl.store(O + o, r.to(tl.int64))
}

example (B O : RegionName) :
    (unsignedCdiv B O).surfaceBody = (unsignedCdivWritten B O).surfaceBody := rfl

/-- `tl.cdiv` of a tensor read from int32 storage is accepted. -/
def signedCdiv (I O : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, O = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  r = tl.cdiv(i, 3)
  tl.store(O + o, r.to(tl.int64))
}

/-- A variable that holds a program index and is assigned a signed value in
a loop that counts down: both are int32 in Triton. The variable is converted
before the loop. -/
def carriedDown (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int64
  pid = tl.program_id(0)
  acc = pid
  for q in range(5, 0, -1) {
    acc = acc * 2 + q
  }
  tl.store(O + pid, acc.to(tl.int64))
}

def carriedDownWritten (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int64
  pid = tl.program_id(0)
  acc = pid
  acc = tl.cast(acc, tl.int32)
  for q in range(5, 0, -1) {
    acc = acc * 2 + q
  }
  tl.store(O + pid, acc.to(tl.int64))
}

example (O : RegionName) :
    (carriedDown O).surfaceBody = (carriedDownWritten O).surfaceBody := rfl

/-- A float converted to an integer is truncated toward zero: -7.9 is -7.
A value outside the type, an infinity and NaN have no value. -/
example : (Ext.fin (-7.9)).truncSigned 32 = some (-7) := by
  have h : tritonTruncTowardZero (-7.9) = -7 := by
    unfold tritonTruncTowardZero
    rw [if_neg (by norm_num)]
    have : Int.floor (-(-7.9 : ℝ)) = 7 := by rw [Int.floor_eq_iff]; constructor <;> norm_num
    rw [this]
  simp [Ext.truncSigned, h]

example : Ext.posInf.truncSigned 32 = none := rfl
example : Ext.nan.truncUnsigned 8 = none := rfl

example (s : BlockState) :
    evalOp (.floatToInt none .real 32 (.negInf)) s = none := by
  simp [evalOp, TileShape.allIndices, Ext.truncSigned, FloatDType.toExt]

end VeriTile.Tests.GpuCheckedForms
