import VeriTile.Triton.DSL
import VeriTile.Triton.Core.DiscreteReduction

/-! Functions of Triton 3.7.1 that are small compositions of forms the
library already has (#221): `tl.unsqueeze`, `tl.squeeze`, `tl.cat`,
`tl.to_tensor`, `tl.max_constancy`, `tl.umulhi`, `tl.xor_sum`,
`tl.reduce_or`, `tl.assume`, `tl.device_print`, `tl.topk`, `tl.histogram`
and `tl.swizzle2d`. Each lowering follows the
function's definition in `triton/language` and what it compiles to
(compile-only; nothing was run on a GPU). -/
namespace VeriTile.Tests.TensorHelperFunctions
open VeriTile.Triton

def shapes (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  y = tl.load(Y + o)
  r1 = tl.unsqueeze(x, 1)
  r2 = tl.unsqueeze(x, -1)
  r3 = tl.squeeze(r1, 1)
  r4 = tl.cat(x, y)
  r5 = tl.max_constancy(o, 4)
}

/-- `tl.unsqueeze(x, 1)` adds a unit axis at position 1. -/
example (X Y : RegionName) : (shapes X Y).surfaceBody[3]? = some
    (.assign .real [4, 1] "r1" (.compute (.alg .fp32
      (.expandDim ⟨1, by simp⟩
        (.ref .real [4] "x"))))) := rfl

/-- Triton writes `x.shape[:dim] + (1,) + x.shape[dim:]`, so `dim = -1` on
`[4]` gives `[1, 4]`, not the `[4, 1]` of `tl.expand_dims(x, -1)`. -/
example (X Y : RegionName) : (shapes X Y).surfaceBody[4]? = some
    (.assign .real [1, 4] "r2" (.compute (.alg .fp32
      (.expandDim ⟨0, by simp⟩
        (.ref .real [4] "x"))))) := rfl

/-- `tl.squeeze` is a reshape that drops the unit axis. -/
example (X Y : RegionName) : (shapes X Y).surfaceBody[5]? = some
    (.assign .real [4] "r3" (.compute (.alg .fp32
      (.reshape [4] (.ref .real [4, 1] "r1"))))) := rfl

/-- `tl.cat(x, y)`: join on a new last axis, move it to the front, merge.
Row-major, that is the lanes of `x` followed by the lanes of `y`. -/
example (X Y : RegionName) : (shapes X Y).surfaceBody[6]? = some
    (.assign .real [8] "r4" (.compute (.alg .fp32
      (.reshape [8] (.remap [2, 4] (fun idx => (idx.2.1, idx.1, PUnit.unit))
        (.join (.ref .real [4] "x") (.ref .real [4] "y"))))))) := rfl

/-- `tl.max_constancy` is a scheduling hint: the value is the tensor. -/
example (X Y : RegionName) : (shapes X Y).surfaceBody[7]? = some
    (.assign .nat [4] "r5" (.alg (.ref .nat [4] "o"))) := rfl

def integers (I L U B : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64, U = tl.uint8, B = tl.int1
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  l = tl.load(L + o)
  u = tl.load(U + o)
  b = tl.load(B + o)
  r1 = tl.umulhi(i, l)
  r2 = tl.xor_sum(l)
  r3 = tl.reduce_or(u, 0)
  r4 = tl.xor_sum(b)
  r5 = tl.to_tensor(1)
  tl.assume(tl.load(I) > 0)
  tl.device_print("i", i, hex=True)
}

/-- `tl.umulhi` is `tt.mulhiui`: the high half of the product of the two
operands' bits read as unsigned, here at 64 bits, the wider type. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[5]? = some
    (.assign .int [4] "r1" (.alg (.unsignedToInt 64 (.shiftRight .scalarR
      (.mul .nat Broadcast.nil.consSame
        (.intToUnsigned 64 (.ref .int [4] "i")) (.intToUnsigned 64 (.ref .int [4] "l")))
      (.constNat 64))))) := rfl

/-- A signed tensor is reduced on its bits in the element type. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[6]? = some
    (.assign .int [] "r2" (.alg (.unsignedToInt 64
      (.reduceBitNat .xor ⟨0, by simp⟩ Bool.false
        (.intToUnsigned 64 (.ref .int [4] "l")))))) := rfl

/-- An unsigned tensor is reduced as it is and keeps its type. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[7]? = some
    (.assign .nat [] "r3" (.alg
      (.reduceBitNat .or ⟨0, by simp⟩ Bool.false (.ref .nat [4] "u")))) := rfl

/-- A Bool tensor is reduced as 0 and 1 and stays Bool. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[8]? = some
    (.assign .bool [] "r4" (.alg (.ne .nat .nil
      (.reduceBitNat .xor ⟨0, by simp⟩ Bool.false
        (.castIntToNat (.boolToInt (.ref .bool [4] "b"))))
      (.constNat 0)))) := rfl

/-- A Python integer becomes an int32 constant. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[9]? = some
    (.assign .int [] "r5" (.alg (.full [] (.constInt 1)))) := rfl

/-- `tl.assume` changes no value; with a false condition it has no execution,
as the program then has no defined behaviour in Triton. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[10]? = some
    (.alg (.ifThen (.lt .nat .nil
      (.natRequire (.gt .int .nil
        (.load .int (.region (Region.cast I) (.constNat 0)) .none) (.constInt 0))
        (.constNat 1))
      (.constNat 0)) [])) := rfl

/-- `tl.device_print` changes no value. -/
example (I L U B : RegionName) : (integers I L U B).surfaceBody[11]? = some
    (.alg (.ifThen (.constBool Bool.false) [])) := rfl

/-! The fold: `5 ^ 3 ^ 6 = 0` and `5 | 3 | 6 = 7`. -/
example : TileShape.bitFold BitReduceOp.xor.eval (fun k : Fin 3 => [5, 3, 6][k]) = 0 := by decide
example : TileShape.bitFold BitReduceOp.or.eval (fun k : Fin 3 => [5, 3, 6][k]) = 7 := by decide

/-! ### `tl.topk`, `tl.histogram`, `tl.swizzle2d` -/

def ordered (X I B : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, B = tl.int1
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  b = tl.load(B + o)
  r1 = tl.topk(x, 2)
  r2 = tl.topk(i, 4)
  r3 = tl.histogram(i, 2, mask=b)
}

/-- `tl.topk(x, 2)` of four values: the descending sort, then its first half
(lanes 0 and 1), taken as side 0 of the `[2, 2]` view with the halves last. -/
example (X I B : RegionName) : (ordered X I B).surfaceBody[4]? = some
    (.assign .real [2] "r1" (.compute (.alg .fp32
      (.split (shape := [2]) ⟨0, by decide⟩
        (.remap [2, 2] (fun idx => (idx.2.1, idx.1, PUnit.unit))
          (.reshape [2, 2]
            (.remap [4] (fun idx => TileShape.flipIndex [4] ⟨0, by simp⟩ idx)
              (.sort ⟨0, by simp⟩ (.ref .real [4] "x"))))))))) := rfl

/-- With `k` the whole dimension, `tl.topk` is the descending sort. -/
example (X I B : RegionName) : (ordered X I B).surfaceBody[5]? = some
    (.assign .int [4] "r2" (.alg
      (.remap [4] (fun idx => TileShape.flipIndex [4] ⟨0, by simp⟩ idx)
        (.sortInt ⟨0, by simp⟩ (.ref .int [4] "i"))))) := rfl

/-- `tl.histogram`: bin `b` counts the unmasked lanes equal to `b`, as int32.
The requirement in front says no unmasked lane is outside the bins. -/
example (X I B : RegionName) : (ordered X I B).surfaceBody[6]? = some
    (.assign .int [2] "r3" (.alg (.intRequire
      (.full [2] (.eq .nat .nil
        (.reduceSumBool ⟨0, by simp⟩ Bool.false
          (.boolAnd Broadcast.nil.consSame
            (.boolOr Broadcast.nil.consSame
              (.lt .int .scalarR (.ref .int [4] "i") (.constInt 0))
              (.ge .int .scalarR (.ref .int [4] "i") (.constInt 2)))
            (.ref .bool [4] "b")))
        (.constNat 0)))
      (.intToSigned 32 (.castNatToInt
        (.reduceSumBool ⟨1, by simp⟩ Bool.false
          (.boolAnd Broadcast.nil.consSame.consR
            (.eq .int Broadcast.nil.consR.consL
              (.expandDim ⟨0, by simp⟩ (.ref .int [4] "i"))
              (.castNatToInt (.expandDim ⟨1, by simp⟩ (.arange 2))))
            (.expandDim ⟨0, by simp⟩ (.ref .bool [4] "b"))))))))) := rfl

def swizzled : ComputeKernel := triton {
  pid_m = tl.program_id(0)
  pid_n = tl.program_id(1)
  pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, 4, 4, 2)
}

/-- The body of Triton's `swizzle2d`, line for line. -/
def swizzledByHand : ComputeKernel := triton {
  pid_m = tl.program_id(0)
  pid_n = tl.program_id(1)
  __swizzle_ij = (pid_m) * (4) + (pid_n)
  __swizzle_off = (__swizzle_ij // 8) * (2)
  __swizzle_group = tl.minimum((4) - __swizzle_off, 2)
  __swizzle_within = __swizzle_ij % 8
  __swizzle_i = __swizzle_off + __swizzle_within % __swizzle_group
  __swizzle_j = __swizzle_within // __swizzle_group
  pid_m = __swizzle_i
  pid_n = __swizzle_j
}

/-- `tl.swizzle2d` is that arithmetic. Both results are computed from the old
`pid_m` and `pid_n` before either name is bound again. -/
example : swizzled.surfaceBody = swizzledByHand.surfaceBody := rfl

/-! ### What Triton rejects, or leaves without a defined order -/

/-- error: tl.squeeze: axis `0` does not have size 1; Triton rejects this -/
#guard_msgs in
def squeezeWide (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X + tl.arange(0, 4))
  r = tl.squeeze(x, 0)
}

/-- error: tl.cat: only can_reorder=False is modeled; with can_reorder=True Triton 3.7.1 does not preserve the element order -/
#guard_msgs in
def catReordered (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X + tl.arange(0, 4))
  r = tl.cat(x, x, can_reorder=True)
}

/-- error: tl.cat: dtype mismatch; Triton rejects this -/
#guard_msgs in
def catMixed (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  o = tl.arange(0, 4)
  r = tl.cat(tl.load(I + o), tl.load(L + o))
}

/-- error: tl.xor_sum: only supported for integers; Triton rejects this -/
#guard_msgs in
def xorFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.xor_sum(tl.load(X + tl.arange(0, 4)))
}

/-- error: tl.umulhi: Triton takes int32, int64, uint32 and uint64 operands -/
#guard_msgs in
def umulhiNarrow (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint8
  u = tl.load(U + tl.arange(0, 4))
  r = tl.umulhi(u, u)
}

/-- error: tl.assume condition: shape mismatch -/
#guard_msgs in
def assumeTensor (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  tl.assume(i > 0)
}

/-- error: tl.topk: k must be a power of two, at least 2; Triton 3.7.1 rejects k = 1 and rounds another k down -/
#guard_msgs in
def topkThree (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.topk(tl.load(X + tl.arange(0, 4)), 3)
}

/-- error: tl.histogram: histogram only supports integer input -/
#guard_msgs in
def histogramFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.histogram(tl.load(X + tl.arange(0, 4)), 4)
}

/-- error: tl.histogram: the number of bins must be a power of two; Triton rejects another -/
#guard_msgs in
def histogramThree (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  r = tl.histogram(tl.load(I + tl.arange(0, 4)), 3)
}

end VeriTile.Tests.TensorHelperFunctions
