import VeriTile.Triton.DSL
import VeriTile.Triton.Core.DiscreteReduction
import VeriTile.Triton.Semantics.TileOps

/-! Functions of Triton 3.7.1 that are small compositions of forms the
library already has (#221): `tl.unsqueeze`, `tl.squeeze`, `tl.cat`,
`tl.to_tensor`, `tl.max_constancy`, `tl.umulhi`, `tl.xor_sum`,
`tl.reduce_or`, `tl.assume`, `tl.device_print`, `tl.topk`, `tl.histogram`
and `tl.swizzle2d`; and the two that have a core operator of their own,
`tl.bitonic_merge` and `tl.gather`. Each lowering follows the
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

/-! ### `tl.bitonic_merge`, `tl.gather` -/

def moved (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  r1 = tl.bitonic_merge(x)
  r2 = tl.bitonic_merge(i, descending=True)
  r3 = tl.gather(x, i, 0)
  r4 = tl.gather(tl.reshape(x, [2, 2]), tl.reshape(tl.arange(0, 8), [2, 4]), -1)
}

example (X I : RegionName) : (moved X I).surfaceBody[3]? = some
    (.assign .real [4] "r1" (.compute (.alg .fp32
      (.bitonicMerge Bool.false ⟨0, by simp⟩ (.ref .real [4] "x"))))) := rfl

example (X I : RegionName) : (moved X I).surfaceBody[4]? = some
    (.assign .int [4] "r2" (.alg
      (.bitonicMergeInt Bool.true ⟨0, by simp⟩ (.ref .int [4] "i")))) := rfl

/-- `tl.gather(x, i, 0)`: lane `k` of the result reads source lane `i[k]`;
an index outside `0 … 3` answers `none`. -/
example (X I : RegionName) : (moved X I).surfaceBody[5]? = some
    (.assign .real [4] "r3" (.compute (.alg .fp32
      (.gather [4]
        (fun _ k => if h : 0 ≤ k ∧ k.toNat < 4 then some (⟨k.toNat, h.2⟩, PUnit.unit) else none)
        (.ref .real [4] "x") (.ref .int [4] "i"))))) := rfl

/-- A gather along the last of two dimensions keeps the row and may be wider
than the source: the result has the index's shape. -/
example (X I : RegionName) : (moved X I).surfaceBody[6]? = some
    (.assign .real [2, 4] "r4" (.compute (.alg .fp32
      (.gather [2, 4]
        (fun idx k => if h : 0 ≤ k ∧ k.toNat < 2 then some (idx.1, ⟨k.toNat, h.2⟩, PUnit.unit) else none)
        (.reshape [2, 2] (.ref .real [4] "x"))
        (.castNatToInt (.reshape [2, 4] (.arange 8))))))) := rfl

/-- The merge orders a bitonic row (here rising then falling), ascending or
descending. -/
example : (List.finRange 4).map (bitonicMergeRow (fun a b : Int => decide (b < a)) Bool.false
    (fun k : Fin 4 => [1, 5, 7, 2][k])) = [1, 2, 5, 7] := by decide
example : (List.finRange 4).map (bitonicMergeRow (fun a b : Int => decide (b < a)) Bool.true
    (fun k : Fin 4 => [1, 5, 7, 2][k])) = [7, 5, 2, 1] := by decide

/-- On a row that is not bitonic it is the same two rounds and does not sort:
`[3, 1, 2, 0]` becomes `[2, 0, 3, 1]` and then `[0, 2, 1, 3]`. -/
example : (List.finRange 4).map (bitonicMergeRow (fun a b : Int => decide (b < a)) Bool.false
    (fun k : Fin 4 => [3, 1, 2, 0][k])) = [0, 2, 1, 3] := by decide

/-- `Tile.gather` reads the indexed lanes, and has no value once an index is
outside the source. -/
example (x : Tile .int [4]) (i : Tile .int [2]) (h0 : i.data (0, PUnit.unit) = 3)
    (h1 : i.data (1, PUnit.unit) = 0) :
    (Tile.gather (inShape := [4])
        (fun _ k => if h : 0 ≤ k ∧ k.toNat < 4 then some (⟨k.toNat, h.2⟩, PUnit.unit) else none)
        x i).map (fun t => (t.data (0, PUnit.unit), t.data (1, PUnit.unit))) =
      some (x.data (3, PUnit.unit), x.data (0, PUnit.unit)) := by
  simp [Tile.gather, TileShape.allIndices, h0, h1]

example (x : Tile .int [4]) (i : Tile .int [2]) (h0 : i.data (0, PUnit.unit) = 4) :
    Tile.gather (inShape := [4])
        (fun _ k => if h : 0 ≤ k ∧ k.toNat < 4 then some (⟨k.toNat, h.2⟩, PUnit.unit) else none)
        x i = none := by
  simp [Tile.gather, TileShape.allIndices, h0]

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

/-- error: tl.bitonic_merge: dim -1 is not the last dimension 0; Triton rejects this -/
#guard_msgs in
def mergeNegativeDim (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.bitonic_merge(tl.load(X + tl.arange(0, 4)), -1)
}

/-- error: tl.bitonic_merge: the last dimension must be at least 2; Triton rejects a single lane -/
#guard_msgs in
def mergeOneLane (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.bitonic_merge(tl.reshape(tl.load(X + tl.arange(0, 4)), [4, 1]))
}

/-- error: tl.gather: a Bool index is not supported -/
#guard_msgs in
def gatherBoolIndex (X B : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, B = tl.int1
  o = tl.arange(0, 4)
  r = tl.gather(tl.load(X + o), tl.load(B + o), 0)
}

/-- error: tl.gather: every index dimension other than `axis` must match the source's; Triton rejects another -/
#guard_msgs in
def gatherShape (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X + tl.arange(0, 4))
  r = tl.gather(tl.reshape(x, [2, 2]), tl.reshape(tl.arange(0, 8), [4, 2]), 1)
}

/-! ### The type `tl.to_tensor` gives a Python integer

Triton 3.7.1 `to_tensor_type`: the first of int32, uint32, int64 and uint64
that holds the value. -/

def tensorOfUint32 : ComputeKernel := triton { x = tl.to_tensor(3449720151) }
def fullUint32 : ComputeKernel := triton { x = tl.full([], 3449720151, tl.uint32) }
def tensorOfInt64 : ComputeKernel := triton { x = tl.to_tensor(4294967296) }
def fullInt64 : ComputeKernel := triton { x = tl.full([], 4294967296, tl.int64) }
def tensorOfUint64 : ComputeKernel := triton { x = tl.to_tensor(9223372036854775808) }
def fullUint64 : ComputeKernel := triton { x = tl.full([], 9223372036854775808, tl.uint64) }

example : tensorOfUint32 = fullUint32 := rfl
example : tensorOfInt64 = fullInt64 := rfl
example : tensorOfUint64 = fullUint64 := rfl

/-- An integer from 2^31 up to 2^32 is unsigned, so `tl.umulhi` with a uint32
tensor works at 32 bits. -/
def highOfUint32 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  h = tl.umulhi(tl.to_tensor(3449720151), x)
}

def highWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  h = tl.umulhi(tl.full([], 3449720151, tl.uint32), x)
}

example (X : RegionName) : highOfUint32 X = highWritten X := rfl

/-- error: Python integer 18446744073709551616 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs in
def tensorOfTooLarge : ComputeKernel := triton { x = tl.to_tensor(18446744073709551616) }

/-! ### `sanitize_overflow` -/

def product (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  y = tl.mul(x, 3)
}

def productSanitized (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  y = tl.mul(x, 3, sanitize_overflow=True)
}

def productUnsanitized (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  y = tl.mul(x, 3, sanitize_overflow=False)
}

example (X : RegionName) : productSanitized X = product X := rfl

/-- Without the check the product keeps its low bits in every configuration;
with it the debug configuration stops on a product outside uint32. -/
example (X : RegionName) :
    (productUnsanitized X).surfaceBody.getLast? = some (.assign .nat [4] "y" (.alg
      (Op.natFit ⟨IntType.u32, FitKind.wraps⟩
        (Op.mul NumericDType.nat Broadcast.scalarR (Op.ref .nat [4] "x") (Op.constNat 3))))) ∧
    (product X).surfaceBody.getLast? = some (.assign .nat [4] "y" (.alg
      (Op.natFit ⟨IntType.u32, FitKind.checked⟩
        (Op.mul NumericDType.nat Broadcast.scalarR (Op.ref .nat [4] "x") (Op.constNat 3))))) := ⟨rfl, rfl⟩

def wideSum (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int64
  x = tl.load(X + tl.arange(0, 4))
  y = tl.add(x, 3)
  z = tl.sub(x, 3)
}

def wideSumUnsanitized (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int64
  x = tl.load(X + tl.arange(0, 4))
  y = tl.add(x, 3, sanitize_overflow=False)
  z = tl.sub(x, 3, sanitize_overflow=False)
}

/-- A 64-bit result is never checked, so the flag changes nothing. -/
example (X : RegionName) : wideSumUnsanitized X = wideSum X := rfl

/-- error: sanitize_overflow takes True or False -/
#guard_msgs in
def productMaybe (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32
  x = tl.load(X + tl.arange(0, 4))
  y = tl.mul(x, 3, sanitize_overflow=Maybe)
}

end VeriTile.Tests.TensorHelperFunctions
