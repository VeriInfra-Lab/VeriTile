import VeriTile.Triton.DSL

/-! Tensor descriptors of Triton 3.7.1 (#221): `tl.make_tensor_descriptor`
and the methods `load`, `store`, `gather`, `scatter` and `atomic_add`,
`atomic_min`, `atomic_max`, `atomic_and`, `atomic_or`, `atomic_xor`.

A descriptor access is the masked pointer access to the lanes of its block:
lane `i` of axis `k` has coordinate `offset k + i`, the address is the sum of
`coordinate * stride`, and a lane is in bounds when every coordinate is
inside the tensor. A load reads zero outside the tensor and a write skips
those lanes. The accepted forms follow what Triton compiles (compile-only;
nothing was run on a GPU). -/
namespace VeriTile.Tests.TensorDescriptor
open VeriTile.Triton

def row (X : RegionName) (M : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M], strides=[1], block_shape=[4])
  v = d.load([-1])
  d.store([0], tl.abs(v))
}

/-- Making the descriptor reads its shape once, as int64. -/
example (X : RegionName) (M : Nat) : (row X M).surfaceBody[0]? = some
    (.assign .int [] "__desc_d_shape_0" (.alg (.castNatToInt (.constNat M)))) := rfl

/-- `d.load([-1])`: lanes `-1 … 2`. The mask is `0 ≤ coordinate < M`, so lane
0 reads zero and nothing is read before the tensor. -/
example (X : RegionName) (M : Nat) : (row X M).surfaceBody[1]? = some
    (.assign .real [4] "v" (.compute (.load .fp32
      (.region X (.castIntToNat (.intFit { ty := IntType.i64 }
        (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt (-1)))
          (.castNatToInt (.arange 4))))))
      (.maskOther
        (.boolAnd Broadcast.nil.consSame
          (.ge ComparableDType.int Broadcast.scalarR
            (.intFit { ty := IntType.i64 }
              (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt (-1)))
                (.castNatToInt (.arange 4))))
            (.constInt 0))
          (.lt ComparableDType.int Broadcast.scalarR
            (.intFit { ty := IntType.i64 }
              (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt (-1)))
                (.castNatToInt (.arange 4))))
            (.ref .int [] "__desc_d_shape_0")))
        (.broadcast (.const 0) [4]))))) := rfl

/-- `d.store([0], …)` writes the lanes inside the tensor and skips the rest. -/
example (X : RegionName) (M : Nat) : (row X M).surfaceBody[2]? = some
    (.store .real [4]
      (.region X (.castIntToNat (.intFit { ty := IntType.i64 }
        (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt 0))
          (.castNatToInt (.arange 4))))))
      (.compute (.alg .fp32 (.absFloat FloatDType.real (.ref .real [4] "v"))))
      (.mask
        (.boolAnd Broadcast.nil.consSame
          (.ge ComparableDType.int Broadcast.scalarR
            (.intFit { ty := IntType.i64 }
              (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt 0))
                (.castNatToInt (.arange 4))))
            (.constInt 0))
          (.lt ComparableDType.int Broadcast.scalarR
            (.intFit { ty := IntType.i64 }
              (.add NumericDType.int Broadcast.scalarL (.full [] (.constInt 0))
                (.castNatToInt (.arange 4))))
            (.ref .int [] "__desc_d_shape_0"))))) := rfl

/-- Every method, on two and three dimensions, inside a loop, and with the
positional spelling. -/
def methods (X I L : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, L = tl.int64
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  e = tl.make_tensor_descriptor(I, [M, N], [N, 1], [4, 4], padding_option="zero")
  f = tl.make_tensor_descriptor(L, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  g = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[1, 8])
  c = tl.make_tensor_descriptor(X + tl.program_id(1) * 64, shape=[M, N, N],
    strides=[N * N, N, 1], block_shape=[2, 4, 4])
  acc = tl.zeros([4, 4], dtype=tl.float32)
  for k in range(4) {
    acc += d.load([tl.program_id(0) * 4, k * 4])
  }
  d.store([0, 0], acc)
  d.atomic_add([0, 0], acc)
  e.store([0, 0], acc.to(tl.int32))
  w = e.load([0, -1])
  e.atomic_add([0, 0], w)
  e.atomic_min([0, 0], w)
  e.atomic_max([0, 0], w)
  e.atomic_and([0, 0], w)
  e.atomic_or([0, 0], w)
  e.atomic_xor([0, 0], w)
  f.atomic_max([0, 0], f.load([0, 0]))
  rows = tl.load(I + tl.arange(0, 8))
  picked = g.gather(rows, 0)
  g.scatter(picked, rows, 8)
  cube = c.load([0, 0, 0])
}

/-! ### What Triton rejects, and what the value model cannot say -/

/-- `padding_option="nan"`: a lane outside the tensor reads NaN. -/
def nanPadding (X : RegionName) (M : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M], strides=[1], block_shape=[4], padding_option="nan")
  v = d.load([-1])
}

/-- error: tl.make_tensor_descriptor: padding_option must be "zero" or "nan" -/
#guard_msgs in
def otherPadding (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4], padding_option="one")
}

/-- error: tl.make_tensor_descriptor: the last stride must be the literal 1; Triton rejects another -/
#guard_msgs in
def lastStride (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 2], block_shape=[4, 4])
}

/-- error: tl.make_tensor_descriptor: a block dimension must be a power of 2; Triton rejects another -/
#guard_msgs in
def blockThree (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[3, 4])
}

/-- error: tensor descriptor load: Descriptor block shape must have at least 16 bytes in the last dimension, but got 2 * 4 = 8 bytes -/
#guard_msgs in
def narrowBlock (X : RegionName) (M : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M], strides=[1], block_shape=[2])
  r = d.load([0])
}

/-- error: tensor descriptor load: a Bool tensor descriptor is not supported; Triton rejects this -/
#guard_msgs in
def boolDescriptor (B : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region B = tl.int1
  d = tl.make_tensor_descriptor(B, shape=[M, N], strides=[N, 1], block_shape=[4, 16])
  r = d.load([0, 0])
}

/-- error: d.load: expected 2 offsets, but got 1 -/
#guard_msgs in
def oneOffset (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  r = d.load([0])
}

/-- error: tensor descriptor store: the value must have the descriptor's block shape; Triton rejects another -/
#guard_msgs in
def storeScalar (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  d.store([0, 0], 1.0)
}

/-- error: tensor descriptor atomic_min: Unsupported dtype; Triton rejects this element type -/
#guard_msgs in
def atomicMinFloat (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  d.atomic_min([0, 0], d.load([0, 0]))
}

/-- error: tensor descriptor atomic_add: Unsupported dtype; Triton rejects this element type -/
#guard_msgs in
def atomicAddInt64 (L : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region L = tl.int64
  d = tl.make_tensor_descriptor(L, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  d.atomic_add([0, 0], d.load([0, 0]))
}

/-- error: tensor descriptor atomic_add: the value must have the descriptor's element type; Triton rejects another -/
#guard_msgs in
def atomicOtherType (X I : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  d = tl.make_tensor_descriptor(I, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  e = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  d.atomic_add([0, 0], e.load([0, 0]))
}

/-- error: tensor descriptor gather: at least 8 rows are required, but got 4; Triton rejects this -/
#guard_msgs in
def gatherFourRows (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[1, 8])
  r = d.gather(tl.arange(0, 4), 0)
}

/-- error: d.gather: descriptor block must have 1 row; Triton rejects another -/
#guard_msgs in
def gatherTwoRowBlock (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[2, 8])
  r = d.gather(tl.arange(0, 8), 0)
}

/-- error: tl.make_tensor_descriptor: `d` already names a tensor descriptor; bind each descriptor to its own name -/
#guard_msgs in
def boundTwice (X : RegionName) (M N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
  d = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[4, 4])
}

/-- error: tensor descriptor load: padding option `nan` is not supported for integer blocks; Triton rejects this -/
#guard_msgs in
def nanPaddingOnIntegers (X : RegionName) (M : Nat) : ComputeKernel := triton {
  tl.region X = tl.int32
  d = tl.make_tensor_descriptor(X, shape=[M], strides=[1], block_shape=[4], padding_option="nan")
  v = d.load([-1])
}

/-! ### The function spellings

`tl.load_tensor_descriptor(d, offsets)` and
`tl.store_tensor_descriptor(d, offsets, value)` of Triton 3.7.1 call
`d.load(offsets)` and `d.store(offsets, value)`. -/

def rowByFunctions (X : RegionName) (M : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  d = tl.make_tensor_descriptor(X, shape=[M], strides=[1], block_shape=[4])
  v = tl.load_tensor_descriptor(d, [-1])
  tl.store_tensor_descriptor(d, [0], tl.abs(v))
}

theorem function_spellings_are_the_methods (X : RegionName) (M : Nat) :
    rowByFunctions X M = row X M := rfl

/-- error: tl.load_tensor_descriptor: the first argument must be the name of a tensor descriptor bound by `d = tl.make_tensor_descriptor(…)` -/
#guard_msgs in
def loadWithoutDescriptor (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load_tensor_descriptor(X + 1, [0])
}

end VeriTile.Tests.TensorDescriptor
