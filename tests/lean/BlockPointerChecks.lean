import VeriTile.Triton.DSL

/-! Checks Triton 3.7.1 applies to block pointers: the block shape is made of
powers of 2, the four shape arguments have one length, `order` is required and
is a permutation, `boundary_check` names each dimension of the pointer at most
once, and a store takes a scalar or a value of the block's shape and of the
block's element type, without conversion. -/
namespace VeriTile.Tests.BlockPointerChecks
open VeriTile.Triton

def accepted (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  q = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(0, 1))
  z = tl.load(p, boundary_check=(0, 1), padding_option="zero")
  tl.store(q, z + m, boundary_check=(1,))
  tl.store(q, 3)
}

/-- error: tl.make_block_ptr block_shape: the dimension 3 is not a power of 2; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(3, 4), order=(1, 0))
}

/-- error: tl.make_block_ptr: `order` is a required argument; Triton rejects a call without it -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4))
}

/-- error: tl.make_block_ptr: order must be a permutation of 0, 1, ..., rank - 1; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(0, 0))
}

/-- error: tl.make_block_ptr: order must have the length of shape; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(0, 1, 2))
}

/-- error: tl.make_block_ptr: shape, strides, offsets and block_shape must have the same length; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0, 0), block_shape=(2, 4), order=(1, 0))
}

/-- error: tl.load: a dimension is repeated in `boundary_check`; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  z = tl.load(p, boundary_check=(0, 0))
}

/-- error: tl.load: `boundary_check` names a dimension the block pointer does not have; Triton rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=A, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  z = tl.load(p, boundary_check=(0, 2))
}

/-- error: tl.store: the value does not have the shape of the block pointer; Triton broadcasts only a scalar here and rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, tl.arange(0, 4))
}

/-- error: tl.store: the value does not have the shape of the block pointer; Triton broadcasts only a scalar here and rejects this -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, tl.reshape(x, [4, 2]))
}

/-- error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, m.to(tl.float32))
}

/-- error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, m > 0)
}

/-- error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, 2.5)
}

/-- error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly -/
#guard_msgs in
example (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  x = tl.load(A + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  p = tl.make_block_ptr(base=O, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4), order=(1, 0))
  tl.store(p, m.to(tl.int64))
}

end VeriTile.Tests.BlockPointerChecks
