import VeriTile.Triton.DSL.CallSignature

/-!
# The types of the offsets and the strides of a block pointer

Triton 3.7.1 keeps the offsets of `tl.make_block_ptr` and of `tl.advance` as
int32 and widens the strides to int64. An offset has 32 bits, a stride any
width. The accepted and the rejected
kernels were compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.BlockPointerEntryTypes

/-! ## Offsets -/

/-- A conversion gives the offset its type. -/
def offsetConverted (X : RegionName) (b : Int) : ComputeKernel := triton (X : *fp32, B : i64 := b) {
  p = tl.make_block_ptr(X, (32,), (1,), (B.to(tl.int32),), (16,), (0,))
  tl.store(p, 1.0)
}

def offsetAbs (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (tl.abs(A),), (16,), (0,))
  tl.store(p, 1.0)
}

def offsetSum (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, (32,), (1,), (tl.sum(tl.load(I + tl.arange(0, 4))),), (16,), (0,))
  tl.store(p, 1.0)
}

def offsetCdiv (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (tl.cdiv(A, 2),), (16,), (0,))
  tl.store(p, 1.0)
}

def offsetConditional (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), ((A if A > 0 else 4),), (16,), (0,))
  tl.store(p, 1.0)
}

def offsetUnsigned (X : RegionName) (w : Nat) : ComputeKernel := triton (X : *fp32, W : u32 := w) {
  p = tl.make_block_ptr(X, (32,), (1,), (W,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- `tl.advance` follows the same rule. -/
def advanceConverted (X : RegionName) (b : Int) : ComputeKernel := triton (X : *fp32, B : i64 := b) {
  p = tl.make_block_ptr(X, (32,), (1,), (0,), (16,), (0,))
  p = tl.advance(p, (B.to(tl.int32),))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an offset is an integer of 32 bits, and this one has 64; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def offsetInt64 (X : RegionName) (b : Int) : ComputeKernel := triton (X : *fp32, B : i64 := b) {
  p = tl.make_block_ptr(X, (32,), (1,), (B,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an offset is an integer of 32 bits, and this one has 64; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def offsetInt64FromMemory (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i64) {
  p = tl.make_block_ptr(X, (32, 64), (16, 1), (tl.load(J), 0), (16, 16), (1, 0))
  tl.store(p, 1.0)
}

/- Triton does not widen a narrow offset. -/
/-- error: tl.make_block_ptr: an offset is an integer of 32 bits, and this one has 8; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def offsetInt8 (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (A.to(tl.int8),), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an offset is an integer of 32 bits, and this one has 16; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def offsetUint16 (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (A.to(tl.uint16),), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: 5000000000 does not fit int32; Triton rejects this -/
#guard_msgs (error) in
def offsetLargeLiteral (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (32,), (1,), (5000000000,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an offset is an integer; Triton rejects a Bool. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def offsetBool (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (A > 0,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an entry must be an integer; Triton rejects another -/
#guard_msgs (error) in
def offsetFloat (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (1,), (A * 1.0,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr: an entry must be a scalar; Triton rejects a tensor -/
#guard_msgs (error) in
def offsetTensor (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (32,), (1,), (tl.arange(0, 4),), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.advance: an offset is an integer of 32 bits, and this one has 64; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs (error) in
def advanceInt64 (X : RegionName) (b : Int) : ComputeKernel := triton (X : *fp32, B : i64 := b) {
  p = tl.make_block_ptr(X, (32,), (1,), (0,), (16,), (0,))
  p = tl.advance(p, (B,))
  tl.store(p, 1.0)
}

/-! ## Strides -/

def strideConverted (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (A.to(tl.int64),), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

def strideInt8 (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (A.to(tl.int8),), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

def strideCast (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), (tl.cast(A, tl.int64),), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

def strideInt64 (X : RegionName) (b : Int) : ComputeKernel := triton (X : *fp32, B : i64 := b) {
  p = tl.make_block_ptr(X, (32,), (B,), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

def strideSum (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, (32,), (tl.sum(tl.load(I + tl.arange(0, 4))),), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

def strideConditional (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32,), ((A if A > 0 else 4),), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

/-- error: tl.make_block_ptr strides: a stride is an integer or a Bool tensor; Triton rejects a Python Bool. Write an integer, such as `1 if … else 0` -/
#guard_msgs in
def strideBool (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (32,), (n > 3,), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

#guard_msgs in
def strideBoolTensor (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, (32,), (tl.load(I) > 3,), (0,), (16,), (0,))
  tl.store(p, 1.0)
}

/-! ## An argument of the call as an offset -/

def wideArgument : CallSignature := {pointers := [("X", .fp32)], scalars := [("A", .i32), ("W", .i64)]}

/-- error: tl.advance: an offset is an integer of 32 bits, and this one has 64; Triton rejects it. Convert it with .to(tl.int32) -/
#guard_msgs in
example (X : RegionName) (A W : Int) : ComputeKernel := with_triton_call wideArgument call_args [A := A, W := W] in triton {
  p = tl.make_block_ptr(X, (32,), (1,), (0,), (16,), (0,))
  p = tl.advance(p, (W,))
  tl.store(p, 1.0)
}

#guard_msgs in
example (X : RegionName) (A W : Int) : ComputeKernel := with_triton_call wideArgument call_args [A := A, W := W] in triton {
  p = tl.make_block_ptr(X, (32,), (1,), (0,), (16,), (0,))
  p = tl.advance(p, (A,))
  tl.store(p, 1.0)
}

/-! ## The regions that a kernel reads -/

/-- A load inside an inline block pointer reads its region. -/
def inlineReads (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(tl.make_block_ptr(X, (tl.load(I), 64), (64, 1), (0, 0), (16, 16), (1, 0)))
  tl.store(tl.advance(tl.make_block_ptr(X, (64, 64), (64, 1), (0, 0), (16, 16), (1, 0)), (tl.load(I + 1), 0)), x)
}

example (X I : RegionName) : (inlineReads X I).inputs = [X, I, I] := rfl

end VeriTile.Tests.BlockPointerEntryTypes
