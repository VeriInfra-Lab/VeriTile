import VeriTile.Triton
import VeriTile.Triton.Semantics.ConstantsFit

/-! The range of a named integer constant in a standard launch
(`ComputeKernel.ConstantsFit`), at each place a kernel can put one. The largest
and smallest values are the ones Triton 3.7.1 compiles there; one step further
it reports an error. `tl.maximum` without a stated type is narrower than
Triton, which would choose uint32, int64 or uint64. -/

namespace VeriTile.Tests.ConstantRange
open VeriTile.Triton

local macro "fits " "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp [IntType.i32, IntType.i64, IntType.hi, IntType.lo, evalOp, $ls,*])

def stored (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  tl.store(O + tl.arange(0, 8), K)
}
example (O : RegionName) : (stored 18446744073709551615 O).ConstantsFit := by fits [stored]
example (O : RegionName) : ¬ (stored 18446744073709551616 O).ConstantsFit := by fits [stored]

def storedSigned (K : Int) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  tl.store(O + tl.arange(0, 8), K)
}
example (O : RegionName) : (storedSigned 18446744073709551615 O).ConstantsFit := by fits [storedSigned]
example (O : RegionName) : (storedSigned (-9223372036854775808) O).ConstantsFit := by fits [storedSigned]
example (O : RegionName) : ¬ (storedSigned 18446744073709551616 O).ConstantsFit := by fits [storedSigned]
example (O : RegionName) : ¬ (storedSigned (-9223372036854775809) O).ConstantsFit := by fits [storedSigned]

def other (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  a = tl.arange(0, 8)
  tl.store(O + a, tl.load(O + a, mask=a < 4, other=K))
}
example (O : RegionName) : (other 18446744073709551615 O).ConstantsFit := by fits [other]
example (O : RegionName) : ¬ (other 18446744073709551616 O).ConstantsFit := by fits [other]

def offset (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  tl.store(O + tl.arange(0, 8) + K, 0)
}
example (O : RegionName) : (offset 18446744073709551615 O).ConstantsFit := by fits [offset]
example (O : RegionName) : ¬ (offset 18446744073709551616 O).ConstantsFit := by fits [offset]

def toTensor (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.to_tensor(K)
}
example (O : RegionName) : (toTensor 18446744073709551615 O).ConstantsFit := by fits [toTensor]
example (O : RegionName) : ¬ (toTensor 18446744073709551616 O).ConstantsFit := by fits [toTensor]

def fillSigned (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.full([8], K, tl.int64)
}
example (O : RegionName) : (fillSigned 9223372036854775807 O).ConstantsFit := by fits [fillSigned]
example (O : RegionName) : ¬ (fillSigned 9223372036854775808 O).ConstantsFit := by fits [fillSigned]

def fillInt (K : Int) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.full([8], K, tl.int32)
}
example (O : RegionName) : (fillInt 9223372036854775807 O).ConstantsFit := by fits [fillInt]
example (O : RegionName) : (fillInt (-9223372036854775808) O).ConstantsFit := by fits [fillInt]
example (O : RegionName) : ¬ (fillInt 9223372036854775808 O).ConstantsFit := by fits [fillInt]
example (O : RegionName) : ¬ (fillInt (-9223372036854775809) O).ConstantsFit := by fits [fillInt]

/-- A narrower tensor has the low bits of the fill value: 200 is -56 as an int8
and 300 is 44 as a uint8. -/
def fillNarrow (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i8) {
  y = tl.full([8], K, tl.int8)
}
def fillNarrowUnsigned (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *u8) {
  y = tl.full([8], K, tl.uint8)
}
example (K : Nat) (O : RegionName) : (fillNarrow K O).surfaceBody =
    [.assign .int [8] "y" (.alg (.full [8]
      (Op.intToSigned 8 (.intFit ⟨IntType.i64, .undefined⟩ (.constInt K)))))] := rfl
example (K : Nat) (O : RegionName) : (fillNarrowUnsigned K O).surfaceBody =
    [.assign .nat [8] "y" (.alg (.full [8] (Op.natToUnsigned 8 (.constNat K))))] := rfl

def fillUnsigned (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.full([8], K, tl.uint64)
}
example (O : RegionName) : (fillUnsigned 18446744073709551615 O).ConstantsFit := by fits [fillUnsigned]
example (O : RegionName) : ¬ (fillUnsigned 18446744073709551616 O).ConstantsFit := by fits [fillUnsigned]

def rangeStop (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  s = tl.arange(0, 8)
  for i in range(0, K, 1):
    s = s + 1
}
example (O : RegionName) : (rangeStop 18446744073709551615 O).ConstantsFit := by fits [rangeStop]
example (O : RegionName) : ¬ (rangeStop 18446744073709551616 O).ConstantsFit := by fits [rangeStop]

def parentShape (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  p = tl.make_block_ptr(base=O, shape=(K,), strides=(1,), offsets=(0,), block_shape=(8,), order=(0,))
  tl.store(p, tl.arange(0, 8).to(tl.int64))
}
example (O : RegionName) : (parentShape 9223372036854775807 O).ConstantsFit := by fits [parentShape]
example (O : RegionName) : ¬ (parentShape 9223372036854775808 O).ConstantsFit := by fits [parentShape]

def stride (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  p = tl.make_block_ptr(base=O, shape=(8,), strides=(K,), offsets=(0,), block_shape=(8,), order=(0,))
  tl.store(p, tl.arange(0, 8).to(tl.int64))
}
example (O : RegionName) : (stride 9223372036854775807 O).ConstantsFit := by fits [stride]
example (O : RegionName) : ¬ (stride 9223372036854775808 O).ConstantsFit := by fits [stride]

def blockOffset (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  p = tl.make_block_ptr(base=O, shape=(8,), strides=(1,), offsets=(K,), block_shape=(8,), order=(0,))
  tl.store(p, tl.arange(0, 8).to(tl.int64))
}
example (O : RegionName) : (blockOffset 2147483647 O).ConstantsFit := by fits [blockOffset]
example (O : RegionName) : ¬ (blockOffset 2147483648 O).ConstantsFit := by fits [blockOffset]

def advance (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  p = tl.make_block_ptr(base=O, shape=(8,), strides=(1,), offsets=(0,), block_shape=(8,), order=(0,))
  p = tl.advance(p, (K,))
  tl.store(p, tl.arange(0, 8).to(tl.int64))
}
example (O : RegionName) : (advance 2147483647 O).ConstantsFit := by fits [advance]
example (O : RegionName) : ¬ (advance 2147483648 O).ConstantsFit := by fits [advance]

def typedMaximum (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.maximum(tl.arange(0, 8), tl.full([], K, tl.int64))
}
example (O : RegionName) : (typedMaximum 2147483648 O).ConstantsFit := by fits [typedMaximum]
example (O : RegionName) : (typedMaximum 9223372036854775807 O).ConstantsFit := by fits [typedMaximum]
example (O : RegionName) : ¬ (typedMaximum 9223372036854775808 O).ConstantsFit := by fits [typedMaximum]

def untypedMaximum (K : Nat) (O : RegionName) : ComputeKernel := triton (O : *i64) {
  y = tl.maximum(tl.arange(0, 8), K)
}
example (O : RegionName) : (untypedMaximum 2147483647 O).ConstantsFit := by fits [untypedMaximum]
example (O : RegionName) : ¬ (untypedMaximum 2147483648 O).ConstantsFit := by fits [untypedMaximum]

end VeriTile.Tests.ConstantRange
