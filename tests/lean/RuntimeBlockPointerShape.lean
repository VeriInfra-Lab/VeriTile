import VeriTile.Triton.DSL.CallSignature

/-!
# A runtime `shape=` of `tl.make_block_ptr`

Triton 3.7.1 widens each entry to int64 and compares a coordinate with it as a
signed number. The accepted and the rejected kernels were compiled with it.
-/

open VeriTile.Triton

namespace VeriTile.Tests.RuntimeBlockPointerShape

def runtimeLength (X : RegionName) (o n : Int) : ComputeKernel := triton (X : *fp32, O : i32 := o, N : i32 := n) {
  bp = tl.make_block_ptr(X, shape=(N,), strides=(1,), offsets=(O,), block_shape=(2,), order=(0,))
  x = tl.load(bp, boundary_check=(0,))
  tl.store(X + tl.arange(0, 2), x)
}

example (X : RegionName) (o n : Int) :
    (runtimeLength X o n).surfaceBody[2]? =
      some (.assign .blockPtr [2] "bp" (.alg (.makeBlockPtrDynShape X (.castNatToInt (.constNat 0))
        [.ref .int [] "N"] [2] [.castNatToInt (.constNat 1)] [.ref .int [] "O"]))) := rfl

/-- The comparison of a coordinate with a runtime extent is the signed one: an
extent of zero or below has no coordinate in bounds. -/
example (X : RegionName) (base n stride off : Int) (i : Nat) :
    BlockPtr.inBounds ⟨X, base, [n.toNat], [2], [stride], [off]⟩ [i] [0] =
      decide (0 ≤ off + i ∧ off + i < n) := by
  rw [BlockPtr.inBounds_1d]
  exact decide_eq_decide.mpr (by omega)

/-- Constant and runtime entries, a prefix of the tensor, and lists. -/
def mixed (X : RegionName) (W : Nat) (m : Int) : ComputeKernel := triton (X : *fp32, M : i32 := m) {
  bp = tl.make_block_ptr(X + 3, shape=[M, W], strides=[W, 1], offsets=[tl.program_id(0) * 4, 0], block_shape=[4, 4], order=[1, 0])
  x = tl.load(bp, boundary_check=(0,))
  bp = tl.advance(bp, (0, 4))
  tl.store(bp, x + 1.0, boundary_check=(0,))
}

def fromMemory (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  bp = tl.make_block_ptr(X, shape=(tl.load(I),), strides=(1,), offsets=(0,), block_shape=(2,), order=(0,))
  x = tl.load(bp, boundary_check=(0,))
  tl.store(X, tl.sum(x))
}

/-- An offset and a negative constant entry. -/
def signedEntries (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  bp = tl.make_block_ptr(X, shape=(-1,), strides=(1,), offsets=(tl.load(I),), block_shape=(2,), order=(0,))
  x = tl.load(bp, boundary_check=(0,))
  tl.store(X, tl.sum(x))
}

/-- Every entry is a constant: the block pointer is the one with a static shape. -/
example (X : RegionName) :
    (triton (X : *fp32) {
      bp = tl.make_block_ptr(X, shape=(8,), strides=(1,), offsets=(0,), block_shape=(2,), order=(0,))
      tl.store(bp, tl.zeros((2,), tl.float32), boundary_check=(0,))
    }).surfaceBody.head? =
      some (.assign .blockPtr [2] "bp" (.alg (.makeBlockPtrDyn X (.constNat 0) [8] [2] [1] [0]))) := rfl

/-- error: Triton rejects fp32 as a shape or stride of tl.make_block_ptr: it needs an integer -/
#guard_msgs (error) in
def floatEntry (X : RegionName) : ComputeKernel := triton (X : *fp32, N : fp32) {
  bp = tl.make_block_ptr(X, shape=(N,), strides=(1,), offsets=(0,), block_shape=(2,), order=(0,))
  tl.store(X, tl.sum(tl.load(bp)))
}

/-- error: tl.make_block_ptr shape: an entry must be a scalar; Triton rejects a tensor -/
#guard_msgs (error) in
def tensorEntry (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  bp = tl.make_block_ptr(X, shape=(tl.arange(0, 2),), strides=(1,), offsets=(0,), block_shape=(2,), order=(0,))
  tl.store(X, tl.sum(tl.load(bp)))
}

end VeriTile.Tests.RuntimeBlockPointerShape
