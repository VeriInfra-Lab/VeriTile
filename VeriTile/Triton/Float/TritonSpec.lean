/-
VeriTile.Triton.Float.TritonSpec

The form of a correctness statement that also covers integer arithmetic.

`Spec.Real` states a kernel over the reals with integers that never leave
their type. `Spec.Triton` marks the same real-valued claim with the integers
of Triton 3.7.1: int32 and int64 values that wrap, or stop the program under
`debug=True`. `TritonConfig` is that choice, and a statement holds for both. `Int32Indexable` is the one condition such a statement needs of
a launch: its offsets are int32 values and its `tl.arange` lengths are ones
Triton accepts.
-/

import VeriTile.Triton.Float.MachineModel
import VeriTile.Spec

namespace VeriTile

namespace Spec

/-- A real-valued correctness claim with Triton 3.7.1's integers. Like
`Spec.Real`, it marks the meaning of the claim it wraps. -/
def Triton (claim : Prop) : Prop := claim

end Spec

namespace Triton

/-- The integer configuration of Triton 3.7.1. It has no rounding: under
either value floating values are real numbers. -/
inductive TritonConfig where
  /-- `debug=False`: an integer result keeps its low bits. -/
  | default
  /-- `debug=True`: an overflowing `+`, `-` or `*` below 64 bits stops the
  program. -/
  | debug
  deriving DecidableEq, Repr

/-- The machine model of a configuration: exact floating values and that
configuration's integers. -/
def TritonConfig.model : TritonConfig → MachineModel
  | .default => .triton .triv
  | .debug => .tritonDebug .triv

/-- A length `tl.arange` accepts in Triton 3.7.1: a power of two of at most
1048576 (`tl.TRITON_MAX_TENSOR_NUMEL`). -/
structure BlockSize (b : Nat) : Prop where
  pow : b.isPowerOfTwo
  le : b ≤ 1048576

namespace BlockSize

variable {b : Nat}

theorem pos (h : BlockSize b) : 0 < b := by
  obtain ⟨k, rfl⟩ := h.pow
  exact Nat.two_pow_pos k

/-- The length is a count that fits a 64-bit word. -/
theorem lt_word (h : BlockSize b) : b < 2 ^ 64 :=
  Nat.lt_of_le_of_lt h.le (by decide)

end BlockSize

/-- A launch that Triton 3.7.1 can index with int32 offsets. Every offset the
kernel computes is below `extent`, which is at most `2^31`; each length in
`blocks` is one `tl.arange` accepts, a power of two of at most 1048576
(`tl.TRITON_MAX_TENSOR_NUMEL`); each of `constants` is an integer constant of
the kernel that Triton makes an int32 tensor, which it does for a value below
`2^31` (a larger one is a uint32, int64 or uint64 tensor, another kernel). -/
structure Int32Indexable (extent : Nat) (blocks : List Nat := []) (constants : List Nat := []) :
    Prop where
  extent_le : extent ≤ 2147483648
  block : ∀ b ∈ blocks, b.isPowerOfTwo ∧ b ≤ 1048576
  constant : ∀ c ∈ constants, c < 2147483648

namespace Int32Indexable

variable {extent : Nat} {blocks constants : List Nat}

theorem block_pow (h : Int32Indexable extent blocks constants) {b : Nat} (hb : b ∈ blocks) :
    b.isPowerOfTwo := (h.block b hb).1

theorem block_le (h : Int32Indexable extent blocks constants) {b : Nat} (hb : b ∈ blocks) :
    b ≤ 1048576 := (h.block b hb).2

theorem blockSize (h : Int32Indexable extent blocks constants) {b : Nat} (hb : b ∈ blocks) :
    BlockSize b := ⟨(h.block b hb).1, (h.block b hb).2⟩

theorem block_pos (h : Int32Indexable extent blocks constants) {b : Nat} (hb : b ∈ blocks) : 0 < b := by
  obtain ⟨k, rfl⟩ := h.block_pow hb
  exact Nat.two_pow_pos k

theorem constant_le (h : Int32Indexable extent blocks constants) {c : Nat} (hc : c ∈ constants) :
    c ≤ 2147483647 := Nat.le_of_lt_succ (h.constant c hc)

/-- A bound that `extent` dominates is an int32 bound. -/
theorem le_of_le (h : Int32Indexable extent blocks constants) {n : Nat} (hn : n ≤ extent) :
    n ≤ 2147483648 := hn.trans h.extent_le

theorem lt_of_lt (h : Int32Indexable extent blocks constants) {n : Nat} (hn : n < extent) :
    n < 2147483648 := Nat.lt_of_lt_of_le hn h.extent_le

end Int32Indexable

end Triton

end VeriTile
