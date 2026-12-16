import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.NaturalBitwiseLiterals
open VeriTile.Triton

def source (i : Nat) : ComputeKernel := triton {
  index = $(i)
  mask = 3 << (2 * index)
  result = mask & 3
}

/-- The int32 shift count, which must be below 32; the shift keeps the low
32 bits and must not be negative on the natural carrier. -/
abbrev count : Op .nat [] := .natFit IntType.i32 (.mul .nat .nil (.constNat 2) (.ref .nat [] "index"))

def expected (i : Nat) : ComputeKernel := .mk [] [] [
  .assign .nat [] "index" (.alg (.constNat i)),
  .assign .nat [] "mask" (.alg (.natFit IntType.i32 (.mod .nat .nil (.shiftLeft .nil (.constNat 3)
    (.natRequire (.lt .nat .nil count (.constNat 32)) count)) (.constNat 4294967296)))),
  .assign .nat [] "result" (.alg (.bitAnd .nil (.ref .nat [] "mask") (.constNat 3)))]

theorem complete_program (i : Nat) : source i=expected i := rfl

/-- Every original packed-field mask fits the physical word. -/
theorem packed_masks : ∀ i : Fin 4,
    ((BitVec.ofNat 32 3) <<< (2*i.val)).toNat=3*2^(2*i.val) := by decide

/-- error: `<<`: dtype mismatch -/
#guard_msgs in
example (i : Nat) : ComputeKernel := triton {
  mask = 3.0 << (2 * $(i))
}

#axiomsClean complete_program
#axiomsClean packed_masks
end VeriTile.Tests.NaturalBitwiseLiterals
