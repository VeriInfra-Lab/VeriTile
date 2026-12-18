import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.NaturalBitwiseLiterals
open VeriTile.Triton

def source (i : Nat) : ComputeKernel := triton {
  index = $(i)
  mask = 3 << (2 * index)
  result = mask & 3
}

/-- The int32 shift count. A count of 32 or more is poison, an undefined
result outside `[0, 32)`; the shift is an int32 result that wraps in every
Triton configuration, and on the natural carrier it must not be negative. -/
abbrev count : Op .nat [] := .natFit IntType.i32 (.mul .nat .nil (.constNat 2) (.ref .nat [] "index"))

def expected (i : Nat) : ComputeKernel := .mk [] [] [
  .assign .nat [] "index" (.alg (.constNat i)),
  .assign .nat [] "mask" (.alg (.natFit ⟨IntType.i32, FitKind.wraps⟩ (.shiftLeft .nil (.constNat 3)
    (.natFit ⟨⟨Bool.false, 5⟩, FitKind.undefined⟩ count)))),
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
