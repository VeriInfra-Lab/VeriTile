import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.BranchDtypeRegression
open Lean VeriTile.Triton

/-- A second common binding used to make the old branch intersection discard
z when only its explicit compute tag differed between the two arms. -/
def joined (label : Region .int) (x y : RegionName) : ComputeKernel :=
    triton (x : *fp32, y : *fp32) {
      c = tl.load(label)
      if c == 0:
        z = 0.0
        common = 1.0
      else:
        z = tl.load(x).to(tl.float32)
        common = 2.0
      tl.store(y, (z).to(tl.float32))
    }

def reversed (label : Region .int) (x y : RegionName) : ComputeKernel :=
    triton (x : *fp32, y : *fp32) {
      c = tl.load(label)
      if c == 0:
        z = tl.load(x).to(tl.float32)
        common = 1.0
      else:
        z = 0.0
        common = 2.0
      tl.store(y, (z).to(tl.float32))
    }

/-- A default float literal on one path and an explicit fp32 value on the
other join as fp32: the store reads `z` as an fp32 value. -/
example (label : Region .int) (x y : RegionName) : ∃ m e, (joined label x y).surfaceBody.getLast? =
    some (.store .real [] m (.compute (.alg .fp32 e)) .none) := ⟨_, _, rfl⟩

example (label : Region .int) (x y : RegionName) : ∃ m e, (reversed label x y).surfaceBody.getLast? =
    some (.store .real [] m (.compute (.alg .fp32 e)) .none) := ⟨_, _, rfl⟩

/- An fp32 path and an fp64 path do not join, in either order: the variable
has a different Triton type on the two paths. -/
/-- error: if: `z` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (label : Region .int) (x y : RegionName) : ComputeKernel :=
    triton (x : *fp32, y : *fp32) {
      c = tl.load(label)
      if c == 0:
        z = tl.load(x).to(tl.float32)
        common = 1.0
      else:
        z = tl.load(x).to(tl.float64)
        common = 2.0
      tl.store(y, (z).to(tl.float32))
    }

/-- error: if: `z` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (label : Region .int) (x y : RegionName) : ComputeKernel :=
    triton (x : *fp32, y : *fp32) {
      c = tl.load(label)
      if c == 0:
        z = tl.load(x).to(tl.float64)
        common = 1.0
      else:
        z = 0.0
        common = 2.0
      tl.store(y, (z).to(tl.float32))
    }

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Tests.BranchDtypeRegression
