import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-!
Triton 3.7.1 rejects a loop-carried variable whose dtype or shape changes in
the body of a `range` loop. The DSL rejects the same programs: its registers
are typed, so the next iteration would read the register of the old type.
-/

namespace VeriTile.Tests.LoopCarriedVariableTypes

open VeriTile.Triton

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, H = tl.float16, X = tl.float32
  a = tl.load(H)
  for j in range(1, 4) {
    a = a + tl.load(X)
  }
  tl.store(O, a)
}

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  offs = tl.arange(0, 4)
  a = tl.load(X)
  for j in range(1, 4) {
    a = a + tl.load(X + offs)
  }
  tl.store(O + offs, a)
}

/-- One type throughout; a variable first assigned in the body is local. An
intermediate binding of another type is allowed: only the binding that leaves
the body is carried. -/
def carried (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  a = tl.load(X)
  for j in range(1, 4) {
    b = tl.load(X)
    a = a + b
  }
  tl.store(O, a)
}

/-! ### Floating precision

fp32 and fp64 values share the `.real` register; their precision is part of
the Triton type. Triton 3.7.1 rejects `a = a.to(tl.float64)` on an fp32 `a`
in a `range` or `while` body (`Loop-carried variable a has initial type fp32
but is re-assigned to fp64 in loop!`) and accepts a conversion that returns
to fp32 before the end of the body. -/

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  a = tl.load(X)
  for j in range(1, 4) {
    a = a.to(tl.float64)
  }
  tl.store(O, a + 1.0)
}

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  a = tl.load(X).to(tl.float64)
  for j in range(1, 4) {
    a = a.to(tl.float32)
  }
  tl.store(O, a)
}

def whileSignature : CallSignature :=
  {pointers := [("O", .fp32), ("X", .fp32)], scalars := [("N", .integer)]}

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example : ComputeKernel :=
  with_triton_signature whileSignature in triton {
    N = tl.cast(N, tl.uint64)
    i = tl.full((), 0, tl.uint64)
    a = tl.load(X)
    while i < N {
      a = a.to(tl.float64)
      i += 1
    }
    tl.store(O, a)
  }

/-- A conversion to fp64 and back, and an fp64 temporary, carry fp32. -/
def temporaries (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  a = tl.load(X)
  for j in range(1, 4) {
    a = a.to(tl.float64)
    a = a.to(tl.float32)
    t = a.to(tl.float64)
    a = (t * 2.0).to(tl.float32)
  }
  tl.store(O, a)
}

example (O X : RegionName) : ∃ body, (temporaries O X).surfaceBody[1]? = some (.forRangeDyn "j" (.constNat 1) (.constNat 4) (.constNat 1) body) :=
  ⟨_, rfl⟩

/-- An fp64 accumulator filled with `tl.full(..., dtype=tl.float64)` carries
fp64 values: Triton accepts the loop. The fill records no precision in the
DSL, and the check does not take it for fp32. -/
def fp64Accumulator (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  offs = tl.arange(0, 4)
  acc = tl.full([4], 0.0, dtype=tl.float64)
  for j in range(1, 4) {
    v = tl.load(X + offs).to(tl.float64)
    acc = acc + v
  }
  tl.store(O, tl.sum(acc, axis=0).to(tl.float32))
}

example (O X : RegionName) : ∃ body, (fp64Accumulator O X).surfaceBody[2]? =
    some (.forRangeDyn "j" (.constNat 1) (.constNat 4) (.constNat 1) body) := ⟨_, rfl⟩

end VeriTile.Tests.LoopCarriedVariableTypes
