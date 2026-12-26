import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Source
import tests.lean.LoweredSource

/-!
A `while` that compares its counter with an unchanged bound and ends with
the counter's update is a `range` loop, counting up or down, with any of
`<`, `<=`, `>`, `>=` and the counter on either side. The counter keeps its
value after the loop.
-/

namespace VeriTile.Tests.CountedWhileForms

open VeriTile.Triton

def sig : CallSignature where
  pointers := [("I", .i32)]
  scalars := [("N", .i32)]
  readPorts := ["I"]
  writePorts := ["I"]

def countsUp (I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    a = tl.program_id(0)
    while a <= N:
        tl.store(I + a, a)
        a += 2
    b = tl.program_id(1)
    while N > b:
        tl.store(I + b, b)
        b = b + 1
    tl.store(I + a, b)
  }

def countsDown (I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    a = tl.program_id(0) + 9
    while a > N:
        tl.store(I + a, a)
        a -= 2
    b = tl.program_id(1) + 9
    while b >= 0:
        tl.store(I + b, b)
        b = b - 1
    tl.store(I + a, b + 1)
  }

/-- The same loops written with `range`: `<=` ends one past the bound and
`>=` one before it. -/
def countsDownRange (I : RegionName) : ComputeKernel := lowered triton (I : *i32) {
  a = tl.program_id(0) + 9
  for a in range(a, (0) - 1, -1) {
    tl.lowered_while a
    tl.store(I + a, a)
    a -= 1
  }
  tl.store(I + 0, a)
}

/-- After the loop the counter is one signed register: the loop may leave it
below zero. -/
example (I : RegionName) : (countsDownRange I).surfaceBody[2]? = some
    (.store .int [] (.region (Region.cast I) (.constNat 0))
      (.alg (.ref .int [] "a")) .none) := rfl

/-- An unsigned counter stays a natural-number register; a last step below
zero has no value. -/
def unsignedDown (U : RegionName) : ComputeKernel := lowered triton (U : *u32) {
  a = tl.load(U + 0)
  for a in range(a, 2, -1) {
    tl.lowered_while a
    tl.store(U + a, a)
    a -= 1
  }
  tl.store(U + 0, a)
}

example (U : RegionName) : (unsignedDown U).surfaceBody[2]? = some
    (.store .nat [] (.region (Region.cast U) (.constNat 0))
      (.alg (.ref .nat [] "a")) .none) := rfl

/-- error: counted while requires the counter to move toward its bound -/
#guard_msgs (error) in
def movesAway (I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    a = tl.program_id(0)
    while a < N:
        tl.store(I + a, a)
        a -= 1
  }

end VeriTile.Tests.CountedWhileForms
