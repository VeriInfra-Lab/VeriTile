import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Source

/-!
A `while` that counts to a bound is `Stmt.whileLoop`, as every other `while`:
its counter keeps the type it had before the loop, whatever the type of the
bound, and its final value after it.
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

def movesAway (I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    a = tl.program_id(0)
    while a < N:
        tl.store(I + a, a)
        a -= 1
  }

/-- The step may be a variable of the kernel. -/
def loadedStep (I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    i = 0
    st = tl.load(I)
    while i < N:
        i += st
    tl.store(I, i)
  }

/-- An int8 counter is checked at int8 although the bound is a literal. -/
def narrowCounter (C : RegionName) : ComputeKernel := triton (C : *i8) {
  c = tl.load(C)
  while c < 100:
      c += 50
  tl.store(C, c)
}
example (C : RegionName) : ∃ condition value,
    (narrowCounter C).surfaceBody[1]? = some (.whileLoop condition
      [.assign .int [] "c" (.alg (.intFit {ty := .i8} value))]) := ⟨_, _, rfl⟩

/-- An int32 counter stays int32 beside an int64 bound. -/
def narrowBesideWide (L : RegionName) : ComputeKernel := triton (L : *i64) {
  b = tl.load(L)
  i = tl.program_id(0)
  while i < b:
      tl.store(L + i, i * i)
      i += 1
}

/-- `>>=` assigns: the bound changes in the body. -/
def shiftedBound (I : RegionName) : ComputeKernel := triton (I : *i32) {
  a = tl.load(I)
  i = tl.load(I + 1)
  while i < a:
      a >>= 1
      i += 1
  tl.store(I, i)
}

end VeriTile.Tests.CountedWhileForms
