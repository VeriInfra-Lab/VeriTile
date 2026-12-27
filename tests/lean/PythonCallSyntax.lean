import VeriTile.Triton.DSL.PythonCallSyntax
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.PythonCallSyntax
open VeriTile.Triton

#guard DSL.PythonCallSyntax.normalize "tl.where(a, b, c,)" == "tl.where(a, b, c)"
#guard DSL.PythonCallSyntax.normalize "tl.zeros((B,), tl.float32)" == "tl.zeros((B), tl.float32)"
#guard DSL.PythonCallSyntax.normalize "a = (value,)" == "a = (value,)"
#guard DSL.PythonCallSyntax.normalize "a[value,]" == "a[value,]"
#guard DSL.PythonCallSyntax.normalize "tl.load(X, other=\"a,)\",)" == "tl.load(X, other=\"a,)\")"
#guard DSL.PythonCallSyntax.normalize "# call(x,)\ncall(y,)" == "# call(x,)\ncall(y)"
#guard DSL.PythonCallSyntax.normalize "\"\"\"call(x,)\"\"\"\ncall(y,)" == "\"\"\"call(x,)\"\"\"\ncall(y)"

def signature : CallSignature where
  pointers := [("X",.fp32),("Y",.fp32)]
  constexpr := ["B"]

def copied (X Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    offsets = tl.arange(0, B,)
    x = tl.load(X + offsets,)
    acc = tl.zeros((B,), tl.float32)
    result = tl.where(x > 0.0, acc + x, x,)
    tl.store(Y + offsets, result,)
  }

/-- Delimiter normalization preserves the complete typed program for every
shape and both ports, including every load, operation, cast and store. -/
theorem complete_program (X Y : RegionName) (B : Nat) : copied X Y B =
    (with_triton_signature signature in triton {
      offsets = tl.arange(0, B)
      x = tl.load(X + offsets)
      acc = tl.zeros([B], tl.float32)
      result = tl.where(x > 0.0, acc + x, x)
      tl.store(Y + offsets, result)
    }) := rfl

#axiomsClean complete_program
/-! ### Atomics -/

def atomicKeywords (I : RegionName) : ComputeKernel := triton (I : *i32) {
  v = tl.atomic_cas(I, val=1, cmp=0)
  w = tl.atomic_add(pointer=I, val=v)
  tl.atomic_xchg(I, val=2)
  tl.atomic_add(I, 1, None, "acquire")
  tl.atomic_cas(I, 0, 1, "acquire", "gpu")
  tl.atomic_max(I, 2, w > 0)
}

def atomicPositions (I : RegionName) : ComputeKernel := triton (I : *i32) {
  v = tl.atomic_cas(I, 0, 1)
  w = tl.atomic_add(I, v)
  tl.atomic_xchg(I, 2)
  tl.atomic_add(I, 1, sem="acquire")
  tl.atomic_cas(I, 0, 1, sem="acquire", scope="gpu")
  tl.atomic_max(I, 2, mask=w > 0)
}

example (I : RegionName) : (atomicKeywords I).surfaceBody = (atomicPositions I).surfaceBody := rfl

/-- error: tl.atomic_add: got an unexpected keyword argument 'value' -/
#guard_msgs (error) in
def atomicUnknownKeyword (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.atomic_add(I, value=1)
}

/-- error: tl.atomic_add: an argument calls an atomic, and Triton evaluates these arguments in another order than the DSL (keyword arguments first, then positional ones); assign the arguments to variables first -/
#guard_msgs (error) in
def reorderedAtomics (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.atomic_add(I + tl.load(I), 1, tl.atomic_xchg(I, 2) > 0)
}

end VeriTile.Tests.PythonCallSyntax
