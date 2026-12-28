import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.PythonCallSyntax
open VeriTile.Triton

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

/-- A trailing comma of a call is no argument: the reader keeps the complete typed program for every
shape and both ports, including every load, operation, cast and store. -/
theorem complete_program (X Y : RegionName) (B : Nat) : copied X Y B =
    (with_triton_signature signature in triton {
      offsets = tl.arange(0, B)
      x = tl.load(X + offsets)
      acc = tl.zeros([B], tl.float32)
      result = tl.where(x > 0.0, acc + x, x)
      tl.store(Y + offsets, result)
    }) := rfl

/-! A comma inside a string or a comment, and the one of a tuple, stay. -/

def commas (X Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    x = tl.load(X,)  # call(x,)
    t = (x,)
    tl.device_print("a,)", x,)
    tl.store(Y, t[0],)
  }

example (X Y : RegionName) (B : Nat) : commas X Y B =
    (with_triton_signature signature in triton {
      x = tl.load(X)
      t = (x,)
      tl.device_print("a,)", x)
      tl.store(Y, t[0])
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

/-- The mask given by position is no keyword argument, so it runs last. -/
def positionalMask (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.atomic_add(I + tl.load(I), 1, tl.atomic_xchg(I, 2) > 0)
}
def positionalMaskWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  __atomic_value_0 = tl.load(I)
  __atomic_value_1 = tl.atomic_xchg(I, 2)
  tl.atomic_add(I + __atomic_value_0, 1, __atomic_value_1 > 0)
}
example (I : RegionName) :
    (positionalMask I).surfaceBody = (positionalMaskWrittenOut I).surfaceBody := rfl

end VeriTile.Tests.PythonCallSyntax
