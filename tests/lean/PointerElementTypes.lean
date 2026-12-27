import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-! The element type of a pointer comes from the call, so it stands outside the
braces: in the header `triton (X : *fp32) { … }` or in a call signature. An
access through a pointer without one is an error; no type is assumed. -/
namespace VeriTile.Tests.PointerElementTypes
open VeriTile.Triton

/-- The two places that state the types. -/
def header (X O : RegionName) : ComputeKernel := triton (X : *i32, O : *i32) {
  o = tl.arange(0, 8)
  tl.store(O + o, tl.load(X + o) + 1)
}
def signature : CallSignature where
  pointers := [("X", .i32), ("O", .i32)]
def called (X O : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    o = tl.arange(0, 8)
    tl.store(O + o, tl.load(X + o) + 1)
  }

/-- Every element type has the name Triton prints for it. -/
def everyType (A B C D E F G H I J K L M N O : RegionName) : ComputeKernel :=
    triton (A : *i1, B : *i8, C : *i16, D : *i32, E : *i64, F : *u8, G : *u16, H : *u32,
      I : *u64, J : *fp16, K : *bf16, L : *fp32, M : *fp64, N : *fp8e4nv, O : *fp8e5) {
  a = tl.load(A)
  b = tl.load(B)
  c = tl.load(C)
  d = tl.load(D)
  e = tl.load(E)
  f = tl.load(F)
  g = tl.load(G)
  h = tl.load(H)
  i = tl.load(I)
  j = tl.load(J)
  k = tl.load(K)
  l = tl.load(L)
  m = tl.load(M)
  n = tl.load(N)
  o = tl.load(O)
}

/-- A Lean parameter with an element type carries it by itself. -/
def typedParameter (X : Region .fp32) (O : RegionName) : ComputeKernel := triton (O : *fp32) {
  tl.store(O, tl.load(X))
}

/-- In the internal form `$(X)` is the pointer `X`, with its type. -/
def spliced (X O : RegionName) : ComputeKernel := lowered_triton (X : *i32, O : *i32) {
  o = tl.arange(0, 8)
  tl.store($(O) + o, tl.load($(X) + o) + 1)
}
example (X O : RegionName) : spliced X O = header X O := rfl

/-- A body that touches no memory needs no header. -/
def noMemory : ComputeKernel := triton {
  o = tl.arange(0, 8)
}

/-! ## A pointer without a type -/

/-- error: pointer `X` has no element type. Triton takes it from the call: declare it before the body, `triton (X : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredLoad (X O : RegionName) : ComputeKernel := triton (O : *fp32) {
  tl.store(O, tl.load(X))
}

/-- error: pointer `O` has no element type. Triton takes it from the call: declare it before the body, `triton (O : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredStore (X O : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(O, tl.load(X))
}

/-- error: pointer `X` has no element type. Triton takes it from the call: declare it before the body, `triton (X : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredThroughRegister (X : RegionName) : ComputeKernel := triton {
  p = X + tl.arange(0, 8)
  v = tl.load(p)
}

/-- error: pointer `X` has no element type. Triton takes it from the call: declare it before the body, `triton (X : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredAtomic (X : RegionName) : ComputeKernel := triton {
  v = tl.atomic_add(X, 1)
}

/-- error: pointer `X` has no element type. Triton takes it from the call: declare it before the body, `triton (X : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredBlockPointer (X : RegionName) : ComputeKernel := triton {
  p = tl.make_block_ptr(base=X, shape=(16, 16), strides=(16, 1),
    offsets=(0, 0), block_shape=(8, 8), order=(1, 0))
  v = tl.load(p)
}

/-- error: pointer `X` has no element type. Triton takes it from the call: declare it before the body, `triton (X : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def undeclaredConverted (X : RegionName) : ComputeKernel := triton {
  v = tl.load(X).to(tl.int32)
}

/-! ## Declarations that are not accepted -/

/-- error: tl.region is not Triton source; a pointer's element type comes from the call: write `triton (X : *fp32) { … }`, or state it in the call signature -/
#guard_msgs in
def writtenInBody (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X)
}

/-- error: `*f32` is not a pointer type the DSL knows; the element types are i1, i8, i16, i32, i64, u8, u16, u32, u64, fp16, bf16, fp32, fp64, fp8e4nv, fp8e5 -/
#guard_msgs in
def unknownType (X : RegionName) : ComputeKernel := triton (X : *f32) {
  v = tl.load(X)
}

/-- error: argument `X` is declared twice -/
#guard_msgs in
def declaredTwice (X : RegionName) : ComputeKernel := triton (X : *fp32, X : *i32) {
  v = tl.load(X)
}

/-- error: pointer `X` already has an element type; write its name -/
#guard_msgs in
def secondType (X : RegionName) : ComputeKernel := lowered_triton (X : *fp32) {
  v = tl.load($((X : Region .int)))
}

end VeriTile.Tests.PointerElementTypes
