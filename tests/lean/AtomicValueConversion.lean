import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts the operand of an atomic operation to the element
type of the pointer: an int64 operand of an int32 pointer is truncated, a
uint32 one is reinterpreted, and a Python integer outside the range keeps its
low bits. Each kernel lowers to the statements of the explicit conversion. -/
namespace VeriTile.Tests.AtomicValueConversion
open VeriTile.Triton

def wide (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x)
}

def wideExplicit (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, tl.cast(x, tl.int32))
}

example (A O : RegionName) : (wide A O).surfaceBody = (wideExplicit A O).surfaceBody := rfl

def unsignedOperand (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x)
}

def unsignedExplicit (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, tl.cast(x, tl.int32))
}

example (A O : RegionName) :
    (unsignedOperand A O).surfaceBody = (unsignedExplicit A O).surfaceBody := rfl

def literal (O : RegionName) : ComputeKernel := triton (O : *i32) {
  o = tl.arange(0, 8)
  tl.atomic_add(O + o, 3000000000)
}

/-- The integer is a tensor of its own type, uint32, and is then converted. -/
def literalWrapped (O : RegionName) : ComputeKernel := triton (O : *i32) {
  o = tl.arange(0, 8)
  tl.atomic_add(O + o, tl.cast(tl.to_tensor(3000000000), tl.int32))
}

example (O : RegionName) : (literal O).surfaceBody = (literalWrapped O).surfaceBody := rfl

def same (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x)
}

example (A O : RegionName) : (same A O).surfaceBody.getLast? =
    some (.atomicAdd .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) .none (some ⟨IntType.i32, FitKind.wraps⟩)) := rfl

end VeriTile.Tests.AtomicValueConversion
