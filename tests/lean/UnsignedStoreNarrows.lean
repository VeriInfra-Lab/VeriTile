import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts a stored value to the element type of the pointer.
Into an unsigned region a wider unsigned value is truncated, as by an explicit
`tl.cast`, and an integer literal keeps its low bits: 300 stored into uint8 is
44 and -1 is 255. The operand of an atomic is converted the same way. -/
namespace VeriTile.Tests.UnsignedStoreNarrows
open VeriTile.Triton

def uint32IntoUint8 (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint32IntoUint8Explicit (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint8))
}

example (A O : RegionName) :
    (uint32IntoUint8 A O).surfaceBody = (uint32IntoUint8Explicit A O).surfaceBody := rfl

def uint64IntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint64IntoUint32Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint32))
}

example (A O : RegionName) :
    (uint64IntoUint32 A O).surfaceBody = (uint64IntoUint32Explicit A O).surfaceBody := rfl

def uint64IntoUint16 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u16) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint64IntoUint16Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u16) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint16))
}

example (A O : RegionName) :
    (uint64IntoUint16 A O).surfaceBody = (uint64IntoUint16Explicit A O).surfaceBody := rfl

/-- Into a signed type of 16 bits a uint64 value keeps its low 16 bits. -/
def uint64IntoInt16 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *i16) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint64IntoInt16Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *i16) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.int16))
}

example (A O : RegionName) :
    (uint64IntoInt16 A O).surfaceBody = (uint64IntoInt16Explicit A O).surfaceBody := rfl

def sumIntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x + 1)
}

def sumIntoUint32Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x + 1, tl.uint32))
}

example (A O : RegionName) :
    (sumIntoUint32 A O).surfaceBody = (sumIntoUint32Explicit A O).surfaceBody := rfl

def maskedIntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x, mask=o < 4)
}

def maskedIntoUint32Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint32), mask=o < 4)
}

example (A O : RegionName) :
    (maskedIntoUint32 A O).surfaceBody = (maskedIntoUint32Explicit A O).surfaceBody := rfl

def atomicIntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x)
}

def atomicIntoUint32Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, tl.cast(x, tl.uint32))
}

example (A O : RegionName) :
    (atomicIntoUint32 A O).surfaceBody = (atomicIntoUint32Explicit A O).surfaceBody := rfl

def literalIntoUint8 (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 300)
}

def literalIntoUint8Explicit (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 44)
}

example (A O : RegionName) :
    (literalIntoUint8 A O).surfaceBody = (literalIntoUint8Explicit A O).surfaceBody := rfl

def negativeLiteralIntoUint8 (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, -1)
}

def negativeLiteralIntoUint8Explicit (A O : RegionName) : ComputeKernel :=
    triton (A : *u32, O : *u8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 255)
}

example (A O : RegionName) :
    (negativeLiteralIntoUint8 A O).surfaceBody = (negativeLiteralIntoUint8Explicit A O).surfaceBody := rfl

def wideLiteralIntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u32, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 5000000000)
}

def wideLiteralIntoUint32Explicit (A O : RegionName) : ComputeKernel :=
    triton (A : *u32, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 705032704)
}

example (A O : RegionName) :
    (wideLiteralIntoUint32 A O).surfaceBody = (wideLiteralIntoUint32Explicit A O).surfaceBody := rfl

/-- The maximum of a uint64 tensor is uint64. -/
def maxIntoUint32 (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.max(x, 0)
  tl.store(O, m)
}

def maxIntoUint32Explicit (A O : RegionName) : ComputeKernel := triton (A : *u64, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.max(x, 0)
  tl.store(O, tl.cast(m, tl.uint32))
}

example (A O : RegionName) :
    (maxIntoUint32 A O).surfaceBody = (maxIntoUint32Explicit A O).surfaceBody := rfl

/-- A store that widens stores the value as it is. -/
def widening (A O : RegionName) : ComputeKernel := triton (A : *u8, O : *u32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

example (A O : RegionName) : (widening A O).surfaceBody[2]? =
    some (.store .nat [8] (.region (.cast O) (.ref .nat [8] "o")) (.alg (.ref .nat [8] "x")) .none) := rfl

end VeriTile.Tests.UnsignedStoreNarrows
