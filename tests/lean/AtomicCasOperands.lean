import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts neither operand of `tl.atomic_cas`: the comparand
and the new value must already have the width and the shape of the pointer's
elements. An integer has no sign there. -/
namespace VeriTile.Tests.AtomicCasOperands
open VeriTile.Triton

#guard_msgs in
def sameType (I : RegionName) : ComputeKernel := triton (I : *i32) {
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  tl.atomic_cas(I + o, i, i)
}

/-- error: Triton rejects tl.atomic_cas of fp32 and int32 at a pointer to int32: the values are fp32 and int32, and memory holds int32 -/
#guard_msgs in
def floatComparand (A I : RegionName) : ComputeKernel := triton (A : *fp32, I : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  i = tl.load(I + o)
  tl.atomic_cas(I + o, x, i)
}

/-- error: Triton rejects tl.atomic_cas of int32 and int32 at a pointer to int64: the values are int32 and int32, and memory holds int64 -/
#guard_msgs in
def narrowIntoWide (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  tl.atomic_cas(L + o, i, i)
}

/-- error: Triton rejects tl.atomic_cas of int32 and int64 at a pointer to int32: the values are int32 and int64, and memory holds int32 -/
#guard_msgs in
def wideIntoNarrow (I J : RegionName) : ComputeKernel := triton (I : *i32, J : *i64) {
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  tl.atomic_cas(I + o, i, j)
}

/-! A written integer is int32 when it fits, a written float is fp32, and an
index value is int32: each is an operand of a pointer of that type. Checked
on Triton 3.7.1. -/

#guard_msgs in
def writtenOperands (I X : RegionName) : ComputeKernel := triton (I : *i32, X : *fp32) {
  o = tl.arange(0, 4)
  pid = tl.program_id(0)
  tl.atomic_cas(I + 2, 0, -1)
  tl.atomic_cas(I + 2, 3, pid + 1)
  tl.atomic_cas(I + 2, pid - 3, 9)
  tl.atomic_cas(I + o, o + 1, o)
  tl.atomic_cas(X + 2, 3.0, 5.0)
}

#guard_msgs in
def writtenWide (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.atomic_cas(L + 2, 5000000000, 5000000000)
}

/-- error: Triton rejects tl.atomic_cas of the Python integer 3 and the Python integer 5 at a pointer to int64: the values are int32 and int32, and memory holds int64 -/
#guard_msgs in
def writtenIntoWide (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.atomic_cas(L + 2, 3, 5)
}

/-- error: Triton rejects tl.atomic_cas of the Python integer 3 and the Python integer 5000000000 at a pointer to int32: the values are int32 and int64, and memory holds int32 -/
#guard_msgs in
def writtenTooWide (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.atomic_cas(I + 2, 3, 5000000000)
}

/-- error: Triton rejects tl.atomic_cas of the Python integer 3 and the Python integer 5 at a pointer to fp32: the values are int32 and int32, and memory holds fp32 -/
#guard_msgs in
def writtenIntegerIntoFloat (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.atomic_cas(X + 2, 3, 5)
}

/-- error: Triton rejects tl.atomic_cas of the Python float 3.0 and the Python integer 5 at a pointer to int32: the values are fp32 and int32, and memory holds int32 -/
#guard_msgs in
def writtenFloatIntoInteger (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.atomic_cas(I + 2, 3.0, 5)
}

/-- error: tl.atomic_cas: an operand whose shape differs from the pointer's: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def scalarOperands (I : RegionName) : ComputeKernel := triton (I : *i32) {
  o = tl.arange(0, 8)
  tl.atomic_cas(I + o, 1, 2)
}

/-! Triton 3.7.1 compiles the operation on elements of 16 bits, and reads the
bits of an integer of the other sign. -/

#guard_msgs in
def sixteenBits (D W H B : RegionName) : ComputeKernel := triton (D : *i16, W : *u16, H : *fp16, B : *bf16) {
  d = tl.load(D)
  tl.atomic_cas(D + 8, d, d)
  w = tl.load(W)
  tl.atomic_cas(W + 8, w, w)
  h = tl.load(H)
  tl.atomic_cas(H + 8, h, h)
  b = tl.load(B)
  tl.atomic_cas(B + 8, b, b)
}

def lock (U : RegionName) : ComputeKernel := triton (U : *u32) {
  tl.atomic_cas(U + 8, 0, 1)
}

example (U : RegionName) : (lock U).surfaceBody = [.atomicRMW .cas .nat []
    (.region (Region.cast U) (.constNat 8)) (.alg (Op.natToUnsigned 32 (.constNat 0)))
    (some (.alg (Op.natToUnsigned 32 (.constNat 1)))) .none none] := rfl

#guard_msgs in
def otherSign (I U L Q : RegionName) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64, Q : *u64) {
  i = tl.load(I)
  u = tl.load(U)
  l = tl.load(L)
  q = tl.load(Q)
  tl.atomic_cas(I + 8, u, i)
  tl.atomic_cas(U + 8, i, u)
  tl.atomic_cas(L + 8, l, q)
  tl.atomic_cas(Q + 8, l, q)
}

/-- error: Triton rejects tl.atomic_cas of the Python integer 3 and the Python integer 4 at a pointer to int16: the values are int32 and int32, and memory holds int16 -/
#guard_msgs in
def writtenIntoShort (D : RegionName) : ComputeKernel := triton (D : *i16) {
  tl.atomic_cas(D + 8, 3, 4)
}

/-- error: Triton rejects tl.atomic_cas of uint8 and uint8 at a pointer to uint8: it needs elements of 16, 32 or 64 bits -/
#guard_msgs in
def bytes (C : RegionName) : ComputeKernel := triton (C : *u8) {
  c = tl.load(C)
  tl.atomic_cas(C + 8, c, c)
}

/-- The result has the type of the new value. -/
def signedResult (U L : RegionName) : ComputeKernel := triton (U : *u32, L : *i64) {
  z = tl.atomic_cas(U + 8, 0, 1)
  tl.store(L, z)
}

example (U L : RegionName) : (signedResult U L).surfaceBody.drop 1 = (triton (U : *u32, L : *i64) {
    z = tl.load(U)
    z = tl.cast(z, tl.int32)
    tl.store(L, z)
  }).surfaceBody.drop 1 := rfl

/-- A choice of written integers is an `if`: each has its own type. -/
def chosenValue (U L : RegionName) (b : Bool) : ComputeKernel := triton (U : *u32, L : *i64) {
  z = tl.atomic_cas(U + 8, 4, 3000000000 if b else 5)
  tl.store(L, z // 2)
}

example (U L : RegionName) (b : Bool) : (chosenValue U L b).surfaceBody = (triton (U : *u32, L : *i64) {
    if b:
      z = tl.atomic_cas(U + 8, 4, 3000000000)
      tl.store(L, z // 2)
    else:
      z = tl.atomic_cas(U + 8, 4, 5)
      tl.store(L, z // 2)
  }).surfaceBody := rfl

/-- So is a number that Python computes from such a choice. -/
def computedChoice (U I : RegionName) (b : Bool) : ComputeKernel := triton (U : *u32, I : *i32) {
  tl.atomic_add(U + 8, -(3000000000 if b else 7))
  v = (2000000000 if b else 7) * 2
  tl.store(I, v)
}

example (U I : RegionName) (b : Bool) : (computedChoice U I b).surfaceBody = (triton (U : *u32, I : *i32) {
    if b:
      tl.atomic_add(U + 8, -3000000000)
    else:
      tl.atomic_add(U + 8, -7)
    if b:
      v = 4000000000
    else:
      v = 14
    tl.store(I, v)
  }).surfaceBody := rfl

/-- The same for the atomics that convert their operand. -/
def chosenMaximum (I U : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, U : *u32) {
  tl.atomic_max(I + 8, 7 if b else -3000000000)
  tl.atomic_add(U + 8, 3000000000 if b else 7)
}

example (I U : RegionName) (b : Bool) : (chosenMaximum I U b).surfaceBody = (triton (I : *i32, U : *u32) {
    if b:
      tl.atomic_max(I + 8, 7)
    else:
      tl.atomic_max(I + 8, -3000000000)
    if b:
      tl.atomic_add(U + 8, 3000000000)
    else:
      tl.atomic_add(U + 8, 7)
  }).surfaceBody := rfl

/-- A written integer is held as `tl.to_tensor` holds it. -/
example (U : RegionName) : (triton (U : *u32) {
    z = tl.atomic_cas(U + 8, 3000000001, 3000000000)
  }).surfaceBody = (triton (U : *u32) {
    z = tl.atomic_cas(U + 8, tl.to_tensor(3000000001), tl.to_tensor(3000000000))
  }).surfaceBody := rfl

/-- A written integer that fp32 does not hold is an integer tensor first. -/
example (I L G : RegionName) : (triton (I : *i32, L : *i64, G : *fp64) {
    tl.atomic_xchg(L + 8, 16777217)
    tl.atomic_max(I + 8, 16777217)
    tl.atomic_add(G + 8, 2147483647)
    tl.store(G + 8, 2147483647)
  }).surfaceBody = (triton (I : *i32, L : *i64, G : *fp64) {
    tl.atomic_xchg(L + 8, tl.to_tensor(16777217))
    tl.atomic_max(I + 8, tl.to_tensor(16777217))
    tl.atomic_add(G + 8, tl.to_tensor(2147483647))
    tl.store(G + 8, tl.full([], 2147483647, tl.float64))
  }).surfaceBody := rfl

end VeriTile.Tests.AtomicCasOperands
