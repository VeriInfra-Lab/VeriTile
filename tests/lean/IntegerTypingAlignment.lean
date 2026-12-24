import VeriTile.Triton

/-!
Forms Triton 3.7.1 compiles that follow from how it types integers: every
assignment makes a tensor, a Python integer in a comparison becomes a tensor
of its own type, and a signed value takes part in bitwise operations. Each
kernel below was compiled by Triton 3.7.1; the rejected ones are rejected by
it with "Nonrepresentable integer".
-/

namespace VeriTile.Tests.IntegerTypingAlignment

open VeriTile.Triton

/-- The augmented assignments. -/
def augmented (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  a = tl.load(I + tl.arange(0, 4))
  a //= 2
  a %= 7
  a &= 255
  a |= 1
  a ^= 3
  a <<= 1
  a >>= 1
}

example (I : RegionName) : (augmented I).surfaceBody.length = 8 := rfl

/-- `a //= e` is `a = a // e`. -/
def augmentedWritten (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  a = tl.load(I + tl.arange(0, 4))
  a = a // 2
  a = a % 7
  a = a & 255
  a = a | 1
  a = a ^ 3
  a = a << 1
  a = a >> 1
}

example (I : RegionName) : augmented I = augmentedWritten I := rfl

/-- A written integer of an unsigned type converts the operand beside it in a
comparison, `tl.maximum`, `tl.minimum` and beside a Bool. -/
def unsignedLiterals (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  l = tl.load(L + o)
  c1 = l < 9223372036854775808
  c2 = l == 18446744073709551615
  c3 = tl.maximum(i, 9223372036854775808)
  c4 = tl.minimum(18446744073709551615, i)
  c5 = (i < 3) + 9223372036854775808
}

/-- A signed value held as a natural number in bitwise operations. -/
def signedBitwise (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  pid = tl.program_id(0)
  i = tl.load(I + tl.arange(0, 4))
  b1 = pid & -1
  b2 = -1 | pid
  b3 = pid ^ -8
  b4 = ~pid
  b5 = pid & i
  b6 = i << -1
}

/-- `tl.umulhi` beside a Python integer, which becomes a tensor of its own
type. -/
def umulhiLiteral (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  h1 = tl.umulhi(u, 3)
  h2 = tl.umulhi(u, -1)
}

/-- Range bounds that are signed values, and a descending range to any stop. -/
def signedRanges (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  o = tl.arange(0, 4)
  pid = tl.program_id(0)
  n = tl.sum(tl.load(L + o), axis=0)
  m = tl.sum(tl.load(I + o), axis=0)
  for q in range(pid + -1) {
    r1 = q
  }
  for q in range(n) {
    r2 = q
  }
  for q in range(m, 3, 1) {
    r3 = q
  }
  for q in range(8, m, -2) {
    r4 = q
  }
}

/-- A negative literal added to a pointer, and the value of an atomic inside
an expression. -/
def pointersAndAtomics (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + -1 + o)
  r = tl.atomic_xchg(I + o, i) + 5
  s = tl.atomic_cas(I + o, i, i) + 5
}

/-- error: Python integer 18446744073709551616 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs (error) in
def assignedTooLarge : ComputeKernel := triton {
  a = 18446744073709551616
}

/-- error: Python integer -9223372036854775809 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs (error) in
def storedTooSmall (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  tl.store(I + tl.arange(0, 4), -9223372036854775809)
}

/-- error: Python integer 18446744073709551616 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs (error) in
def unsignedOtherTooLarge (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  o = tl.arange(0, 4)
  b = tl.load(B + o, mask=o < 2, other=18446744073709551616)
}

/-- error: Python integer 18446744073709551616 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs (error) in
def comparedTooLarge (L : RegionName) : ComputeKernel := triton {
  tl.region L = tl.int64
  l = tl.load(L + tl.arange(0, 4))
  c = l < 18446744073709551616
}

-- The index of `tl.static_range` is a Python integer: the sum is formed in
-- Python and is outside 64 bits in the last iteration.
/-- error: Python integer 18446744073709551618 is outside 64 bits and cannot be a Triton value: Triton rejects this -/
#guard_msgs (error) in
def staticIndexTooLarge : ComputeKernel := triton {
  for q in tl.static_range(4) {
    r = q + 18446744073709551615
  }
}

/-- Python arithmetic on Python integers has no limit; the result is what
becomes a tensor. -/
def pythonArithmetic : ComputeKernel := triton {
  a = 18446744073709551616 - 18446744073709551615
}

end VeriTile.Tests.IntegerTypingAlignment
