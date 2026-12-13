import VeriTile.Triton

/-!
A variable assigned an integer literal is a Python integer in Triton 3.7.1.
In straight-line code a use is the literal, typed by the tensor beside it.
Where a runtime `if` or a `range` loop carries the variable it is int32, and
a float on the other path or in the body is rejected.
-/

namespace VeriTile.Tests.PythonIntegerVariables

open VeriTile.Triton

def uses (I B : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, B = tl.uint8
  i = tl.load(I)
  byte = tl.load(B)
  a = 1
  signed = a + i
  small = byte + a
}

/-- Beside an int32 value the literal is an integer, not a real. -/
example (I B : RegionName) : (uses I B).surfaceBody[3]? = some (.assign .int [] "signed"
    (.alg (.add .int .nil (.constInt 1) (.ref .int [] "i")))) := rfl

/-- Beside a uint8 value the literal is uint8, and the sum wraps at 2^8. -/
example (I B : RegionName) : (uses I B).surfaceBody[4]? = some (.assign .nat [] "small"
    (.alg (.mod .nat .nil (.add .nat .nil (.ref .nat [] "byte") (.constNat 1))
      (.constNat 256)))) := rfl

/-- A loop body may reassign the variable, so after the loop a use reads it. -/
def counted (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  count = 0
  for j in range(1, 4) { count += 1 }
  total = count + i
}

example (I : RegionName) : (counted I).surfaceBody[3]? = some (.assign .real [] "total"
    (.alg (.add .real .nil (.ref .real [] "count") (.intToReal (.ref .int [] "i"))))) := rfl

/-- error: loop: `acc` is an integer literal before the loop and the body assigns it a float; Triton makes the literal int32 and rejects that. Write the literal as a float -/
#guard_msgs (error) in
def integerAccumulator (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  acc = 0
  for j in range(1, 4) { acc += x }
}

/-- The same accumulator started from a float literal is accepted. -/
def floatAccumulator (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  acc = 0.0
  for j in range(1, 4) { acc += x }
}

/-- error: if: `a` is an integer literal on one path through this `if` and a float on the other; Triton makes the literal int32 and rejects that. Write the literal as a float -/
#guard_msgs (error) in
def branchFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  pid = tl.program_id(0)
  a = 1
  if pid > 0 { a = x }
}

/-- error: if: `a` is an integer literal on one path through this `if` and a float on the other; Triton makes the literal int32 and rejects that. Write the literal as a float -/
#guard_msgs (error) in
def branchLiterals : ComputeKernel := triton {
  pid = tl.program_id(0)
  if pid > 0 { a = 1 } else { a = 2.5 }
  b = a
}

/-- Triton unrolls `tl.static_range` and accepts the integer start. -/
def staticAccumulator (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  acc = 0
  for j in tl.static_range(3) { acc += x }
}

end VeriTile.Tests.PythonIntegerVariables
