import VeriTile.Triton

/-!
A variable assigned an integer literal is an int32 tensor in Triton 3.7.1:
a use reads the variable and is typed as an int32 tensor is. Where a runtime
`if` or a `range` loop carries the variable, a float on the other path or in
the body is rejected.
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

/-- Beside an int32 value the sum is integer arithmetic on the variable. -/
example (I B : RegionName) : (uses I B).surfaceBody[3]? = some (.assign .int [] "signed"
    (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

/-- Beside a uint8 value the variable is still int32: the uint8 value is
widened and the sum is a signed one, as Triton's `extui` to i32 and `addi`. -/
example (I B : RegionName) : (uses I B).surfaceBody[4]? = some (.assign .int [] "small"
    (.alg (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "byte")) (.ref .int [] "a"))))) := rfl

/-- Beside a Python float the variable is converted to fp32, and a literal
that uint8 cannot hold is no obstacle: the variable is int32. -/
def floats (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  byte = tl.load(B)
  a = 3
  scaled = a * 2.5
  big = 300
  sum = byte + big
}

example (B : RegionName) : (floats B).surfaceBody[2]? = some (.assign .real [] "scaled"
    (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "a")) (.const 2.5))))) := rfl

example (B : RegionName) : (floats B).surfaceBody[4]? = some (.assign .int [] "sum"
    (.alg (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "byte")) (.ref .int [] "big"))))) := rfl

/-- A loop body may reassign the variable, so after the loop a use reads it. -/
def counted (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  count = 0
  for j in range(1, 4) { count += 1 }
  total = count + i
}

example (I : RegionName) : (counted I).surfaceBody[3]? = some (.assign .int [] "total"
    (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "count") (.ref .int [] "i"))))) := rfl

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
