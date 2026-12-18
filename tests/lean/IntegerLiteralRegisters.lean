import VeriTile.Triton

/-!
A variable assigned an integer literal, where an `if` or a loop carries it.
Triton 3.7.1 makes it an int32 tensor there, so the register is an integer
one; a `tl.static_range` accumulator that becomes a float in the first
iteration keeps a floating register.
-/

namespace VeriTile.Tests.IntegerLiteralRegisters

open VeriTile.Triton

def afterBranch (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if pid > 0 { a = 2 }
  sum = a + i
  quotient = a / 2
}

/-- After the `if` the variable is an integer: the sum is integer arithmetic. -/
example (I : RegionName) : (afterBranch I).surfaceBody[4]? = some (.assign .int [] "sum" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

/-- True division converts it to fp32 and divides there. -/
example (I : RegionName) : (afterBranch I).surfaceBody[5]? = some (.assign .real [] "quotient"
    (.compute (.alg .fp32 (.div .real .nil (.intToReal (.ref .int [] "a"))
      (.castFloat .real .real (.const 2)))))) := rfl

/-- An int32 tensor on the other path is the same type. -/
def tensorBranch (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if pid > 0 { a = i }
  r = a + i
}

example (I : RegionName) : (tensorBranch I).surfaceBody.getLast? = some (.assign .int [] "r" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

/-- A floating accumulator of a `tl.static_range` loop keeps a floating
register, and the loop stays a loop. After the loop the register is read. -/
def floatAccumulator (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  acc = 0
  for j in tl.static_range(3) { acc += x }
  r = acc
}

example (X : RegionName) : (floatAccumulator X).surfaceBody.drop 1 =
    [.assign .real [] "acc" (.alg (.const 0)),
     .forLoop "j" 3 [.assign .real [] "acc" (.compute (.alg .fp32
       (.add .real .nil (.ref .real [] "acc") (.ref .real [] "x"))))],
     .assign .real [] "r" (.alg (.ref .real [] "acc"))] := rfl

/-- An integer accumulator has an integer register. -/
def integerAccumulator (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  acc = 0
  for j in tl.static_range(3) { acc += i }
  r = acc
}

example (I : RegionName) : (integerAccumulator I).surfaceBody.drop 1 =
    [.assign .int [] "acc" (.alg (.constInt 0)),
     .forLoop "j" 3 [.assign .int [] "acc" (.alg
       (.intFit IntType.i32 (.add .int .nil (.ref .int [] "acc") (.ref .int [] "i"))))],
     .assign .int [] "r" (.alg (.ref .int [] "acc"))] := rfl

/-- Inside a `tl.static_range` loop a variable the loop reassigns is read
from its register in every iteration. -/
def carried (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  a = 0
  for j in tl.static_range(3) {
    y = a + x
    a = y
  }
}

example (X : RegionName) : (carried X).surfaceBody.getLast? =
    some (.forLoop "j" 3 [.assign .real [] "y" (.compute (.alg .fp32
        (.add .real .nil (.ref .real [] "a") (.ref .real [] "x")))),
      .assign .real [] "a" (.compute (.alg .fp32 (.ref .real [] "y")))]) := rfl

/-- An update of an integer variable follows the rules of the expression:
an integer literal keeps it an integer, a Python float makes it fp32, and
`/=` is the true division in fp32. -/
def updates (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  a = i
  a += 1
  b = i
  b = b + 1
  c = i
  c += 1.5
  d = i
  d /= 2
}

example (I : RegionName) : (updates I).surfaceBody[2]? = some (.assign .int [] "a" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.constInt 1))))) := rfl

example (I : RegionName) : (updates I).surfaceBody[4]? = some (.assign .int [] "b" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "b") (.constInt 1))))) := rfl

example (I : RegionName) : (updates I).surfaceBody[6]? = some (.assign .real [] "c"
    (.compute (.alg .fp32 (.add .real .nil (.intToReal (.ref .int [] "c")) (.const 1.5))))) := rfl

example (I : RegionName) : (updates I).surfaceBody[8]? = some (.assign .real [] "d"
    (.compute (.alg .fp32 (.div .real .nil (.intToReal (.ref .int [] "d"))
      (.castFloat .real .real (.const 2)))))) := rfl

/-- A counter of a `range` loop stays an integer. -/
def counter (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  count = 0
  for j in range(1, 4) { count += 1 }
  total = count + i
}

example (I : RegionName) : (counter I).surfaceBody.getLast? = some (.assign .int [] "total" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "count") (.ref .int [] "i"))))) := rfl

/-- After `a = 1`, a branch may assign a program index: Triton makes both
int32 where the paths join. -/
def literalBesideProgramIndex (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if i > 0 {
    a = pid
  }
  r = a + i
}

example (I : RegionName) : (literalBesideProgramIndex I).surfaceBody[3]? = some
    (.ifThen (.gt .int .nil (.ref .int [] "i") (.constInt 0))
      [.assign .int [] "a" (.alg (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))))]) := rfl

example (I : RegionName) : (literalBesideProgramIndex I).surfaceBody[4]? = some
    (.assign .int [] "r" (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

end VeriTile.Tests.IntegerLiteralRegisters
