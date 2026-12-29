import VeriTile.Triton

/-!
A variable assigned an integer literal, where an `if` or a loop carries it.
Triton 3.7.1 makes it an int32 tensor there, so the register is an integer
one; a `tl.static_range` accumulator that becomes a float in the first
iteration keeps a floating register.
-/

namespace VeriTile.Tests.IntegerLiteralRegisters

open VeriTile.Triton

def afterBranch (I : RegionName) : ComputeKernel := triton (I : *i32) {
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if pid > 0:
    a = 2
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
def tensorBranch (I : RegionName) : ComputeKernel := triton (I : *i32) {
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if pid > 0:
    a = i
  r = a + i
}

example (I : RegionName) : (tensorBranch I).surfaceBody.getLast? = some (.assign .int [] "r" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

/-- A floating accumulator of a `tl.static_range` loop keeps a floating
register, and the loop stays a loop. After the loop the register is read. -/
def floatAccumulator (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  acc = 0
  for j in tl.static_range(3):
    acc += x
  r = acc
}

example (X : RegionName) : (floatAccumulator X).surfaceBody.drop 1 =
    [.assign .real [] "acc" (.alg (.const 0)),
     .forLoop "j" 3 [.assign .real [] "acc" (.compute (.alg .fp32
       (.add .real .nil (.ref .real [] "acc") (.ref .real [] "x"))))],
     .assign .real [] "r" (.alg (.ref .real [] "acc"))] := rfl

/-- An integer accumulator has an integer register. -/
def integerAccumulator (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  acc = 0
  for j in tl.static_range(3):
    acc += i
  r = acc
}

example (I : RegionName) : (integerAccumulator I).surfaceBody.drop 1 =
    [.assign .int [] "acc" (.alg (.constInt 0)),
     .forLoop "j" 3 [.assign .int [] "acc" (.alg
       (.intFit IntType.i32 (.add .int .nil (.ref .int [] "acc") (.ref .int [] "i"))))],
     .assign .int [] "r" (.alg (.ref .int [] "acc"))] := rfl

/-- Inside a `tl.static_range` loop a variable the loop reassigns is read
from its register in every iteration. -/
def carried (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  a = 0
  for j in tl.static_range(3):
    y = a + x
    a = y
}

example (X : RegionName) : (carried X).surfaceBody.getLast? =
    some (.forLoop "j" 3 [.assign .real [] "y" (.compute (.alg .fp32
        (.add .real .nil (.ref .real [] "a") (.ref .real [] "x")))),
      .assign .real [] "a" (.compute (.alg .fp32 (.ref .real [] "y")))]) := rfl

/-- An update of an integer variable follows the rules of the expression:
an integer literal keeps it an integer, a Python float makes it fp32, and
`/=` is the true division in fp32. -/
def updates (I : RegionName) : ComputeKernel := triton (I : *i32) {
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
def counter (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  count = 0
  for j in range(1, 4):
    count += 1
  total = count + i
}

example (I : RegionName) : (counter I).surfaceBody.getLast? = some (.assign .int [] "total" (.alg
    (.intFit IntType.i32 (.add .int .nil (.ref .int [] "count") (.ref .int [] "i"))))) := rfl

/-- After `a = 1`, a branch may assign a program index: Triton makes both
int32 where the paths join. -/
def literalBesideProgramIndex (I : RegionName) : ComputeKernel := triton (I : *i32) {
  pid = tl.program_id(0)
  i = tl.load(I)
  a = 1
  if i > 0:
    a = pid
  r = a + i
}

example (I : RegionName) : (literalBesideProgramIndex I).surfaceBody[3]? = some
    (.ifThen (.gt .int .nil (.ref .int [] "i") (.constInt 0))
      [.assign .int [] "a" (.alg (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))))]) := rfl

example (I : RegionName) : (literalBesideProgramIndex I).surfaceBody[4]? = some
    (.assign .int [] "r" (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "a") (.ref .int [] "i"))))) := rfl

/-- A literal of an unsigned type is held as `tl.to_tensor` holds it, and its
uses are unsigned. -/
def unsignedLiteral (U : RegionName) : ComputeKernel := triton (U : *u32) {
  v = 4294967295
  r = v * 3
}

example (U : RegionName) : (unsignedLiteral U).surfaceBody[0]? =
    some (.assign .nat [] "v" (.alg (.constNat 4294967295))) := rfl
example (U : RegionName) : (unsignedLiteral U).surfaceBody[1]? = (triton (U : *u32) {
    v = tl.to_tensor(4294967295)
    r = v * 3
  }).surfaceBody[1]? := rfl

/-- A choice of literals with one outside int32 is an `if`: each has the type
that Triton gives it. -/
def chosenLiteral (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  x = 3000000000 if b else 7
  tl.store(L, x)
}

example (L : RegionName) (b : Bool) : (chosenLiteral L b).surfaceBody = (triton (L : *i64) {
    if b:
      x = 3000000000
    else:
      x = 7
    tl.store(L, x)
  }).surfaceBody := rfl

def chosenOperand (I L : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, L : *i64) {
  tl.store(L, tl.maximum(tl.load(I), 5000000000 if b else 7))
}

example (I L : RegionName) (b : Bool) : (chosenOperand I L b).surfaceBody = (triton (I : *i32, L : *i64) {
    if b:
      tl.store(L, tl.maximum(tl.load(I), 5000000000))
    else:
      tl.store(L, tl.maximum(tl.load(I), 7))
  }).surfaceBody := rfl

/-- error: if: `v` is an integer of one type on one path through this `if` and of another type on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs in
def runtimeTypes (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 7
  if tl.load(I) > 1:
    v = 3000000000
  tl.store(L, v)
}

/-! ## A variable whose integer type a compile-time condition decides -/

/-- What reads the variable stands on each path, at the type it has there. -/
def typePerPath (I U L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64) {
  if n > 3:
    x = 5000000000
  elif b:
    x = tl.load(U)
  else:
    x = 2147483647
  tl.store(L, x + 1)
}

example (I U L : RegionName) (n : Nat) (b : Bool) :
    let first := (triton (I : *i32, U : *u32, L : *i64) {
      x = 5000000000
      tl.store(L, x + 1)
    }).surfaceBody
    let second := (triton (I : *i32, U : *u32, L : *i64) {
      x = tl.load(U)
      tl.store(L, x + 1)
    }).surfaceBody
    let third := (triton (I : *i32, U : *u32, L : *i64) {
      x = 2147483647
      tl.store(L, x + 1)
    }).surfaceBody
    let paths (part : List ComputeStmt → List ComputeStmt) : ComputeStmt :=
      .ifThenElse (.gt .nat .nil (.constNat n) (.constNat 3)) (part first)
        [.ifThenElse (.constBool b) (part second) (part third)]
    (typePerPath I U L n b).surfaceBody = [paths (·.take 1), paths (·.drop 1)] := rfl

/-- What stands in place of a statement on a path that Triton rejects. -/
def rejected : ComputeStmt :=
  .alg (.ifThen (.lt .nat .nil (.natRequire (.constBool Bool.false) (.constNat 1)) (.constNat 0)) [])

/-- The first statement that is written for each value of a condition, on the path where
the condition holds. -/
def whereItHolds (kernel : ComputeKernel) : Option (Op .bool [] × List ComputeStmt) :=
  kernel.surfaceBody.findSome? fun
    | .ifThenElse c first _ => some (c, first)
    | _ => none

/-- Triton rejects the loop where `n > 3` holds, and compiles it elsewhere. -/
def carriedType (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  x = tl.load(I)
  for i in range(3):
    if n > 3:
      x = tl.load(L)
  tl.store(L, x)
}

example (I L : RegionName) (n : Nat) : whereItHolds (carriedType I L n) =
    some (.gt .nat .nil (.constNat n) (.constNat 3), [rejected]) := rfl

def undecidedInBranch (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  if tl.load(I) > 1:
    if n > 3:
      y = tl.load(L)
  tl.store(L, y)
}

example (I L : RegionName) (n : Nat) : whereItHolds (undecidedInBranch I L n) =
    some (.gt .nat .nil (.constNat n) (.constNat 3), [rejected]) := rfl

/-- `x.to` and `x.dtype` read the variable too. -/
def convertedPerPath (I U L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64) {
  x = tl.load(I)
  if n > 3:
    x = tl.load(U)
  tl.store(L, x.to(tl.int64))
  tl.store(L + 1, tl.full((), 7, x.dtype))
}

example (I U L : RegionName) (n : Nat) :
    let unsigned := (triton (I : *i32, U : *u32, L : *i64) {
      x = tl.load(U)
      tl.store(L, x.to(tl.int64))
      tl.store(L + 1, tl.full((), 7, x.dtype))
    }).surfaceBody
    let signed := (triton (I : *i32, U : *u32, L : *i64) {
      x = tl.load(I)
      tl.store(L, x.to(tl.int64))
      tl.store(L + 1, tl.full((), 7, x.dtype))
    }).surfaceBody
    let paths (part : List ComputeStmt → List ComputeStmt) : ComputeStmt :=
      .ifThenElse (.gt .nat .nil (.constNat n) (.constNat 3)) (part unsigned) (part signed)
    (convertedPerPath I U L n).surfaceBody.drop 2 = [paths fun body => (body.drop 1).take 1, paths (·.drop 2)] := rfl

def convertedInBranch (I U L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64) {
  x = tl.load(I)
  if tl.load(I) > 1:
    if n > 3:
      x = tl.load(U)
  tl.store(L, x.to(tl.int64))
}

example (I U L : RegionName) (n : Nat) : whereItHolds (convertedInBranch I U L n) =
    some (.gt .nat .nil (.constNat n) (.constNat 3), [rejected]) := rfl

-- Triton compares the types at the tensor condition also when nothing reads the
-- variable afterwards.
def unreadInBranch (I U L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, U : *u32, L : *i64) {
  v = tl.load(I)
  if tl.load(I) > 1:
    if n > 3:
      v = tl.load(U)
  tl.store(L, 1)
}

example (I U L : RegionName) (n : Nat) : whereItHolds (unreadInBranch I U L n) =
    some (.gt .nat .nil (.constNat n) (.constNat 3), [rejected]) := rfl

/-- A variable of one path only is undefined after the `if` and free for a new
use. -/
def reusedName (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  if tl.load(I) > 1:
    v = 3000000000 if n > 3 else 5
    tl.store(L, v)
  if tl.load(I) > 2:
    v = tl.load(I)
    tl.store(L + 1, v)
}

end VeriTile.Tests.IntegerLiteralRegisters
