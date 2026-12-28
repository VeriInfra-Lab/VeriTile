import VeriTile.Triton.DSL.CallSignature

/-!
# Checks on the paths around a `return`

Triton 3.7.1 checks the types of the variables where the two paths of an `if`
meet, and compiles the statements after an `if` whose two paths return. The DSL
makes these checks on the kernel as it is written, before it puts the statements
after an `if` on the paths that go on. The accepted and the rejected kernels were
compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.ReturnChecks

/-! ## Variables -/

/- Triton knows no `y` after the `if`. -/
/-- error: `y` is a variable of the kernel; it has no value before an assignment on every path to this place, and a length, a shape or a count cannot read it -/
#guard_msgs (error) in
def definedOnOnePath (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      if A == i:
          return
      else:
          y = 2
  tl.store(L, y)
}

/-- error: `y` is a variable of the kernel; it has no value before an assignment on every path to this place, and a length, a shape or a count cannot read it -/
#guard_msgs (error) in
def definedOnOnePathWithoutLoop (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      return
  else:
      y = 2
  tl.store(L, y)
}

/-- error: if: `y` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
def shapeChanges (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  y = tl.arange(0, 4)
  for i in tl.static_range(2):
      if A == i:
          return
      else:
          y = 2
  tl.store(L, y)
}

/-- The variable has one type on both paths. -/
def definedBefore (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  y = 1
  if A > 0:
      return
  else:
      y = 2
  tl.store(L, y)
}

/-- error: `y` is a variable of the kernel; it has no value before an assignment on every path to this place, and a length, a shape or a count cannot read it -/
#guard_msgs (error) in
def nestedReturn (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      if A > 1:
          return
      else:
          y = 2
  else:
      y = 3
  tl.store(L, y)
}

/- Nothing runs after the `if`, and Triton compiles it all the same. -/
/-- error: tl.arange: the length 3 is not a power of 2: Triton rejects this -/
#guard_msgs (error) in
def bothReturn (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      if A > i:
          return
      else:
          return
  y = tl.arange(0, 3)
}

/-- error: tl.arange: the length 3 is not a power of 2: Triton rejects this -/
#guard_msgs (error) in
def bothReturnWithoutLoop (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      return
  else:
      return
  y = tl.arange(0, 3)
}

def bothReturnThenStore (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      return
  else:
      return
  tl.store(L, 1)
}

/-! ## Block pointers -/

/-- Only the path without the `return` reaches the read, and it assigns `p`. -/
def movedOnLivePath (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      return
  else:
      p = tl.advance(p, (0, 16))
  tl.store(p, 1.0)
}

/- The path that goes on has no statement, and Triton keeps a choice between the
two pointers. -/
/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def movedBeforeReturn (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.advance(p, (0, 16))
      return
  tl.store(p, 1.0)
}

/-- Nothing reads `p`. -/
def movedAndNotRead (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.advance(p, (0, 16))
      return
  tl.store(X, 1.0)
}

/- Two paths go on with two pointers. -/
/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def movedNextToReturn (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.advance(p, (0, 16))
      if A > 1:
          return
  tl.store(p, 1.0)
}

/-- `q` is `p` on both paths. -/
def copiedBeforeReturn (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  q = p
  if A > 0:
      p = q
      return
  tl.store(p, 1.0)
}

/-! ## Spellings -/

def returnNone (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      return None
  tl.store(L, 1)
}

/-- The count of the inner loop is a number in each iteration of the outer one. -/
def innerCount (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(3):
      for j in tl.static_range(i):
          if A == j:
              return
      tl.store(L, i)
}

/-- So is the index of a `tl.static_range` loop. -/
def indexCondition (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      if not i:
          tl.store(L, 1)
      if i and A > 0:
          return
}

/-- A constexpr integer is a condition. -/
def integerCondition (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if n:
      tl.store(L, 1)
  if n and A > 0:
      tl.store(L, 2)
  if not n:
      tl.store(L, 3)
}

example (L : RegionName) (a : Int) (n : Nat) :
    (integerCondition L a n).surfaceBody[1]? = some (.ifThen (.ne .nat .nil (.constNat n) (.constNat 0))
      [.store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.castNatToInt (.constNat 1))) .none]) := rfl

/-- A constexpr Bool is a condition as it stands. -/
def boolCondition (L : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if b and A > 0:
      tl.store(L, 1)
  if not (b) or A > 0:
      tl.store(L, 2)
}

example (L : RegionName) (a : Int) (b : Bool) : ∃ positive yes no,
    (boolCondition L a b).surfaceBody.drop 1 =
      [.ifThen (.boolAnd .nil (.constBool b) positive) yes,
       .ifThen (.boolOr .nil (.boolNot (.constBool b)) positive) no] := ⟨_, _, _, rfl⟩

end VeriTile.Tests.ReturnChecks
