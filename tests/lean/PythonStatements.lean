import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! Statements and signs of Python that the DSL reads or names. -/
namespace VeriTile.Tests.PythonStatements
open VeriTile.Triton

/-! A load less a value is an ordinary difference: it is the same statement with
the load in parentheses. -/

def differences (X I U : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32, U : *u32) {
  a = tl.load(X) - 1.0
  b = tl.load(I) - tl.load(I + 1)
  c = tl.load(U) - tl.load(U + 1)
  d = tl.load(X + tl.arange(0, 4)) - a
  e = tl.load(X) - 1.0 if b > 0 else 2.0
  tl.store(X + tl.arange(0, 4), d + e)
  tl.store(I, b)
  tl.store(U, c)
}

def grouped (X I U : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32, U : *u32) {
  a = (tl.load(X)) - 1.0
  b = (tl.load(I)) - tl.load(I + 1)
  c = (tl.load(U)) - tl.load(U + 1)
  d = (tl.load(X + tl.arange(0, 4))) - a
  e = ((tl.load(X)) - 1.0) if b > 0 else 2.0
  tl.store(X + tl.arange(0, 4), d + e)
  tl.store(I, b)
  tl.store(U, c)
}

example (X I U : RegionName) : differences X I U = grouped X I U := rfl

/-- An unsigned load less an int32 value is a uint32 value, as `+` gives. -/
def unsignedLessSigned (U L : RegionName) (n : Int) : ComputeKernel :=
  triton (U : *u32, L : *i64, n : i32 := n) {
    v = tl.load(U) - n
    tl.store(L, v)
  }

example (U L : RegionName) (n : Int) : (unsignedLessSigned U L n).surfaceBody[1]? =
    some (.assign .nat [] "v" (.alg (Op.intFit { ty := .u32 } (Op.sub .int .nil
      (Op.load .nat (.region (Region.cast U) (.constNat 0)) .none).castNatToInt
      (Op.intToUnsigned 32 (.ref .int [] "n")).castNatToInt)).castIntToNat)) := rfl

/-! Signs side by side. -/

def signs (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  s = tl.load(X)
  k = tl.load(I)
  c = tl.load(I + tl.arange(0, 8)) > 0
  tl.store(X, --s)
  tl.store(X, +1.0)
  tl.store(I, ~-k)
  tl.store(I + 1, ~~k)
  tl.store(X + tl.arange(0, 8), 1.0, mask=~c)
}

def signsGrouped (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  s = tl.load(X)
  k = tl.load(I)
  c = tl.load(I + tl.arange(0, 8)) > 0
  tl.store(X, -(-s))
  tl.store(X, 1.0)
  tl.store(I, ~(-k))
  tl.store(I + 1, ~(~k))
  tl.store(X + tl.arange(0, 8), 1.0, mask=(~c))
}

example (X I : RegionName) : signs X I = signsGrouped X I := rfl

/-! Text that is no statement of a kernel. -/

/-- error: a tensor of Triton 3.7.1 has no unary `+` -/
#guard_msgs in
def plusTensor (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, +s)
}

/-- error: Triton 3.7.1 has no `try` statement -/
#guard_msgs in
def tried (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  try:
    tl.store(X, 1.0)
  except:
    pass
}

/-- error: a kernel has no `with` statement -/
#guard_msgs in
def withStatement (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  with X:
    tl.store(X, 1.0)
}

/-- error: Triton 3.7.1 has no `break` statement -/
#guard_msgs in
def broken (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(4):
    break
}

/-- error: Triton 3.7.1 has no `def` statement -/
#guard_msgs in
def defined (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  def f(x):
    return x
}

/-- error: Triton 3.7.1 has no `else` after a loop -/
#guard_msgs in
def loopElse (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(4):
    tl.store(X, 1.0)
  else:
    tl.store(X, 2.0)
}

/--
@ +3:16...16
error: this string is not closed on its line
-/
#guard_msgs (error, positions := true) in
def openString (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 1.0)
  assert X > 0, "text
  tl.store(X, 2.0)
}

/-- error: Triton 3.7.1 compares two values at a time; join the comparisons with `and` -/
#guard_msgs in
def chained (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, 0.0 < s < 1.0)
}

/-- error: Triton 3.7.1 assigns to no element of a tensor; write `tl.store(p, x)` -/
#guard_msgs in
def element (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X + tl.arange(0, 4))
  s[0] = 1.0
}

/-- error: a kernel returns no value -/
#guard_msgs in
def returned (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  return s
}

#guard_msgs in
def printed (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  print("s", s)
  tl.device_print(f"K = {K}", s)
  tl.store(X + K, s)
  return None
}

end VeriTile.Tests.PythonStatements
