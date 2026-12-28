import VeriTile.Triton.DSL.CallSignature

/-!
# Arguments of `print` and of assertions

Triton 3.7.1 evaluates the arguments of `print`, `tl.static_print`,
`tl.device_print`, `tl.device_assert` and `assert` like any other expression:
an unknown name is an error, and a load or an atomic among them runs. Only the
printing has no effect.
-/

open VeriTile.Triton

namespace VeriTile.Tests.PrintedArguments

/-! ### Memory calls among the arguments run -/

def printed (I : RegionName) : ComputeKernel := triton (I : *i32) {
  print("value", tl.load(I), tl.atomic_add(I + 1, 1))
  tl.store(I, 0)
}
def printedWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  __atomic_value_0 = tl.load(I)
  __atomic_value_1 = tl.atomic_add(I + 1, 1)
  print("value", __atomic_value_0, __atomic_value_1)
  tl.store(I, 0)
}
example (I : RegionName) : (printed I).surfaceBody = (printedWrittenOut I).surfaceBody := rfl

/-- A print of values does nothing. -/
def printedValue (I : RegionName) : ComputeKernel := triton (I : *i32) {
  v = tl.load(I)
  tl.device_print("value", v)
  tl.store(I, v)
}
example (I : RegionName) : (printedValue I).surfaceBody[1]? =
    some (.alg (.ifThen (.constBool «false») [])) := rfl

def printedStatically (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.static_print("value", tl.atomic_add(I, 1))
}
def printedStaticallyWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  __atomic_value_0 = tl.atomic_add(I, 1)
  tl.static_print("value", __atomic_value_0)
}
example (I : RegionName) :
    (printedStatically I).surfaceBody = (printedStaticallyWrittenOut I).surfaceBody := rfl

/-- `visit_Call` runs the mask, a keyword, before the condition. -/
def assertedWithMask (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.device_assert(tl.atomic_add(I, 1) > 0, "positive", mask=tl.load(I) > 3)
}
def assertedWithMaskWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  __atomic_value_0 = tl.load(I)
  __atomic_value_1 = tl.atomic_add(I, 1)
  tl.device_assert(__atomic_value_1 > 0, "positive", mask=__atomic_value_0 > 3)
}
example (I : RegionName) :
    (assertedWithMask I).surfaceBody = (assertedWithMaskWrittenOut I).surfaceBody := rfl

/-- `assert` is `tl.device_assert`. -/
def asserted (I : RegionName) : ComputeKernel := triton (I : *i32) {
  assert tl.atomic_add(I, 1) > 0, "positive"
}
def assertedWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  __atomic_value_0 = tl.atomic_add(I, 1)
  tl.device_assert(__atomic_value_0 > 0, "positive")
}
example (I : RegionName) : (asserted I).surfaceBody = (assertedWrittenOut I).surfaceBody := rfl

/-! ### Names -/

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownPrinted (I : RegionName) : ComputeKernel := triton (I : *i32) {
  print("value", missing)
}

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownDevicePrinted (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.device_print("value", missing)
}

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownStaticPrinted (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.static_print("value", missing)
}

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownAsserted (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.device_assert(missing > 0, "positive")
}

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownMask (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.device_assert(True, "positive", mask=missing)
}

/-- error: `missing` is not defined -/
#guard_msgs in
def unknownInFormat (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  tl.device_print(f"n = {missing}", n)
}

/-- A name in the text of an f-string beside a mask. -/
def formatted (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  v = tl.load(I)
  tl.device_assert(v > 0, f"n = {n}", mask=v > 3)
  tl.device_print(f"n = {n}", v, hex=True)
}

/-! ### Pasted bodies -/

def signature : CallSignature where
  pointers := [("I", .i32)]
  readPorts := ["I"]
  writePorts := ["I"]

def pasted (I : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  print("value", tl.load(I), tl.atomic_add(I + 1, 1))
}
def pastedWrittenOut (I : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  __atomic_value_0 = tl.load(I)
  __atomic_value_1 = tl.atomic_add(I + 1, 1)
  print("value", __atomic_value_0, __atomic_value_1)
}
example (I : RegionName) : (pasted I).surfaceBody = (pastedWrittenOut I).surfaceBody := rfl

end VeriTile.Tests.PrintedArguments
