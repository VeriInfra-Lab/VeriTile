import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-!
The bounds of `range` where one is unsigned. Triton 3.7.1 gives the index the
promoted type of the bounds, casts each bound to it with the sign of that type
and compares the bits as signed numbers.
-/

namespace VeriTile.Tests.UnsignedRangeBounds

open VeriTile.Triton

/-- Beside int32 a uint8 bound of 200 is the int32 value -56. -/
def narrow (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(tl.load(E)):
    tl.store(I, i)
}

def narrowRead (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(tl.cast(tl.cast(tl.load(E), tl.int8), tl.int32)):
    tl.store(I, i)
}

example : (narrow "E" "I").surfaceBody = (narrowRead "E" "I").surfaceBody := rfl

/-- The same counting down, and as the start. -/
def narrowDown (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(tl.load(E), 2, -1):
    tl.store(I, i)
}

def narrowDownRead (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(tl.cast(tl.cast(tl.load(E), tl.int8), tl.int32), 2, -1):
    tl.store(I, i)
}

example : (narrowDown "E" "I").surfaceBody = (narrowDownRead "E" "I").surfaceBody := rfl

/-- A uint32 bound gives a uint32 index. A loop up from a number that Python
knows keeps the natural index; the stop is the signed reading of the bound, so
that nothing runs for one of 2^31 or more. -/
def natural (U I : RegionName) : ComputeKernel := triton (U : *u32, I : *i32) {
  u = tl.load(U)
  for i in range(0, u):
    tl.store(I, 1)
}

example : ((natural "U" "I").surfaceBody[1]? matches some (ComputeStmt.forRangeDyn "i" (.constNat 0) (.castIntToNat _) _ _)) := rfl

/-- Any other loop counts signed numbers, and the index has their bits. -/
def counted (U I : RegionName) : ComputeKernel := triton (U : *u32, I : *i32) {
  u = tl.load(U)
  for i in range(-3, u):
    tl.store(I, i)
}

def countedRead (U I : RegionName) : ComputeKernel := triton (U : *u32, I : *i32) {
  u = tl.load(U)
  for __range_i in range(-3, tl.cast(u, tl.int32)):
    i = tl.cast(__range_i, tl.uint32)
    tl.store(I, i)
}

example : (counted "U" "I").surfaceBody = (countedRead "U" "I").surfaceBody := rfl

/-- Beside uint64 an int32 bound of -3 is extended with zeros to 2^32 - 3. -/
def zeroExtended (Q I : RegionName) : ComputeKernel := triton (Q : *u64, I : *i32) {
  q = tl.load(Q)
  for i in range(q, -3, -1):
    tl.store(I, 1)
}

example : (zeroExtended "Q" "I").surfaceBody.length = 2 := rfl
example : (match (zeroExtended "Q" "I").surfaceBody[1]? with
    | some (ComputeStmt.forRangeInt _ _ stop _ _) => some stop
    | _ => none) = some (.sub .int .nil (.constInt 0) (.constInt 4294967293)) := rfl

/-- An unsigned step is a tensor: the loop counts up by its signed reading. -/
def step (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(0, 5, tl.load(E)):
    tl.store(I, i)
}

def stepRead (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(0, 5, tl.cast(tl.cast(tl.load(E), tl.int8), tl.int32)):
    tl.store(I, i)
}

example : (step "E" "I").surfaceBody = (stepRead "E" "I").surfaceBody := rfl

/-- An int8 step beside int32 bounds. -/
def signedStep (C I : RegionName) : ComputeKernel := triton (C : *i8, I : *i32) {
  for i in range(0, 5, tl.load(C)):
    tl.store(I, i)
}

/-- error: range: this step is not a positive number in the type that Triton gives the index, and the loop does not end -/
#guard_msgs (error) in
def negativeStep (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for i in range(0, 3, 3000000000):
    tl.store(I, i)
}

/--
error: range: with three tensors of 8 or 16 bits Triton gives the index that narrow type, which is not modeled; convert a bound with .to(tl.int32)
-/
#guard_msgs (error) in
def threeNarrow (E I : RegionName) : ComputeKernel := triton (E : *u8, I : *i32) {
  for i in range(tl.load(E), tl.load(E), tl.load(E)):
    tl.store(I, i)
}

/-- The pasted form reads the same loops. -/
def signature : CallSignature where
  pointers := [("E", .u8), ("I", .i32)]
  readPorts := ["E"]
  writePorts := ["I"]

def pasted (E I : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in range(tl.load(E)):
        tl.store(I, i)
  }

def pastedRead (E I : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in range(tl.cast(tl.cast(tl.load(E), tl.int8), tl.int32)):
        tl.store(I, i)
  }

example (E I : RegionName) : (pasted E I).surfaceBody = (pastedRead E I).surfaceBody := rfl

/-- A written number of 2^31 or more is a uint32 tensor, in both forms. -/
def largeNumber (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for i in range(3000000000):
    tl.store(I, 1)
}

def pastedLargeNumber (E I : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in range(3000000000):
        tl.store(I, 1)
  }

def stop? : ComputeStmt → Option (Op .nat [])
  | .forRangeDyn _ _ stop _ _ => some stop
  | _ => none

example : (largeNumber "I").surfaceBody[0]?.bind stop? = some (.castIntToNat (.sub .int .nil (.constInt 0) (.constInt 1294967296))) := rfl
example (E I : RegionName) : (pastedLargeNumber E I).surfaceBody[0]?.bind stop? =
    some (.castIntToNat (.sub .int .nil (.constInt 0) (.constInt 1294967296))) := rfl

/-- A signed constexpr beside uint64: a negative one is extended with zeros, so
the loop is not the one down to `k`. -/
def constexprSignature : CallSignature where
  pointers := [("Q", .u64), ("I", .i32)]
  constexpr := ["k"]
  readPorts := ["Q"]
  writePorts := ["I"]

def constexprStop (Q I : RegionName) (k : Int) : ComputeKernel :=
  with_triton_call constexprSignature call_args [] in triton {
    q = tl.load(Q)
    for i in range(q, k):
        tl.store(I, 1)
  }

def constexprStopRead (Q I : RegionName) (k : Int) : ComputeKernel :=
  with_triton_call constexprSignature call_args [] in triton {
    q = tl.load(Q)
    for i in range(q, tl.cast(tl.cast(k, tl.uint32), tl.uint64)):
        tl.store(I, 1)
  }

end VeriTile.Tests.UnsignedRangeBounds
