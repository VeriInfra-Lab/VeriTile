import tests.lean.UndefinedValueRange
import VeriTile.Triton.DSL.CallSignature

/-! What a pointer points to is a property of the binding in force: a parameter,
a rebinding, a tuple assignment, an arm of an `if`, a value carried by a loop.
Each kernel here is accepted or rejected as by Triton 3.7.1, and each load has
the type that Triton gives it. -/

namespace VeriTile.Tests.PointerBindingTypes
open VeriTile VeriTile.Triton VeriTile.Tests.UndefinedLoadLanes VeriTile.Tests.UndefinedValueRange

/-! ## Assignments -/

def rebound (I J : RegionName) : ComputeKernel := triton (I : *i8, J : *i32) {
  m = tl.program_id(0) < 0
  a = tl.load(I, mask=m)
  I = J
  b = tl.load(I, mask=m)
  I += 1
  c = tl.load(I, mask=m)
  I = J - 1
  d = tl.load(I + 1, mask=m)
}

example : recorded (rebound "I" "J") = [.i8, .i32, .i32, .i32] := by rfl

def tuples (I J K : RegionName) : ComputeKernel := triton (I : *i8, J : *u16, K : *i64) {
  m = tl.program_id(0) < 0
  p, q = I + 1, J + 2
  a = tl.load(p, mask=m)
  b = tl.load(q, mask=m)
  p, q = q, p
  c = tl.load(p, mask=m)
  d = tl.load(q, mask=m)
  I, J, K = K, I, J
  e = tl.load(I, mask=m)
  f = tl.load(J, mask=m)
  g = tl.load(K, mask=m)
}

example : recorded (tuples "I" "J" "K") = [.i8, .u16, .u16, .i8, .i64, .i8, .u16] := by rfl

/-- `p.dtype.element_ty` names the type of the binding in force. -/
def elementTypes (I J : RegionName) : ComputeKernel := triton (I : *i8, J : *u32) {
  a = tl.program_id(0).to(I.dtype.element_ty)
  I = J
  b = tl.program_id(0).to(I.dtype.element_ty)
  p, q = J, I
  c = tl.full([], 7, p.dtype.element_ty)
  if I.dtype.element_ty == tl.uint32:
    d = 1
  else:
    d = I
}

def elementTypesWritten (I J : RegionName) : ComputeKernel := triton (I : *i8, J : *u32) {
  a = tl.program_id(0).to(tl.int8)
  I = J
  b = tl.program_id(0).to(tl.uint32)
  p, q = J, I
  c = tl.full([], 7, tl.uint32)
  d = 1
}

example : (elementTypes "I" "J").surfaceBody = (elementTypesWritten "I" "J").surfaceBody := by rfl

/-- The two types of a call signature. -/
def callTypes : CallSignature where
  pointers := [("A", .fp16), ("B", .bf16)]

/-- After the exchange a store through `A` converts to bfloat16, the type of the
pointer that `A` then is. -/
def exchanged (A B : RegionName) : ComputeKernel :=
  with_triton_call callTypes call_args [] in triton {
    A, B = B, A
    tl.store(A, 1.0)
    tl.store(B - 1, 2.0)
  }

/-- The storage type of each store. -/
def stored (k : ComputeKernel) : List TileDType := k.surfaceBody.filterMap fun
  | .store d _ _ _ _ => some d
  | _ => none

example (A B : RegionName) : stored (exchanged A B) = [.bf16, .fp16] := by rfl

/-- The test is of the pointer that `A` is there, not of the parameter. -/
def testedAfterRebinding (A B : RegionName) : ComputeKernel :=
  with_triton_call callTypes call_args [] in triton {
    A = B
    if A.dtype.element_ty == tl.bfloat16:
      x = 1
    else:
      x = A
  }

example (A B : RegionName) : (testedAfterRebinding A B).surfaceBody[1]? =
    some (.assign .int [] "x" (.alg (.constInt 1))) := by rfl

/-! ## The value that is loaded -/

theorem uint8_le (s : BlockState) (r : RegionName) (z : Int) :
    (unspecifiedInt (some .u8) (s.undef r z)).toNat ≤ 255 := by
  have := (unspecifiedInt_mem .u8 (s.undef r z)).2
  simp [IntType.hi] at this ⊢; omega

/-- Reads an undefined lane through a rebound parameter, as an int32. -/
def rebind (I J Y : RegionName) : ComputeKernel := triton (I : *i8, J : *i32, Y : *i32) {
  I = J
  x = tl.load(I, mask=tl.program_id(0) < 0).to(tl.int32)
  tl.store(Y, tl.where(x > 127, 1, 0))
}

theorem rebind_reads_int32 (s : BlockState) (h : s.undef "J" 0 = .fin 1000) :
    ∃ t, exec (rebind "I" "J" "Y").toAlgKernel s = some t ∧ t.readMemValue .int "Y" 0 = 1 := by
  have value : unspecifiedInt (some .i32) (.fin 1000) = 1000 := by
    simpa using unspecifiedInt_of_mem .i32 1000 (by simp [IntType.lo, IntType.hi])
  kernel_simp [rebind, h, value, Tile.ptrLanesValid, Tile.ptrAdd, ComparableDType.lt]

/-- A pointer that a constant chooses. Triton compiles one program for each value
of `F`, and the load has the type of the pointer in that program. -/
def branch (I J Y : RegionName) (F : Bool) : ComputeKernel := triton (I : *u32, J : *u8, Y : *i32) {
  if F:
    p = I
  else:
    p = J
  x = tl.load(p, mask=tl.program_id(0) < 0)
  tl.store(Y, tl.where(x > 255, 1, 0))
}

theorem branch_reads_uint32 (s : BlockState) (h : s.undef "I" 0 = .fin 1000) :
    ∃ t, exec (branch "I" "J" "Y" Bool.true).toAlgKernel s = some t ∧
      t.readMemValue .int "Y" 0 = 1 := by
  have value : unspecifiedInt (some .u32) (.fin 1000) = 1000 := by
    simpa using unspecifiedInt_of_mem .u32 1000 (by simp [IntType.lo, IntType.hi])
  kernel_simp [branch, h, value, Tile.ptrLanesValid, Tile.ptrAdd, ComparableDType.lt]

theorem branch_reads_uint8 (s : BlockState) :
    ∃ t, exec (branch "I" "J" "Y" Bool.false).toAlgKernel s = some t ∧
      t.readMemValue .int "Y" 0 = 0 := by
  have h := not_lt.mpr (uint8_le s "J" 0)
  kernel_simp [branch, h, Tile.ptrLanesValid, Tile.ptrAdd, ComparableDType.lt]

/-- The same choice written as an expression. -/
def chosen (I J Y : RegionName) (F : Bool) : ComputeKernel := triton (I : *u32, J : *u8, Y : *i32) {
  p = I if F else J
  x = tl.load(p, mask=tl.program_id(0) < 0)
  tl.store(Y, tl.where(x > 255, 1, 0))
}

theorem chosen_eq_branch (I J Y : RegionName) (F : Bool) (s : BlockState) :
    exec (chosen I J Y F).toAlgKernel s = exec (branch I J Y F).toAlgKernel s := by rfl

/-- Copies `I[1]`, an int8, through a pointer of a tuple assignment. -/
def copy (I J Y : RegionName) : ComputeKernel := triton (I : *i8, J : *i8, Y : *i32) {
  p, q = I + 1, J + 2
  x = tl.load(p)
  tl.store(Y, x)
}

theorem copy_keeps_value (s : BlockState) :
    ∃ t, exec (copy "I" "J" "Y").toAlgKernel s = some t ∧
      t.readMemValue .int "Y" 0 = s.readMemValue .int "I" 1 := by
  kernel_simp [copy, Tile.ptrLanesValid, Tile.ptrAdd]

/-! ## Where two bindings meet -/

/-- error: if: `p` is pointer<int8> on one path through this `if` and pointer<int32> on the other; Triton rejects that -/
#guard_msgs (error) in
def runtimeIf (I J : RegionName) (N : Int) : ComputeKernel :=
  triton (I : *i8, J : *i32, N : i32 := N) {
  if N > 0:
    p = I
  else:
    p = J
  x = tl.load(p)
}

/-- error: loop: `p` is pointer<uint8> before the loop and pointer<uint32> after its body; Triton rejects that in a `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal -/
#guard_msgs (error) in
def carried (I J : RegionName) (N : Int) : ComputeKernel :=
  triton (I : *u8, J : *u32, N : i32 := N) {
  p = I
  for i in range(N):
    x = tl.load(p)
    p = J
}

/-- The two pointers have one type: Triton accepts the kernel. -/
def sameType (I J : RegionName) (N : Int) : ComputeKernel :=
  triton (I : *i16, J : *i16, N : i32 := N) {
    if N > 0:
      p = I
    else:
      p = J + 1
    x = tl.load(p, mask=N > 1)
  }

example : recorded (sameType "I" "J" 3) = [.i16] := by rfl

end VeriTile.Tests.PointerBindingTypes
