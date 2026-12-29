import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-!
A pointer minus an unsigned value. Triton 3.7.1 computes `p - q` as
`p + (-q)`: `q` is negated in its own type, and an unsigned result of 8, 16 or
32 bits is widened to 64 bits with zeros. For `q` other than zero the address
is `p + (2^width - q)`, not `p - q`.
-/

namespace VeriTile.Tests.UnsignedPointerSubtraction

open VeriTile.Triton

/-- The negation of an unsigned value. -/
abbrev negated (ty : IntType) (q : Op .nat []) : Op .nat [] :=
  .castIntToNat (.intFit ty (.sub .int .nil (.constInt 0) (.castNatToInt q)))

abbrev p : Op .ptr [] := .ref .ptr [] "p"
abbrev q : Op .nat [] := .ref .nat [] "q"

/-- The value for each width: `p + (2^width - q)`, and `p` for `q = 0`. -/
theorem address (width : Nat) (R : RegionName) (o : Int) (n : Nat) (hn : n < 2 ^ width) (s : BlockState)
    (hp : s.regs .ptr [] "p" = some (Tile.scalar (R, o)))
    (hq : s.regs .nat [] "q" = some (Tile.scalar n)) :
    evalOp (.ptrAdd .nil p (negated ⟨Bool.false, width⟩ q)) s =
      some (Tile.scalar (R, o + if n = 0 then 0 else (2 ^ width - n : Int))) := by
  have hn' : (n : Int) < 2 ^ width := by exact_mod_cast hn
  have key : max (-(n : Int) % 2 ^ width) 0 = if n = 0 then 0 else (2 ^ width - n : Int) := by
    split
    · next h => subst h; simp
    · next h =>
        rw [← Int.add_emod_right, Int.emod_eq_of_lt (by omega) (by omega)]
        omega
  simp [evalOp, hp, hq, Tile.bop, Tile.ptrAdd, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]
  funext _
  rw [key]

/-- A pointer variable, in `-=` and in `-`. -/
def variable32 (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  q = M & 3
  p = I + 8
  p -= q
  r = p - q
}

example (I : RegionName) (M : Nat) : (variable32 I M).toAlgKernel.body.drop 3 =
    [ .assign .ptr [] "p" (.ptrAdd .nil p (negated .u32 q)),
      .assign .ptr [] "r" (.ptrAdd .nil p (negated .u32 q)) ] := rfl

/-- uint8 and uint16 values, negated in 8 and 16 bits. -/
def narrow (I E F : RegionName) : ComputeKernel := triton (I : *i32, E : *u8, F : *u16) {
  p = I + 8
  q = tl.load(E)
  a = p - q
  q = tl.load(F)
  b = p - q
}

example (I E F : RegionName) : (narrow I E F).toAlgKernel.body[2]? =
    some (.assign .ptr [] "a" (.ptrAdd .nil p (negated .u8 q))) := rfl
example (I E F : RegionName) : (narrow I E F).toAlgKernel.body[4]? =
    some (.assign .ptr [] "b" (.ptrAdd .nil p (negated .u16 q))) := rfl

/-- An offset written from a pointer argument, with constants on both sides,
in a load, a store, an atomic operation and a tile, is the sum. The DSL starts
the offset of `I - q` at zero. -/
def written (I E : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, E : *u8, M : u32 := M) {
  q = M & 3
  t = tl.load(E + tl.arange(0, 4))
  v = tl.load(I + 8 - q)
  tl.store(I - q + 8, v)
  tl.atomic_add(I + 8 - (M & 1), 1)
  tl.store(I + 8 - t, v)
  I -= q
  tl.store(I, v)
}

def writtenSum (I E : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, E : *u8, M : u32 := M) {
  q = M & 3
  t = tl.load(E + tl.arange(0, 4))
  v = tl.load(I + 8 + (-q))
  tl.store(I + 0 + (-q) + 8, v)
  tl.atomic_add(I + 8 + (-(M & 1)), 1)
  tl.store(I + 8 + (-t), v)
  I = I + 0 + (-q)
  tl.store(I, v)
}

example (M : Nat) : (written "I" "E" M).surfaceBody = (writtenSum "I" "E" M).surfaceBody := rfl

/-- The index of a loop with a uint32 bound is uint32. -/
def loop (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  for q in range(M & 3):
    tl.store(I + 8 - q, 1)
}

def loopSum (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  for q in range(M & 3):
    tl.store(I + 8 + (-q), 1)
}

example (M : Nat) : (loop "I" M).surfaceBody = (loopSum "I" M).surfaceBody := rfl

/-- The same through a call signature. -/
def callee : CallSignature where
  pointers := [("I", .i32), ("E", .u8)]

def pasted (I E : RegionName) : ComputeKernel := with_triton_signature callee in triton {
  q = tl.load(E)
  p = I + 8
  p -= q
  tl.store(p, tl.load(I + 8 - q))
}

def pastedSum (I E : RegionName) : ComputeKernel := with_triton_signature callee in triton {
  q = tl.load(E)
  p = I + 8
  p += -q
  tl.store(p, tl.load(I + 8 + (-q)))
}

example : (pasted "I" "E").surfaceBody = (pastedSum "I" "E").surfaceBody := rfl

/-- An int8 value is negated in 8 bits too: -128 is its own negation. -/
def int8 (I C : RegionName) : ComputeKernel := triton (I : *i32, C : *i8) {
  c = tl.load(C)
  tl.store(I + 130 - c, 1)
}

def int8Sum (I C : RegionName) : ComputeKernel := triton (I : *i32, C : *i8) {
  c = tl.load(C)
  tl.store(I + 130 + (-c), 1)
}

example : (int8 "I" "C").surfaceBody = (int8Sum "I" "C").surfaceBody := rfl

/-- A Python integer from 2^31 to 2^32 - 1 is a uint32 tensor: the address is
`p + 6`. The integers on both sides of that range are signed. -/
def number (I : RegionName) : ComputeKernel := triton (I : *i32) {
  p = I + 8
  a = p - 4294967290
  b = p - 2147483647
  c = p - 4294967296
}

example (I : RegionName) : (number I).toAlgKernel.body.drop 1 =
    [ .assign .ptr [] "a" (.ptrAdd .nil p (negated .u32 (.full [] (.constNat 4294967290)))),
      .assign .ptr [] "b" (.ptrSub .nil p (.constNat 2147483647)),
      .assign .ptr [] "c" (.ptrSub .nil p (.constNat 4294967296)) ] := rfl

/-- int32, int64 and uint64 offsets, a program index and a constexpr count give
the plain difference. A named count is int32, so one outside int32 gives no
standard launch. -/
def signed (I Q : RegionName) (n : Nat) (A : Int) : ComputeKernel := triton (I : *i32, Q : *u64, A : i32 := A) {
  p = I + 8
  q = tl.load(Q)
  a = p - q
  q = tl.program_id(0)
  b = p - q
  c = p - n
  d = p - A
}

example (I Q : RegionName) (n : Nat) (A : Int) :
    let body := (signed I Q n A).toAlgKernel.body
    body[3]? = some (.assign .ptr [] "a" (.ptrSub .nil p q)) ∧
    body[5]? = some (.assign .ptr [] "b" (.ptrSub .nil p q)) ∧
    body[6]? = some (.assign .ptr [] "c" (.ptrSub .nil p
      (.natFit ⟨.i32, FitKind.undefined⟩ (.constNat n)))) := ⟨rfl, rfl, rfl⟩

example (I Q : RegionName) (A : Int) : ¬ (signed I Q 3000000000 A).toAlgKernel.ConstantsFit := by
  intro h
  simp [signed, Kernel.ConstantsFit] at h


/-- `-=` of a pointer is the subtraction, also of a negative number. -/
def augmented (I : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (I : *i32) {
  p = I + 8
  p -= -5
  p -= (4294967290 if b else 3)
  p -= n
}

def augmentedWritten (I : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (I : *i32) {
  p = I + 8
  p = p - -5
  p = p - (4294967290 if b else 3)
  p = p - n
}

example (I : RegionName) (n : Nat) (b : Bool) :
    (augmented I n b).surfaceBody = (augmentedWritten I n b).surfaceBody := rfl

/-- Each value of a choice of written integers has its own type: 4294967290 is
uint32 and moves the pointer by 6, and 3 is int32. -/
def chosen (I : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32) {
  tl.store(I + 8 - (4294967290 if b else 3), 1)
}

def chosenBranches (I : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32) {
  if b:
    tl.store(I + 8 - 4294967290, 1)
  else:
    tl.store(I + 8 - 3, 1)
}

example (I : RegionName) (b : Bool) : (chosen I b).surfaceBody = (chosenBranches I b).surfaceBody := rfl

/-- The loop is written out, and its index is a written integer in each iteration. -/
def unrolled (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for s in tl.static_range(4294967290, 4294967292):
    tl.store(I + 8 - s, 1)
}

example (I : RegionName) :
    (unrolled I).surfaceBody[1]? = some (.store .int [] (.region (Region.cast I)
      (.add .nat .nil (.constNat 8) (negated .u32 (.full [] (.constNat 4294967290)))))
      (.alg (.intToSigned 32 (.castNatToInt (.constNat 1)))) .none) := rfl

/-- An int32 offset known at the launch is negated in 32 bits, where -2^31 has
no negation: such a lane has no value. -/
def leastOffset (I : RegionName) (A : Int) : ComputeKernel := triton (I : *i32, A : i32 := A) {
  v = tl.load(I + 8 - A)
}

def leastOffsetSum (I : RegionName) (A : Int) : ComputeKernel := triton (I : *i32, A : i32 := A) {
  v = tl.load(I + 8 + (-A))
}

example (I : RegionName) (A : Int) : (leastOffset I A).surfaceBody = (leastOffsetSum I A).surfaceBody := rfl

/-! Triton rejects these, and so does the DSL. -/

/-- error: Triton rejects `-` between uint32 and a pointer to int32: a pointer takes only `p + n`, `n + p` and `p - n` -/
#guard_msgs in
example (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  q = M & 3
  tl.store(q - I, 1)
}

/-- error: Triton rejects `-` between a pointer to int32 and fp32: the offset of a pointer must be an integer -/
#guard_msgs in
example (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  q = M & 3
  p = I + 8
  p -= q * 1.5
  tl.store(p, 1)
}

/-- error: Triton rejects `*` between a pointer to int32 and uint32: a pointer takes only `p + n`, `n + p` and `p - n` -/
#guard_msgs in
example (I : RegionName) (M : Nat) : ComputeKernel := triton (I : *i32, M : u32 := M) {
  q = M & 3
  p = I + 8
  p *= q
  tl.store(p, 1)
}

end VeriTile.Tests.UnsignedPointerSubtraction
