import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-!
Triton 3.7.1 rejects a loop-carried variable whose dtype or shape changes in
the body of a `range` loop. The DSL rejects the same programs: its registers
are typed, so the next iteration would read the register of the old type.
-/

namespace VeriTile.Tests.LoopCarriedVariableTypes

open VeriTile.Triton

/-- error: Triton rejects the change of `a` in this loop: it is fp16 before the loop and becomes fp32 -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton (O : *fp32, H : *fp16, X : *fp32) {
  a = tl.load(H)
  for j in range(1, 4):
    a = a + tl.load(X)
  tl.store(O, a)
}

/--
error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal of at most 64. Give it one type before the loop
-/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  offs = tl.arange(0, 4)
  a = tl.load(X)
  for j in range(1, 4):
    a = a + tl.load(X + offs)
  tl.store(O + offs, a)
}

/-- One type throughout; a variable first assigned in the body is local. An
intermediate binding of another type is allowed: only the binding that leaves
the body is carried. -/
def carried (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  for j in range(1, 4):
    b = tl.load(X)
    a = a + b
  tl.store(O, a)
}

/-! ### Floating precision

fp32 and fp64 values share the `.real` register; their precision is part of
the Triton type. Triton 3.7.1 rejects `a = a.to(tl.float64)` on an fp32 `a`
in a `range` or `while` body (`Loop-carried variable a has initial type fp32
but is re-assigned to fp64 in loop!`) and accepts a conversion that returns
to fp32 before the end of the body. -/

/-- error: Triton rejects the change of `a` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  for j in range(1, 4):
    a = a.to(tl.float64)
  tl.store(O, a + 1.0)
}

/-- error: Triton rejects the change of `a` in this loop: it is fp64 before the loop and becomes fp32 -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X).to(tl.float64)
  for j in range(1, 4):
    a = a.to(tl.float32)
  tl.store(O, a)
}

def whileSignature : CallSignature :=
  {pointers := [("O", .fp32), ("X", .fp32)], scalars := [("N", .i64)]}

/-- error: Triton rejects the change of `a` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs (error) in
example : ComputeKernel :=
  with_triton_signature whileSignature in triton {
    N = tl.cast(N, tl.uint64)
    i = tl.full((), 0, tl.uint64)
    a = tl.load(X)
    while i < N:
      a = a.to(tl.float64)
      i += 1
    tl.store(O, a)
  }

/-- A conversion to fp64 and back, and an fp64 temporary, carry fp32. -/
def temporaries (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  for j in range(1, 4):
    a = a.to(tl.float64)
    a = a.to(tl.float32)
    t = a.to(tl.float64)
    a = (t * 2.0).to(tl.float32)
  tl.store(O, a)
}

example (O X : RegionName) : ∃ body, (temporaries O X).surfaceBody[1]? = some (.forRangeDyn "j" (.constNat 1) (.constNat 4) (.constNat 1) body) :=
  ⟨_, rfl⟩

/-- An fp64 accumulator filled with `tl.full(..., dtype=tl.float64)` carries
fp64 values: Triton accepts the loop. -/
def fp64Accumulator (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  offs = tl.arange(0, 4)
  acc = tl.full([4], 0.0, dtype=tl.float64)
  for j in range(1, 4):
    v = tl.load(X + offs).to(tl.float64)
    acc = acc + v
  tl.store(O, tl.sum(acc, axis=0).to(tl.float32))
}

example (O X : RegionName) : ∃ body, (fp64Accumulator O X).surfaceBody[2]? =
    some (.forRangeDyn "j" (.constNat 1) (.constNat 4) (.constNat 1) body) := ⟨_, rfl⟩

/-! Signed integers. Triton 3.7.1 gives two integers the wider type and a
Python integer the type of the tensor beside it. An accumulator keeps its type
under arithmetic with itself, a literal or a narrower value; a wider value
changes it. -/

def int32Self (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + acc
  tl.store(O + o, acc)
}

def int32Literal (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc * 2 + 1
  tl.store(O + o, acc)
}

def int8Self (A B O : RegionName) : ComputeKernel := triton (A : *i8, B : *i32, O : *i8) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + acc
  tl.store(O + o, acc)
}

def int64Narrower (A B O : RegionName) : ComputeKernel :=
    triton (A : *i64, B : *i32, O : *i64) {
      o = tl.arange(0, 8)
      acc = tl.load(A + o)
      for i in range(4):
        acc = acc + tl.load(B + o)
      tl.store(O + o, acc)
    }

def int32CastBack (A B O : RegionName) : ComputeKernel :=
    triton (A : *i32, B : *i64, O : *i32) {
      o = tl.arange(0, 8)
      acc = tl.load(A + o)
      for i in range(4):
        acc = (acc + tl.load(B + o)).to(tl.int32)
      tl.store(O + o, acc)
    }

/-- error: Triton rejects the change of `acc` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i64) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + tl.load(B + o)
  tl.store(O + o, acc)
}

/-- error: Triton rejects the change of `acc` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i64) {
  o = tl.arange(0, 8)
  acc = tl.zeros([8], dtype=tl.int32)
  for i in range(4):
    acc = acc + tl.load(B + o)
  tl.store(O + o, acc)
}

/-- error: Triton rejects the change of `acc` in this loop: it is int8 before the loop and becomes int32 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i8, B : *i32, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + tl.load(B + o)
  tl.store(O + o, acc)
}

/-- error: Triton rejects the change of `acc` in this loop: it is int8 before the loop and becomes int32 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i8, B : *i32, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + i
  tl.store(O + o, acc)
}

/-! The index of a `range` loop has the promoted type of its bounds: int64
when a bound is int64, int32 otherwise. -/

def int32Index (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i32, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  n = tl.load(B)
  for i in range(n):
    acc = acc + i
  tl.store(O + o, acc)
}

def int64IndexIntoInt64 (A B O : RegionName) : ComputeKernel :=
    triton (A : *i64, B : *i64, O : *i64) {
      o = tl.arange(0, 8)
      acc = tl.load(A + o)
      n = tl.load(B)
      for i in range(n):
        acc = acc + i
      tl.store(O + o, acc)
    }

/-- error: Triton rejects the change of `acc` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i64) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  n = tl.load(B)
  for i in range(n):
    acc = acc + i
  tl.store(O + o, acc)
}

/-- error: Triton rejects the change of `acc` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
example (A B O : RegionName) : ComputeKernel := triton (A : *i32, B : *i64, O : *i64) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  n = tl.load(B)
  for i in range(1, n):
    acc = acc + i
  tl.store(O + o, acc)
}

/-! `tl.arange` is int32: an int32 or int64 accumulator keeps its type beside
it, an int8 accumulator becomes int32. -/

def int32PlusArange (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + o
  tl.store(O + o, acc)
}

/-- error: Triton rejects the change of `acc` in this loop: it is int8 before the loop and becomes int32 -/
#guard_msgs (error) in
example (A O : RegionName) : ComputeKernel := triton (A : *i8, O : *i32) {
  o = tl.arange(0, 8)
  acc = tl.load(A + o)
  for i in range(4):
    acc = acc + o
  tl.store(O + o, acc)
}

/-! With three int8 bounds Triton gives the index the type int8. A bound that
is a Python integer, the omitted step included, makes it int32. -/

def twoNarrowBounds (Z O : RegionName) : ComputeKernel := triton (Z : *i8, O : *i32) {
  a = tl.load(Z)
  b = tl.load(Z + 1)
  acc = tl.program_id(0)
  for i in range(a, b):
    acc = acc + i
  tl.store(O, acc)
}

/-- error: range: with three tensors of 8 or 16 bits Triton gives the index that narrow type, which is not modeled; convert a bound with .to(tl.int32) -/
#guard_msgs (error) in
example (Z O : RegionName) : ComputeKernel := triton (Z : *i8, O : *i32) {
  a = tl.load(Z)
  b = tl.load(Z + 1)
  c = tl.load(Z + 2)
  acc = tl.program_id(0)
  for i in range(a, b, c):
    acc = acc + i
  tl.store(O, acc)
}

/-! ### Arguments and literals

An argument has the type its header declares, and a variable assigned an
integer literal is an int32 tensor. Checked on Triton 3.7.1. -/

/-- The counter is uint32: the comparison and the wrap are unsigned. -/
def unsignedArgument (U : RegionName) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, NU : u32 := NU) {
  i = NU
  while i > 2:
      i -= 5
  tl.store(U, i)
}
example (U : RegionName) (NU : Nat) : ∃ condition value,
    (unsignedArgument U NU).surfaceBody[2]? =
      some (.whileLoop condition [.assign .nat [] "i" (.alg value)]) := ⟨_, _, rfl⟩

def unsignedKept (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  x = NU
  i = N
  while i > 0:
      x = x + i
      i -= 1
  tl.store(U, x)
  j = NU
  while j < N:
      j += 1
  tl.store(U, j)
}

def wideKept (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  x = tl.load(L)
  i = N
  while i > 0:
      x = NL
      i -= 1
  tl.store(L, x)
}

/-- error: Triton rejects the change of `x` in this loop: it is uint32 before the loop and becomes int32 -/
#guard_msgs (error) in
def unsignedBecomesSigned (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  x = NU
  i = N
  while i > 0:
      x = i
      i -= 1
  tl.store(U, x)
}

/-- error: Triton rejects the change of `i` in this loop: it is int32 before the loop and becomes uint32 -/
#guard_msgs (error) in
def signedBecomesUnsigned (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  x = NU
  i = N
  while i > 0:
      i = i - x
  tl.store(I, i)
}

/-- error: Triton rejects the change of `x` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
def literalWidens (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  i = N
  u = tl.load(L)
  x = 0
  while i > 0:
      x = x + u
      i = i // 2
  tl.store(L, x)
}

/-- error: Triton rejects the change of `x` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
def literalWidensInRange (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  u = tl.load(L)
  x = 0
  for q in range(0, 9):
      x = x + u
  tl.store(L, x)
}

/-- error: Triton rejects the change of `i` in this loop: it is int32 before the loop and becomes int64 -/
#guard_msgs (error) in
def counterWidens (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  i = 0
  while i < NL:
      i += NL
  tl.store(L, i)
}

/-- error: Triton rejects the change of `x` in this loop: it is int64 before the loop and becomes int32 -/
#guard_msgs (error) in
def wideTakesLiteral (U I L : RegionName) (N : Int) (NU : Nat) : ComputeKernel :=
  triton (U : *u32, I : *i32, L : *i64, NU : u32 := NU, N : i32 := N, NL : i64 := N) {
  x = tl.load(L)
  for q in range(4):
      x = 3
  tl.store(L, x)
}

/-! ### The index of the loop

Triton 3.7.1 binds the index anew in each iteration and does not carry it, so the
body may give it any type. A loop inside carries it like any other variable: it is
in the register of a signed number before that loop if the body of that loop leaves
a signed number in it. -/

/-- The inner loop carries `x` and `z`, both as signed numbers, so that each of its
iterations reads what the one before left. -/
example (I L : RegionName) (a : Int) : ∃ first store convert last t u,
    (triton (I : *i32, L : *i64, A : i32 := a) {
      z = A
      for x in range(3):
          tl.store(I + 2, z)
          for j in range(A):
              z, x = x, z
      tl.store(L + 7, z)
    } : ComputeKernel).surfaceBody =
      [first, .assign .int [] "z" (.alg (.ref .int [] "A")),
        .forRangeDyn "x" (.constNat 0) (.constNat 3) (.constNat 1)
          [store, .assign .int [] "x" (.alg convert),
            .forRangeInt "j" (.constInt 0) (.ref .int [] "A") (.constNat 1)
              [.assign .int [] t (.alg (.ref .int [] "x")), .assign .int [] u (.alg (.ref .int [] "z")),
                .assign .int [] "z" (.alg (.ref .int [] t)), .assign .int [] "x" (.alg (.ref .int [] u))]],
        last] :=
  ⟨_, _, _, _, _, _, rfl⟩

example (L : RegionName) :
    (triton (L : *i64) {
      for x in range(3):
          for j in range(2):
              x = x - 5
          tl.store(L, x)
    } : ComputeKernel).surfaceBody =
    (triton (L : *i64) {
      for x in range(3):
          x = tl.cast(x, tl.int32)
          for j in range(2):
              x = x - 5
          tl.store(L, x)
    } : ComputeKernel).surfaceBody := rfl

/-- The same for a `while` loop inside. -/
example (L : RegionName) :
    (triton (L : *i64) {
      for x in range(3):
          c = 0
          while c < 3:
              x = x - 5
              c += 1
          tl.store(L, x)
    } : ComputeKernel).surfaceBody =
    (triton (L : *i64) {
      for x in range(3):
          c = 0
          x = tl.cast(x, tl.int32)
          while c < 3:
              x = x - 5
              c += 1
          tl.store(L, x)
    } : ComputeKernel).surfaceBody := rfl

/-- The same for a `tl.static_range` loop with a named count. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for x in range(3):
          for j in tl.static_range(n):
              x = x - 5
          tl.store(L, x)
    } : ComputeKernel).surfaceBody =
    (triton (L : *i64) {
      for x in range(3):
          x = tl.cast(x, tl.int32)
          for j in tl.static_range(n):
              x = x - 5
          tl.store(L, x)
    } : ComputeKernel).surfaceBody := rfl

/-- Of two loops over one name, the innermost loop carries the index of the inner one. -/
example (L : RegionName) :
    (triton (L : *i64) {
      for x in range(3):
          for x in range(2):
              for j in range(2):
                  x = x - 5
              tl.store(L, x)
    } : ComputeKernel).surfaceBody =
    (triton (L : *i64) {
      for x in range(3):
          for x in range(2):
              x = tl.cast(x, tl.int32)
              for j in range(2):
                  x = x - 5
              tl.store(L, x)
    } : ComputeKernel).surfaceBody := rfl

/-- The loop itself starts each iteration with its own number. -/
example (L : RegionName) : ∃ value store,
    (triton (L : *i64) {
      for x in range(3):
          x = x - 5
          tl.store(L, x)
    } : ComputeKernel).surfaceBody =
      [.forRangeDyn "x" (.constNat 0) (.constNat 3) (.constNat 1) [.assign .int [] "x" (.alg value), store]] :=
  ⟨_, _, rfl⟩

/-- The body may give the index another type. -/
example (X L W : RegionName) (n : Nat) (b : Bool) : ComputeKernel :=
  triton (X : *fp32, L : *i64, W : *i64) {
    for x in range(3):
        x = 1.5
        for j in range(2):
            x = x * 2.0
        tl.store(X, x)
    for y in range(4, 0, -1):
        y = L + y
        tl.store(y, 7)
    for q in tl.static_range(n):
        q = tl.load(W)
        q = q - 1
        tl.store(L, q)
    for v in range(3):
        if b:
            v = v * 0.5
        tl.store(X, v)
}

/-- error: Triton rejects the change of `x` in this loop: it is int32 before the loop and becomes fp32 -/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for x in range(3):
      for j in range(2):
          x = 1.5
      tl.store(X, x)
}

/-- An `if` that assigns the index, in a loop inside a `tl.static_range` loop over the same name. -/
example (L : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  z = A - 1
  for x in tl.static_range(1, 4):
      for x in range(2):
          if b:
              x = z
          tl.store(L, x)
}

end VeriTile.Tests.LoopCarriedVariableTypes
