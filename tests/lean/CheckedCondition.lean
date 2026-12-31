import VeriTile.Triton
import VeriTile.Triton.Float.Rounded.KernelRun
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions

/-! The condition of a kernel that Triton rejects for some values of its constexprs is the answer
of `Checked.check` for these constants, proved equal to a short formula (`DSL/Typing/Condition.lean`).
Where `check` has no answer, the condition comes from the typing walk and is marked. -/

set_option linter.unusedVariables false

namespace VeriTile.Tests.CheckedCondition
open VeriTile.Triton

/-- The first statement of a kernel with a condition from `check`. -/
abbrev requiresThat (P : Prop) [Decidable P] : ComputeStmt :=
  .ifThen (.lt .nat .nil (.natRequire (.constBool (decide P)) (.constNat 1)) (.constNat 0)) []

/-- The first statement of a kernel has a condition that `check` does not answer. -/
def isMarked (reason : String) (k : ComputeKernel) : Prop :=
  ∃ s, k.surfaceBody.head? = some (conditionNotFromCheck reason s)

/-- The condition with which a kernel begins, for given constants. -/
def firstCondition (k : ComputeKernel) : Option Bool := match k.surfaceBody.head? with
  | some (.ifThen (.lt _ _ (.natRequire (.constBool b) _) _) _) => some b
  | _ => none

/-! ## Where the kernel stands -/

/-- The proof that the formula is `check` is a theorem of its own, and no axiom is new. -/
def named (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 5:
      tl.static_assert(False)
  tl.store(L, 1)
}

/-- info: 'VeriTile.Tests.CheckedCondition.named' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms named

/-- Here a constexpr is an expression of the bound variables. -/
example (L : RegionName) (n : Nat) :
    (let m := n + 1
     triton (L : *i64) {
       if m > 2:
           tl.static_assert(False)
       tl.store(L, m)
     } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 2)) := rfl

/-- The same kernel twice, for a bound variable and for a number. -/
def twice (L : RegionName) (n : Nat) : ComputeKernel × ComputeKernel :=
  let k (m : Nat) : ComputeKernel := triton (L : *i64) {
    if m > 2:
        tl.static_assert(False)
    tl.store(L, 1)
  }
  (k n, k 3)

example (L : RegionName) (n : Nat) :
    (twice L n).1.surfaceBody.head? = some (requiresThat (n < 3)) ∧
      (twice L n).2.surfaceBody.head? = some (requiresThat (3 < 3)) := ⟨rfl, rfl⟩

/-- A kernel inside a proof, where the constant is a goal variable with an assumption. -/
example (L : RegionName) (n : Nat) (h : n < 3) : ∃ k : ComputeKernel,
    k.surfaceBody.head? = some (requiresThat (n < 3)) := by
  refine ⟨triton (L : *i64) {
    if n > 2:
        tl.static_assert(False)
    tl.store(L, n)
  }, ?_⟩
  rfl

section Variables
universe u
variable {α : Type u} (f : α → Nat)

/-- The other names of the context, also those of a section, are not in the condition. -/
def inSection (L : RegionName) (a : α) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 2:
      tl.static_assert(False)
  tl.store(L, n)
}

example (L : RegionName) (a : α) (n : Nat) :
    (inSection L a n).surfaceBody.head? = some (requiresThat (n < 3)) := rfl
end Variables

/-- One text in two declarations. The second one takes the first proof. -/
def again (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 5:
      tl.static_assert(False)
  tl.store(L, 1)
}

example (L : RegionName) (n : Nat) : named L n = again L n := rfl

/-! ## The formula -/

/-- `i` is `n - 1` after the loop, which needs an iteration. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for i in tl.static_range(n):
          tl.store(L, 1)
      tl.static_assert(i < 7)
      tl.store(L, i)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (0 < n ∧ n ≤ 7)) := rfl

/-- The first loop leaves an `int` in `i` and the second one a tensor. -/
example (L : RegionName) (n : Nat) (a : Int) :
    (triton (L : *i64, A : i32 := a) {
      for i in tl.static_range(n):
          tl.store(L, 1)
      if A > 0:
          for i in range(2):
              tl.store(L, 2)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n = 0)) := rfl

example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for i in tl.static_range(n):
          tl.store(L, 1)
      for j in range(2):
          for i in range(2):
              tl.store(L, 2)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n = 0)) := rfl

/-- A tensor is no tuple of two. -/
example (I L : RegionName) (b : Bool) :
    (triton (I : *i32, L : *i64) {
      x = tl.load(I)
      if b:
          y, z = x
      y, z = (x, 1)
      tl.store(L, y)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (b = Bool.false)) := rfl

/-- `x[1]` is no index of a tensor in Triton. -/
example (I L : RegionName) (n : Nat) :
    (triton (I : *i32, L : *i64) {
      x = tl.load(I + tl.arange(0, 4))
      if n > 2:
          y = x[1]
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 3)) := rfl

/-- The arm is not in the kernel, since every value that comes to it fails. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      if n > 2:
          x = undefined
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody =
      [requiresThat (n < 3), .store .int [] (.region (Region.cast L) (.constNat 0))
        (.alg (.castNatToInt (.constNat 1))) .none] := rfl

/-- The formula has the types that Triton gives each value of `n` and also those of the lowered kernel.
It is not the shortest one. A number that is assigned becomes a tensor, so it has to fit 64 bits. -/
def manyTypes (I U L : RegionName) (n m : Nat) (k : Int) : ComputeKernel :=
  triton (I : *i32, U : *u32, L : *i64) {
    i = tl.load(I + 5)
    u = tl.load(U + 5)
    l = tl.load(L + 5)
    if m > 1:
        f = n if n > 2 else l
        for j1 in range(2):
            f += i
            f = l if k > 0 else u
    else:
        f = 3000000000 if k > 0 else u
        f = (l - (l - tl.full((), 7, f.dtype)))
    v0 = n if n > 2 else l
    v0 = u if n == 3 else i
    tl.store(L + 10, v0)
  }

theorem manyTypes_condition (I U L : RegionName) (n m : Nat) (k : Int) :
    ∃ (P : Prop) (_ : Decidable P), (manyTypes I U L n m k).surfaceBody.head? = some (requiresThat P) ∧
      (P ↔ (m < 2 ∨ n < 3 ∧ 1 ≤ k) ∧ n < 2 ^ 64) := ⟨_, _, rfl, by omega⟩

/-- The dtype of a name is that of its value: `q` is a pointer to fp32, and the type of a pointer is that of no number. -/
example (X L : RegionName) (n : Nat) :
    (triton (X : *fp32, L : *i64) {
      q = X + 4
      if q.dtype.element_ty == tl.float32 and q.dtype != tl.float32:
          if n > 3:
              tl.static_assert(False)
      if q.dtype.element_ty != tl.float32:
          if n > 1:
              tl.static_assert(False)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 4)) := rfl

/-- A string constexpr beside an index of the same name. -/
example (L : RegionName) (s : String) (n : Nat) :
    (triton (L : *i64) {
      if n == 0:
          for x in range(2):
              for s in tl.static_range(2):
                  z = 2 * n
              tl.store(L + 1, x)
      if n > 3:
          tl.store(L, 1.5 & 1)
      tl.store(L + 2, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 4)) := rfl

/-- A block size is a power of two up to 1048576. -/
example (L : RegionName) (n k : Nat) :
    (triton (L : *i64) {
      if k > 5:
          tl.static_assert(False)
      x = tl.arange(0, n)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (k < 6 ∧ n.isPowerOfTwo ∧ n ≤ 1048576)) := rfl

example (L : RegionName) (n k : Nat) :
    (triton (L : *i64) {
      if k > 5:
          tl.static_assert(False)
      x = tl.arange(0, n // 2)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (k < 6 ∧ 2 ≤ n ∧ (n / 2).isPowerOfTwo ∧ n ≤ 2097153)) := rfl

/-- The first iteration and the later ones of a loop need the same, which the formula says once. -/
example (L : RegionName) (n m R : Nat) (b : Bool) :
    (triton (L : *i64) {
      z = m
      for p in tl.static_range(n):
          for q in tl.static_range(m):
              for w in tl.static_range(n):
                  for v in tl.static_range(m):
                      z = R
      tl.store(L, z)
      if b:
          tl.static_assert(False)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat
      (m ≤ 18446744073709551615 ∧ (0 < n → 0 < m → 0 < n → 0 < m → R ≤ 18446744073709551615) ∧ b = Bool.false)) := rfl

/-- A division by a number of the text needs no answer from Triton, and `max` and `%` are no other numbers. -/
example (L : RegionName) (n m : Nat) :
    (triton (L : *i64) {
      for q in tl.static_range(n // 2):
          pass
      for q in tl.static_range(n % 4):
          pass
      for q in tl.static_range(tl.cdiv(n, 4)):
          pass
      for q in tl.static_range(max(n, m)):
          pass
      if n > 5:
          tl.static_assert(False)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (n < 6)) := rfl

/-- A field of a structure is a constant. -/
structure Sizes where
  wide : Bool
  rows : Nat

example (L : RegionName) (c : Sizes) (n : Nat) :
    (triton (L : *i64) {
      if c.wide:
          if c.rows > n:
              tl.static_assert(False)
      tl.store(L, 1)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (c.wide = Bool.false ∨ c.rows ≤ n)) := rfl

/-- Several elaborators try a kernel with a call signature. The proof is in the term or a theorem, and no axiom is new. -/
def withCall (Y : RegionName) (dtype : FloatDType) : ComputeKernel :=
  with_triton_signature ({ floatingPointers := [("Y", dtype)] } : CallSignature) in triton {
    x = tl.load(Y) * 1.5 + 0.1
    tl.store(Y, x)
  }

example (Y : RegionName) (dtype : FloatDType) :
    (withCall Y dtype).surfaceBody.head? = some (requiresThat (dtype ∈ [FloatDType.real, .fp32, .fp16, .bf16])) := rfl

/-- info: 'VeriTile.Tests.CheckedCondition.withCall' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms withCall

/-! ## No short formula -/

/-- For this loop there is no formula, so the condition is `check` itself. -/
def noFormula (X L : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (X : *fp32, L : *i64) {
  for q in tl.static_range(n):
      if q == 5:
          x = tl.load(X)
  if b:
      tl.store(L, 1.5 & 1)
  tl.store(L + 9, 1)
}

#guard firstCondition (noFormula "X" "L" 7 Bool.false) == some Bool.true
#guard firstCondition (noFormula "X" "L" 7 Bool.true) == some Bool.false

/-! ## Constants of the reals -/

/-- error: failed to compile definition, consider marking it as 'noncomputable' because it depends on 'Real.decidableLE', which is 'noncomputable' -/
#guard_msgs in
def comparesReal (L : RegionName) (r : ℝ) : ComputeKernel := triton (L : *i64) {
  if r > 0.5:
      tl.store(L, 1.5 & 1)
}

noncomputable example (L : RegionName) (r : ℝ) : ComputeKernel := triton (L : *i64) {
  if r > 0.5:
      tl.store(L, 1.5 & 1)
}

/-! ## dtype parameters -/

/-- The floats that Triton cuts to 8 bits are rounded to fp32 first. -/
def samples : List Float :=
  let near := [1.0, 1.5, 0.1, 448.0, 449.0, 57344.0, 0.0009765625, 0.001953125, 0.0000152587890625, 3.0e-5, 1.0e-45, 7.0e-46, 1.0e-300, 3.4e38, 3.5e38, 1.0e300]
  let steps : List UInt64 := [0, 1, 0x0fffffff, 0x10000000, 0x10000001, 0x20000000, 0x30000000]
  near.flatMap fun x => steps.flatMap fun d => [.ofBits (x.toBits + d), .ofBits (x.toBits - d), - .ofBits (x.toBits + d)]

#guard samples.all fun x => [Bool.true, Bool.false].all fun e5 =>
  let c := DSL.Condition.inFp8 e5 (.float x.toBits)
  DSL.Checked.answered c &&
    DSL.Checked.literalAnswer (DSL.Checked.asked c) == some (DSL.Types.writeConstant.inFp8 e5 x)

/-- The numbers of fp8e4nv and fp8e5 for which Triton compiles `tl.full([2], x, dtype=…)`. -/
example : ([448, 256, 240, 224, 1/64, 1/512, 7/512, 9/8].all (· ∈ DSL.Checked.fp8Numbers Bool.false) &&
    [480, 464, 1/1024, 3/1024, 17/16].all (· ∉ DSL.Checked.fp8Numbers Bool.false) &&
    [57344, 49152, 1/16384, 1/65536, 3/65536, 5/4].all (· ∈ DSL.Checked.fp8Numbers Bool.true) &&
    [65536, 1/131072, 9/8].all (· ∉ DSL.Checked.fp8Numbers Bool.true)) = Bool.true := by decide +kernel

/-- `1.1` is no number of an 8-bit float type. -/
example (X : RegionName) (dtype : FloatDType) :
    (triton (X : *DTYPE) {
      tl.store(X + tl.arange(0, 2), tl.full([2], 1.1, dtype=X.dtype.element_ty))
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (dtype ∈ [FloatDType.real, .fp32, .fp16, .bf16])) := rfl

/-- `448.00001` becomes 448 in fp32, the largest number of fp8e4nv. fp8e5 has it too. The dtypes of two pointers
decide each by itself. -/
example (X Y : RegionName) (dtype out_dtype : FloatDType) :
    (triton (X : *DTYPE, Y : *OUT_DTYPE) {
      tl.store(X + tl.arange(0, 2), tl.full([2], 448.00001, dtype=X.dtype.element_ty))
      tl.store(Y, tl.load(Y) + 1.0)
    } : ComputeKernel).surfaceBody.head? = some (requiresThat (out_dtype ∈ [FloatDType.real, .fp32, .fp16, .bf16])) := rfl

def dtypes (a b c d : FloatDType) : CallSignature where
  pointers := [("Z", .fp32)]
  floatingPointers := [("A", a), ("B", b), ("C", c), ("D", d)]

/-- A chain of casts has a case for each choice of the dtypes. The condition is `check` itself then. -/
def chain (Z A B C D : RegionName) (a b c d : FloatDType) : ComputeKernel := with_triton_signature (dtypes a b c d) in triton {
  x = tl.load(Z)
  x = x.to(A.dtype.element_ty)
  x = x.to(B.dtype.element_ty)
  x = x.to(C.dtype.element_ty)
  x = x.to(D.dtype.element_ty)
  tl.store(Z, x.to(tl.float32))
}

example (Z A B C D : RegionName) (a b c d : FloatDType) :
    ∃ k v, ∃ _ : Decidable (DSL.Checked.Accepts (R := ℚ) k v ∧ DSL.Checked.Lowers k v),
      (chain Z A B C D a b c d).surfaceBody.head? = some (requiresThat (DSL.Checked.Accepts k v ∧ DSL.Checked.Lowers k v)) :=
  ⟨_, _, _, rfl⟩

/-! ## Marked conditions -/

/-- `check` computes no double, so it has no answer for `n * 0.5`. -/
def computedFloat (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n * 0.5 > 1.5:
      tl.static_assert(False)
  tl.store(L, 1)
}

example (L : RegionName) (n : Nat) :
    isMarked "the check does not compute this constant" (computedFloat L n) := ⟨_, rfl⟩

def zeroOrTwo (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + 8, 1 / (0.0 if b else 2))
}

example (X : RegionName) (b : Bool) :
    isMarked "the check does not compute this constant" (zeroOrTwo X b) := ⟨_, rfl⟩

/-- The loops have no formula, and `check` meets a double that it does not compute. Its answer would be no for all
constants, and Triton compiles this kernel for `n = m = 2`. -/
def floatInLoops (X L : RegionName) (n m : Nat) : ComputeKernel := triton (X : *fp32, L : *i64) {
  tl.store(X + 3, m * 0.5)
  for i in tl.static_range(n):
      for k in tl.static_range(m):
          if k > i:
              w = k
  tl.store(L, i)
}

example (X L : RegionName) (n m : Nat) :
    isMarked "the check does not compute this constant" (floatInLoops X L n m) := ⟨_, rfl⟩

/-- `x.type` has the shape, which the data does not have. -/
example (X L : RegionName) (n : Nat) :
    isMarked "`x.type.element_ty` depends on the shape" (triton (X : *fp32, L : *i64) {
      x = tl.load(X)
      if x.type.element_ty == tl.float32:
          if n > 3:
              tl.static_assert(False)
      tl.store(L, 1)
    }) := ⟨_, rfl⟩

/-- For `m = 0` the bound has a value in Lean and none in Triton. -/
example (L : RegionName) (n m : Nat) :
    isMarked "the division in `n / m`, a number that Triton computes" (triton (L : *i64) {
      for q in tl.static_range(n // m):
          pass
      if n > 5:
          tl.static_assert(False)
      tl.store(L, 1)
    }) := ⟨_, rfl⟩

/-- A mark changes nothing in the kernel. -/
example (reason : String) (s : ComputeStmt) : conditionNotFromCheck reason s = s := rfl

/-! ## Proofs about a kernel with a condition -/

section NoOverflow
open FP.Structural VeriTile.Bench VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedKernelPair

def copies (X Y : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  if n > 5:
      tl.static_assert(False)
  tl.store(Y, tl.load(X))
}

example (M : Algebra Ext) (n : Nat) (h : n < 6) (s : State Ext) : NoOverflow M (copies "x" "y" n) s := by
  structural_no_overflow [copies, h]
end NoOverflow

/-! ## No value -/

/-- error: Triton rejects tl.static_assert of False: the test is false -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 2:
      tl.static_assert(False)
  if n < 5:
      tl.static_assert(False)
  tl.store(L, 1)
}

end VeriTile.Tests.CheckedCondition
