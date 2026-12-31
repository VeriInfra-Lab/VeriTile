import VeriTile.Triton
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

/-- The condition with which a kernel begins, for given constants. -/
def firstCondition (k : ComputeKernel) : Option Bool := match k.surfaceBody.head? with
  | some (.ifThen (.lt _ _ (.natRequire (.constBool b) _) _) _) => some b
  | _ => none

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

/-- `x.type` has the shape, which the data does not have. -/
example (X L : RegionName) (n : Nat) :
    isMarked "`x.type.element_ty` depends on the shape" (triton (X : *fp32, L : *i64) {
      x = tl.load(X)
      if x.type.element_ty == tl.float32:
          if n > 3:
              tl.static_assert(False)
      tl.store(L, 1)
    }) := ⟨_, rfl⟩

/-- A mark changes nothing in the kernel. -/
example (reason : String) (s : ComputeStmt) : conditionNotFromCheck reason s = s := rfl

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
