import VeriTile.Triton.Checked.Program
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Rat.Cast.CharZero

/-! What `Eval` gives for an expression without constants, and after a replacement of a name. -/

set_option linter.unusedSectionVars false

namespace VeriTile.Triton.DSL.Checked
open Types

variable {R : Type} [Field R] [LinearOrder R]

/-! ## Numbers of the text -/

section
variable [IsStrictOrderedRing R]

local notation "q0" => (Env.of (R := ℚ) [])

theorem holds_cast (op : CompareOp) (x y : ℚ) : Eval.holds op (x : R) (y : R) ↔ Eval.holds op x y := by
  cases op <;> simp [Eval.holds]

theorem closed_string (v : Env R) (e : PyExpr) (h : closed e = true) : Eval.string v e = Eval.string q0 e := by
  cases e <;> simp_all [closed, Eval.string]

theorem closed_eval (v : Env R) (e : PyExpr) (h : closed e = true) :
    Eval.int v e = Eval.int q0 e ∧ Eval.real v e = ((Eval.real q0 e : ℚ) : R) := by
  induction e with
  | name | index => simp [closed] at h
  | bool b => cases b <;> simp [Eval.int, Eval.real]
  | int | string => simp [Eval.int, Eval.real]
  | float bits => simp [Eval.int, Eval.real, ofBits]
  | neg a ih | invert a ih | toFloat a ih =>
      obtain ⟨h1, h2⟩ := ih h
      refine ⟨by simp [Eval.int, h1], ?_⟩
      simp only [Eval.real, h1, h2]; (try split) <;> push_cast <;> rfl
  | not a ih =>
      obtain ⟨h1, h2⟩ := ih h
      have h3 := closed_string v a h
      have h4 : Eval.notOf a.kind (Eval.int v a) (Eval.real v a) (Eval.string v a) =
          Eval.notOf a.kind (Eval.int q0 a) (Eval.real q0 a) (Eval.string q0 a) := by simp [Eval.notOf, h1, h2, h3]
      exact ⟨by simp only [Eval.int, h4], by simp only [Eval.real, h4, Rat.cast_intCast]⟩
  | binary op a b iha ihb =>
      simp only [closed, Bool.and_eq_true] at h
      obtain ⟨a1, a2⟩ := iha h.1
      obtain ⟨b1, b2⟩ := ihb h.2
      refine ⟨by simp only [Eval.int, a1, b1], ?_⟩
      simp only [Eval.real, a1, a2, b1, b2]
      split
      · cases op <;> simp [Eval.realOp]
      · simp
  | compare op a b iha ihb =>
      simp only [closed, Bool.and_eq_true] at h
      obtain ⟨a1, a2⟩ := iha h.1
      obtain ⟨b1, b2⟩ := ihb h.2
      have h4 : Eval.compareOf op a.kind b.kind (Eval.int v a) (Eval.int v b) (Eval.real v a) (Eval.real v b) (Eval.string v a) (Eval.string v b) =
          Eval.compareOf op a.kind b.kind (Eval.int q0 a) (Eval.int q0 b) (Eval.real q0 a) (Eval.real q0 b) (Eval.string q0 a) (Eval.string q0 b) := by
        simp only [Eval.compareOf, a1, a2, b1, b2, closed_string v a h.1, closed_string v b h.2, holds_cast]
      exact ⟨by simp only [Eval.int, h4], by simp only [Eval.real, h4, Rat.cast_intCast]⟩
  | extremum l a b iha ihb =>
      simp only [closed, Bool.and_eq_true] at h
      obtain ⟨a1, a2⟩ := iha h.1
      obtain ⟨b1, b2⟩ := ihb h.2
      refine ⟨by simp only [Eval.int, a1, b1], ?_⟩
      simp only [Eval.real, a1, a2, b1, b2]; split_ifs <;> push_cast <;> rfl

theorem closed_is (v : Env R) (c : Condition) (h : closed c.expr = true) : c.Is v ↔ c.Is q0 := by
  cases c with
  | between e low high => simp only [Condition.Is, (closed_eval v e h).1]
  | truth e =>
      simp only [Condition.Is, (closed_eval v e h).1, (closed_eval v e h).2, closed_string v e h, ne_eq, Rat.cast_eq_zero]
  | normalFloat32 e =>
      simp only [Condition.Is, (closed_eval v e h).2]
      generalize Eval.real q0 e = x
      generalize (2 ^ 128 - 2 ^ 104 + 2 ^ 74 : Nat) = a
      generalize (2 ^ 126 : Nat) = b
      norm_cast
  | ordered e => cases e <;> simp [Condition.Is]
  | inFp8 b e =>
      simp only [Condition.Is, (closed_eval v e h).2]
      generalize Eval.real q0 e = x
      generalize (2 ^ 128 - 2 ^ 103 - 2 ^ 74 : Nat) = a
      refine or_congr (exists_congr fun q => and_congr_right fun _ => ?_) (by norm_cast)
      constructor
      · intro h; exact_mod_cast h
      · intro h; exact_mod_cast h
  | powerOfTwo e => simp only [Condition.Is, (closed_eval v e h).1]
  | computes e =>
      simp only [Condition.Is, (closed_eval v e h).2]
      generalize Eval.real q0 e = x
      generalize (2 ^ 1024 - 2 ^ 970 : Nat) = a
      norm_cast

theorem member_iff (x : Nat) (xs : List Nat) : member x xs = true ↔ x ∈ xs := by
  induction xs with
  | nil => simp [member]
  | cons y ys ih =>
      unfold member
      split
      · next h => simp [Nat.eq_of_beq_eq_true h]
      · next h => rw [ih, List.mem_cons]; exact ⟨.inr, fun h2 => h2.resolve_left fun e => by subst e; simp at h⟩

theorem fp8_ok (e5 : Bool) (x : ℚ) : isFp8 e5 x = true ↔ (∃ q ∈ fp8Numbers e5, x = (q.num : ℚ) / (q.den : ℚ)) ∨
    (e5 = true ∧ (((2 ^ 128 - 2 ^ 103 - 2 ^ 74 : Nat) : ℚ) ≤ x ∨ ((2 ^ 128 - 2 ^ 103 - 2 ^ 74 : Nat) : ℚ) ≤ -x)) := by
  have hd : (0 : ℚ) < x.den := by exact_mod_cast x.den_pos
  have hx : |x| = (x.num.natAbs : ℚ) / x.den := by
    conv_lhs => rw [← Rat.num_div_den x]
    rw [abs_div, abs_of_pos hd, Nat.cast_natAbs, Int.cast_abs]
  unfold isFp8
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, member_iff]
  refine or_congr ?_ (and_congr_right fun _ => ?_)
  · have key (n : Nat) : x.num.natAbs * 2 ^ 16 = n * x.den ↔ |x| = (n : ℚ) / 2 ^ 16 := by
      rw [hx, div_eq_div_iff hd.ne' (by positivity)]; exact_mod_cast Iff.rfl
    have h1 : (x.num.natAbs * 2 ^ 16 % x.den = 0 ∧ x.num.natAbs * 2 ^ 16 / x.den ∈ fp8Sizes e5) ↔ ∃ n ∈ fp8Sizes e5, |x| = (n : ℚ) / 2 ^ 16 := by
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨_, h2, (key _).mp (Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h1)).symm⟩
      · rintro ⟨n, h1, h2⟩
        rw [(key n).mpr h2, Nat.mul_mod_left, Nat.mul_div_cancel _ x.den_pos]
        exact ⟨rfl, h1⟩
    rw [h1]
    simp only [fp8Numbers, Rat.num_div_den, List.mem_append, List.mem_map, or_and_right, exists_or]
    constructor
    · rintro ⟨n, h1, h2⟩
      rcases abs_eq (by positivity) |>.mp h2 with h | h
      · exact .inl ⟨_, ⟨n, h1, rfl⟩, h⟩
      · exact .inr ⟨_, ⟨n, h1, rfl⟩, h⟩
    · rintro (⟨_, ⟨n, h1, rfl⟩, h⟩ | ⟨_, ⟨n, h1, rfl⟩, h⟩)
      · exact ⟨n, h1, by rw [h, abs_of_nonneg (by positivity)]⟩
      · exact ⟨n, h1, by rw [h, abs_neg, abs_of_nonneg (by positivity)]⟩
  · rw [← le_abs, hx, le_div_iff₀ hd]; exact_mod_cast Iff.rfl

theorem literal_ok (v : Env R) {c : Condition} {b} (h : literalAnswer c = some b) : v.answer c = b := by
  unfold literalAnswer at h
  split at h
  · next hc =>
    cases h
    have key : v.answer c = decide (c.Is q0) := decide_eq_decide.mpr (closed_is v c hc)
    rw [key]
    split
    · next e5 e => rw [Bool.eq_iff_iff, decide_eq_true_iff, fp8_ok]; rfl
    · rfl
  · cases h

end

/-! ## Names of indices -/

theorem kind_string (op a b) : (PyExpr.binary op a b).kind = .string ↔ a.kind = .string ∨ b.kind = .string := by
  simp only [PyExpr.kind]
  by_cases h : a.kind = .string ∨ b.kind = .string
  · have : (a.kind == .string || b.kind == .string) = true := by simpa using h
    simp [this, h]
  · have : (a.kind == .string || b.kind == .string) = false := by simpa using h
    rw [this]; simp only [h, iff_false, Bool.false_eq_true, ite_false]; split_ifs <;> simp

theorem kind_float (op a b) : (PyExpr.binary op a b).kind = .float ↔
    ¬ (a.kind = .string ∨ b.kind = .string) ∧ (op = .truediv ∨ a.kind = .float ∨ b.kind = .float) := by
  simp only [PyExpr.kind]
  by_cases h : a.kind = .string ∨ b.kind = .string
  · have : (a.kind == .string || b.kind == .string) = true := by simpa using h
    simp [this, h]
  · have : (a.kind == .string || b.kind == .string) = false := by simpa using h
    rw [this]; simp only [h, not_false_eq_true, true_and, Bool.false_eq_true, ite_false]
    by_cases h' : op = .truediv ∨ a.kind = .float ∨ b.kind = .float
    · have : (op == .truediv || a.kind == .float || b.kind == .float) = true := by simpa [or_assoc] using h'
      simp [this, h']
    · have : (op == .truediv || a.kind == .float || b.kind == .float) = false := by simpa [or_assoc, and_assoc] using h'
      rw [this]; simp only [h', iff_false, Bool.false_eq_true, ite_false]; split_ifs <;> simp

/-- An integer has the same value as a float. -/
theorem real_int (v : Env R) (e : PyExpr) (h : e.kind ≠ .float) (h' : e.kind ≠ .string) : Eval.real v e = (Eval.int v e : R) := by
  cases e with
  | name n k => cases k <;> first | exact absurd rfl h | exact absurd rfl h' | rfl
  | float | toFloat => exact absurd rfl h
  | neg a =>
      have : a.kind ≠ .float := fun h' => h (by simp [PyExpr.kind, h'])
      simp [Eval.real, Eval.int, this]
  | extremum l a b => simp only [PyExpr.kind] at h; simp only [Eval.real, Eval.int, h, ite_false]
  | binary op a b =>
      rw [Ne, kind_string] at h'
      rw [Ne, kind_float] at h
      have h := fun q => h ⟨h', q⟩
      simp only [Eval.real, Eval.int]
      rw [ite_eq_right fun q => h q]
  | _ => simp [Eval.real, Eval.int]

/-- The number `n` stands for `i` in `e'`. -/
theorem replace_eval (v : Env R) (i : Lean.Name) (e : PyExpr) (he : e.kind ≠ .float) (hs : e.kind ≠ .string) (a : PyExpr) :
    Eval.int v (replace i e a) = Eval.int (v.bind i (Eval.int v e)) a ∧
    Eval.real v (replace i e a) = Eval.real (v.bind i (Eval.int v e)) a ∧
    Eval.string v (replace i e a) = Eval.string (v.bind i (Eval.int v e)) a ∧
    ((replace i e a).kind = .float ↔ a.kind = .float) ∧ ((replace i e a).kind = .string ↔ a.kind = .string) := by
  induction a with
  | name m k =>
      by_cases h : m = i
      · subst h
        have hs' : Eval.string v e = "" := by
          cases e <;> first | rfl | exact absurd rfl hs | (rename_i k; cases k <;> first | rfl | exact absurd rfl hs)
        have hr := real_int v e he hs
        refine ⟨?_, ?_, ?_, ?_, ?_⟩
        · cases k <;> simp [replace, Eval.int, Env.bind, Eval.constInt]
        · cases k <;> simp [replace, Eval.real, Env.bind, Eval.constInt, Eval.constReal, hr]
        · cases k <;> simp only [replace, ite_true] <;> first | exact hs' | rfl | simp [Eval.string, Env.bind]
        · cases k <;> simp [replace, PyExpr.kind, he]
        · cases k <;> simp [replace, PyExpr.kind, hs]
      · cases k <;> simp [replace, h, Eval.int, Eval.real, Eval.string, Env.bind]
  | index | bool | int | float | string => simp [replace, Eval.int, Eval.real, Eval.string]
  | binary op a b iha ihb =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := iha
      obtain ⟨b1, b2, b3, b4, b5⟩ := ihb
      refine ⟨by simp only [replace, Eval.int, a1, b1], by simp only [replace, Eval.real, a1, a2, b1, b2, a4, b4], rfl, ?_, ?_⟩
      · simp only [replace, kind_float, a4, a5, b4, b5]
      · simp only [replace, kind_string, a5, b5]
  | compare op a b iha ihb =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := iha
      obtain ⟨b1, b2, b3, b4, b5⟩ := ihb
      refine ⟨?_, ?_, rfl, by simp [replace, PyExpr.kind], by simp [replace, PyExpr.kind]⟩ <;>
        simp only [replace, Eval.int, Eval.real, Eval.compareOf, a1, a2, a3, b1, b2, b3, a4, a5, b4]
  | extremum op a b iha ihb =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := iha
      obtain ⟨b1, b2, b3, b4, b5⟩ := ihb
      exact ⟨by simp only [replace, Eval.int, a1, b1], by simp only [replace, Eval.real, a1, a2, b1, b2, a4], rfl,
        by simp only [replace, PyExpr.kind, a4], by simp only [replace, PyExpr.kind, a5]⟩
  | neg a ih =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := ih
      refine ⟨by simp only [replace, Eval.int, a1], by simp only [replace, Eval.real, a1, a2, a4], rfl, ?_, ?_⟩ <;>
        simp only [replace, PyExpr.kind, beq_iff_eq, a4]
  | not a ih =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := ih
      refine ⟨?_, ?_, rfl, by simp [replace, PyExpr.kind], by simp [replace, PyExpr.kind]⟩ <;>
        simp only [replace, Eval.int, Eval.real, Eval.notOf, a1, a2, a3, a4, a5]
  | invert a ih | toFloat a ih =>
      obtain ⟨a1, a2, a3, a4, a5⟩ := ih
      exact ⟨by simp only [replace, Eval.int, a1], by simp only [replace, Eval.real, a1], rfl, by simp [replace, PyExpr.kind],
        by simp [replace, PyExpr.kind]⟩

theorem free_eval (v : Env R) (i : Lean.Name) (n : Int) (a : PyExpr) (h : free i a = true) :
    Eval.int (v.bind i n) a = Eval.int v a ∧ Eval.real (v.bind i n) a = Eval.real v a ∧ Eval.string (v.bind i n) a = Eval.string v a := by
  induction a with
  | name m k =>
      simp only [free, ne_eq, decide_eq_true_eq] at h
      cases k <;> simp [Eval.int, Eval.real, Eval.string, Env.bind, h]
  | index => simp [free] at h
  | binary op a b iha ihb | compare op a b iha ihb | extremum op a b iha ihb =>
      simp only [free, Bool.and_eq_true] at h
      obtain ⟨a1, a2, a3⟩ := iha h.1
      obtain ⟨b1, b2, b3⟩ := ihb h.2
      exact ⟨by simp only [Eval.int, a1, a2, a3, b1, b2, b3], by simp only [Eval.real, a1, a2, a3, b1, b2, b3], rfl⟩
  | neg a ih | invert a ih | not a ih | toFloat a ih =>
      obtain ⟨a1, a2, a3⟩ := ih h
      exact ⟨by simp only [Eval.int, a1, a2, a3], by simp only [Eval.real, a1, a2, a3], rfl⟩
  | _ => simp [Eval.int, Eval.real, Eval.string]

/-! ## The same for questions -/

/-- `replaceTree` writes the question like this. -/
def replaceIn (i : Lean.Name) (e : PyExpr) (c : Condition) : Condition := match c with
  | .between a low high => .between (replace i e a) low high
  | .truth a => .truth (replace i e a)
  | .normalFloat32 a => .normalFloat32 (replace i e a)
  | .ordered a => .ordered (replace i e a)
  | .inFp8 b a => .inFp8 b (replace i e a)
  | .powerOfTwo a => .powerOfTwo (replace i e a)
  | .computes a => .computes (replace i e a)

theorem infinite_replace (i : Lean.Name) (e : PyExpr) (hf : ∀ bits, e ≠ .float bits) (a : PyExpr) : isInfinite (replace i e a) = isInfinite a := by
  cases a with
  | name m k =>
      simp only [replace]; split
      · cases k <;> simp only [isInfinite]
      · rfl
  | _ => rfl

theorem answer_replace (v : Env R) (i : Lean.Name) (e : PyExpr) (he : e.kind ≠ .float) (hs : e.kind ≠ .string) (c : Condition) :
    v.answer (replaceIn i e c) = (v.bind i (Eval.int v e)).answer c := by
  unfold Env.answer
  apply decide_eq_decide.mpr
  cases c with
  | ordered a =>
      cases a with
      | name m k => simp only [replaceIn, replace]; split <;> (try cases k) <;> simp [Condition.Is] <;> (cases e <;> simp_all [PyExpr.kind])
      | _ => simp [replaceIn, replace, Condition.Is]
  | normalFloat32 a =>
      obtain ⟨_, h, _⟩ := replace_eval v i e he hs a
      simp only [replaceIn, Condition.Is, h, infinite_replace i e (fun bits h => he (by rw [h]; rfl)) a]
  | _ a =>
      obtain ⟨h1, h2, h3, h4, h5⟩ := replace_eval v i e he hs (by assumption)
      simp only [replaceIn, Condition.Is, h1, h2, h3, h4, h5]

theorem answer_free (v : Env R) (i : Lean.Name) (n : Int) (c : Condition) (h : free i c.expr = true) :
    (v.bind i n).answer c = v.answer c := by
  unfold Env.answer
  apply decide_eq_decide.mpr
  cases c with
  | ordered a => cases a <;> simp [Condition.Is]
  | _ =>
      obtain ⟨h1, h2, h3⟩ := free_eval v i n _ h
      simp only [Condition.expr] at h1 h2 h3
      simp only [Condition.Is, h1, h2, h3]

theorem bind_same (v : Env R) (i i' : Lean.Name) (n m : Int) (h : i ≠ i') : (v.bind i n).bind i' m = (v.bind i' m).bind i n := by
  simp only [Env.bind, Env.mk.injEq, and_true]
  funext x; split_ifs <;> simp_all

theorem bind_again (v : Env R) (i : Lean.Name) (n m : Int) : (v.bind i n).bind i m = v.bind i m := by
  simp only [Env.bind, Env.mk.injEq, and_true]
  funext x; split_ifs <;> rfl

end VeriTile.Triton.DSL.Checked
