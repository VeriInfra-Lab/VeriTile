import VeriTile.Triton.Checked.Form

/-
The formula of a kernel without what its other parts say already: `n ≠ 0 ∧ 1 ≤ n` is `1 ≤ n`.

`condition` is the whole condition of a kernel, for the types of Triton and those of the
lowered kernel.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

/-- What is known where the formula has the value `b`. -/
def Known.learn (known : Known) (b : Bool) : Form → Known
  | .is c h => known.add c (h == b)
  | .and p q => if b then (known.learn b p).learn b q else known
  | .or p q => if b then known else (known.learn b p).learn b q
  | _ => known

namespace Form

/-- The bounds of an interval that are not known. -/
def trim (known : Known) (e : PyExpr) (low high : Option Int) : Form :=
  let (a, b) := Known.bounds e known.answers
  let low := match low, a with | some x, some y => if x ≤ y then none else some x | l, _ => l
  let high := match high, b with | some x, some y => if y ≤ x then none else some x | h, _ => h
  .is (.between e low high) Bool.true

/-- The formula where the facts are known. -/
def under (known : Known) : Form → Form
  | .is c h => match known.answer c with
      | some b => if b = h then .true else .false
      | none => match c, h with
          | .between e low high, Bool.true => trim known e low high
          | c, h => .is c h
  | .and p q =>
      let p := under known p
      mkAnd p (under (known.learn Bool.true p) q)
  | .or p q =>
      let p := under known p
      match p, under (known.learn Bool.false p) q with
      | .true, _ | _, .true => .true
      | .false, q => q
      | p, .false => p
      | p, q => mkOr p q
  | p => p

/-- The parts of a conjunction, each where the later ones are known: `n < 9 ∧ n < 5` is `n < 5`. -/
def before (known : Known) : Form → Form
  | .and p q =>
      let q := before known q
      mkAnd (under (known.learn Bool.true q) p) q
  | p => p

end Form

/-- Both, where `p` is a conjunction. -/
def Form.both : Form → Form → Form
  | .and p q, r => .mkAnd p (both q r)
  | p, r => .mkAnd p r

/-- `φ` in short, where the facts are known. -/
def Form.short (known : Known) (φ : Form) : Form := .before known (.under known φ)

/-- What `check m` needs, `none` if a loop does not come to rest, or if a table gets too large. -/
def formula (m : Mode) (k : Kernel) : Option Form := (residue m k).map (.short k.known)

/-- What the types of Triton and those of the lowered kernel need. -/
def condition (k : Kernel) : Option Form := match residue .triton k, residue .lowered k with
  | some p, some q => some (.short k.known (.both q p))
  | _, _ => none

section
variable {R : Type} [Field R] [LinearOrder R]

theorem is_ok (v : Env R) (c b) : (Form.is c b).Holds v ↔ v.answer c = b := by
  cases b <;> simp [Form.Holds, ← answer_true]

variable [IsStrictOrderedRing R]

theorem Known.learn_ok {v : Env R} (b : Bool) : ∀ (p : Form) {known : Known}, known.Hold v → (if b then p.Holds v else ¬ p.Holds v) → (known.learn b p).Hold v
  | .is c h, known, hk, hp => by
      refine hk.add ?_
      rw [is_ok] at hp
      cases b <;> cases h <;> simp_all
  | .and p q, known, hk, hp => by
      unfold Known.learn
      cases b
      · exact hk
      · exact Known.learn_ok _ q (Known.learn_ok _ p hk hp.1) hp.2
  | .or p q, known, hk, hp => by
      unfold Known.learn
      cases b
      · have hp : ¬ (p.Holds v ∨ q.Holds v) := hp
        rw [not_or] at hp
        exact Known.learn_ok _ q (Known.learn_ok _ p hk hp.1) hp.2
      · exact hk
  | .true, _, hk, _ | .false, _, hk, _ | .dtypeIn .., _, hk, _ | .dtypes .., _, hk, _ | .all .., _, hk, _ => hk

omit [IsStrictOrderedRing R] in
theorem trim_ok {v : Env R} {known : Known} (h : known.Hold v) (e low high) :
    (Form.trim known e low high).Holds v ↔ (Form.is (.between e low high) Bool.true).Holds v := by
  obtain ⟨h1, h2⟩ := bounds_ok v e known.answers h.answers
  unfold Form.trim
  generalize Known.bounds e known.answers = q at *
  obtain ⟨x, y⟩ := q
  simp only [is_ok, answer_between] at *
  rcases low with _ | lo <;> rcases high with _ | hi <;> rcases x with _ | x <;> rcases y with _ | y <;>
    simp only [Option.some.injEq, forall_eq', reduceCtorEq, false_implies, implies_true, true_and, and_true] at h1 h2 ⊢ <;>
    (repeat' split) <;> simp <;> omega

theorem under_ok {v : Env R} : ∀ (p : Form) {known : Known}, known.Hold v → ((Form.under known p).Holds v ↔ p.Holds v)
  | .is c h, known, hk => by
      unfold Form.under
      split
      · next b hb =>
        rw [is_ok, answer_ok hk hb]
        split <;> simp_all [Form.Holds]
      · split
        · exact trim_ok hk ..
        · rfl
  | .and p q, known, hk => by
      have hp := under_ok p hk
      simp only [Form.under, mkAnd_ok]
      by_cases h : (Form.under known p).Holds v
      · rw [under_ok q (Known.learn_ok Bool.true _ hk h), hp]; rfl
      · exact ⟨fun h' => absurd h'.1 h, fun h' => absurd (hp.mpr h'.1) h⟩
  | .or p q, known, hk => by
      have hp := under_ok p hk
      have key : (Form.under known p).Holds v ∨ (Form.under (known.learn Bool.false (Form.under known p)) q).Holds v ↔ p.Holds v ∨ q.Holds v := by
        by_cases h : (Form.under known p).Holds v
        · exact ⟨fun _ => .inl (hp.mp h), fun _ => .inl h⟩
        · rw [under_ok q (Known.learn_ok Bool.false _ hk h), hp]
      simp only [Form.under]
      change _ ↔ p.Holds v ∨ q.Holds v
      rw [← key]
      generalize Form.under known p = a at *
      generalize Form.under (known.learn Bool.false a) q = b at *
      split <;> simp [Form.Holds, mkOr_ok]
  | .true, _, _ | .false, _, _ | .dtypeIn .., _, _ | .dtypes .., _, _ | .all .., _, _ => Iff.rfl

theorem before_ok {v : Env R} : ∀ (p : Form) {known : Known}, known.Hold v → ((Form.before known p).Holds v ↔ p.Holds v)
  | .and p q, known, hk => by
      have hq := before_ok q hk
      simp only [Form.before, mkAnd_ok]
      by_cases h : (Form.before known q).Holds v
      · rw [under_ok p (Known.learn_ok Bool.true _ hk h), hq]; rfl
      · exact ⟨fun h' => absurd h'.2 h, fun h' => absurd (hq.mpr h'.2) h⟩
  | .is .., _, _ | .or .., _, _ | .true, _, _ | .false, _, _ | .dtypeIn .., _, _ | .dtypes .., _, _ | .all .., _, _ => Iff.rfl

theorem short_ok {v : Env R} (p : Form) {known : Known} (hk : known.Hold v) : (Form.short known p).Holds v ↔ p.Holds v :=
  (before_ok _ hk).trans (under_ok p hk)

omit [IsStrictOrderedRing R] in
theorem both_ok (v : Env R) (p q : Form) : (Form.both p q).Holds v ↔ p.Holds v ∧ q.Holds v := by
  fun_induction Form.both p q <;> simp_all [mkAnd_ok, Form.Holds, and_assoc]

theorem formula_ok {m : Mode} {k : Kernel} {φ : Form} (h : formula m k = some φ) {v : Env R} (hk : k.Fits v) :
    check m k v = .ok () ↔ φ.Holds v := by
  unfold formula at h
  rw [Option.map_eq_some_iff] at h
  obtain ⟨ψ, h, rfl⟩ := h
  rw [short_ok ψ (known_ok hk), check_iff h hk]

theorem accepts_iff {k : Kernel} {φ : Form} (h : formula .triton k = some φ) {v : Env R} (hk : k.Fits v) :
    Accepts k v ↔ φ.Holds v := formula_ok h hk

/-- What a kernel needs of its constants. -/
theorem condition_ok {k : Kernel} {φ : Form} (h : condition k = some φ) {v : Env R} (hk : k.Fits v) :
    Accepts k v ∧ Lowers k v ↔ φ.Holds v := by
  unfold condition at h
  split at h
  · next p q h1 h2 =>
    cases h
    rw [short_ok _ (known_ok hk), both_ok, ← check_iff h2 hk, ← check_iff h1 hk]
    exact and_comm
  · cases h

end

end VeriTile.Triton.DSL.Checked
