import VeriTile.Triton.Checked.Sound
import VeriTile.Triton.Checked.Kernel


/-
What a kernel needs of its constants, as a formula.

`residue` is the formula of a kernel. Compiled code computes it, and Lean's kernel checks the
result once. A proof about the constants then has only this formula.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

inductive Form where
  | true | false
  | is (c : Condition) (holds : Bool)
  | dtypeIn (p : Lean.Name) (dtypes : List FloatDType)
  | dtypes (p : Lean.Name) (a b c d e f : Form)
  | and (p q : Form)
  | or (p q : Form)
  | all (r : StaticRange) (j first : Nat) (single : Bool) (p : Form)
  deriving DecidableEq, Repr

namespace Form

def mkAnd : Form → Form → Form
  | .true, q => q
  | p, .true => p
  | .false, _ | _, .false => .false
  | p, q => if p = q then p else .and p q

/-- `yes` where the condition holds, and else `no`. -/
def split (c : Condition) (yes no : Form) : Form := match yes, no with
  | .true, .true => .true
  | .false, .false => .false
  | .true, .false => .is c Bool.true
  | .false, .true => .is c Bool.false
  | .false, no => .and (.is c Bool.false) no
  | yes, .false => .and (.is c Bool.true) yes
  | .true, no => .or (.is c Bool.true) no
  | yes, .true => .or (.is c Bool.false) yes
  | yes, no => .and (.or (.is c Bool.false) yes) (.or (.is c Bool.true) no)

def mkDTypes (p : Lean.Name) (a b c d e f : Form) : Form :=
  if a = b ∧ b = c ∧ c = d ∧ d = e ∧ e = f then a
  else if [a, b, c, d, e, f].all fun q => q = .true ∨ q = .false then
    .dtypeIn p (([(a, FloatDType.real), (b, .fp32), (c, .fp16), (d, .bf16), (e, .f8e4), (f, .f8e5)].filter (·.1 = .true)).map (·.2))
  else .dtypes p a b c d e f

/-- `yes`, `no` or both hold, as the test says. -/
def ofTest (yes no : Form) : Cases Reject Test → Form
  | .ok (.known b) => if b then yes else no
  | .ok .runtime => mkAnd yes no
  | .error _ => .false
  | .ask c _ n => split c (ofTest yes no (n Bool.true)) (ofTest yes no (n Bool.false))
  | .askDType p n => mkDTypes p (ofTest yes no (n .real)) (ofTest yes no (n .fp32)) (ofTest yes no (n .fp16))
      (ofTest yes no (n .bf16)) (ofTest yes no (n .f8e4)) (ofTest yes no (n .f8e5))

def ofTree : Cases Reject Unit → Form
  | .ok _ => .true
  | .error _ => .false
  | .ask c _ n => split c (ofTree (n Bool.true)) (ofTree (n Bool.false))
  | .askDType p n => mkDTypes p (ofTree (n .real)) (ofTree (n .fp32)) (ofTree (n .fp16))
      (ofTree (n .bf16)) (ofTree (n .f8e4)) (ofTree (n .f8e5))

def mkAll (r : StaticRange) (j first : Nat) (single : Bool) : Form → Form
  | .true => .true
  | p => .all r j first single p

end Form

mutual
def Need.form : Need → Form
  | .tree t => .ofTree t
  | .cond t yes no => .ofTest (forms yes) (forms no) t
  | .all r j first single needs => .mkAll r j first single (forms needs)
def forms : List Need → Form
  | [] => .true
  | f :: fs => .mkAnd f.form (forms fs)
end

/-- What is known of the constants of a kernel: a natural number is not negative. -/
def Kernel.known (k : Kernel) : Known :=
  { answers := (k.constants.zipIdx.filter (·.1 = .natural)).map fun (_, i) => (.between (constant i .natural) (some 0) none, true) }

def Kernel.tables (k : Kernel) : Tables := k.start.map fun p => (p.1, p.2.cases)

/-- `none` if a loop does not come to rest. -/
def residue (k : Kernel) : Option Form := (runTables k.known (KStmt.programs k.body) k.tables).map fun p => forms p.1

/-! ## The formula says when Triton compiles the kernel -/

section
variable {R : Type} [Field R] [LinearOrder R]

def Form.Holds (v : Env R) : Form → Prop
  | .true => True
  | .false => False
  | .is c b => if b then c.Is v else ¬ c.Is v
  | .dtypeIn p ds => v.dtype p ∈ ds
  | .dtypes p a b c d e f => (v.dtype p = .real → a.Holds v) ∧ (v.dtype p = .fp32 → b.Holds v) ∧ (v.dtype p = .fp16 → c.Holds v) ∧
      (v.dtype p = .bf16 → d.Holds v) ∧ (v.dtype p = .f8e4 → e.Holds v) ∧ (v.dtype p = .f8e5 → f.Holds v)
  | .and p q => p.Holds v ∧ q.Holds v
  | .or p q => p.Holds v ∨ q.Holds v
  | .all r j first single p => ∀ k : Nat, first ≤ k → (single = Bool.true → k = first) → (k : Int) < Eval.int v r.count.expr → p.Holds (v.iteration r j k)

theorem mkAnd_ok (v : Env R) (p q : Form) : (Form.mkAnd p q).Holds v ↔ p.Holds v ∧ q.Holds v := by
  unfold Form.mkAnd
  split <;> (try split) <;> simp_all [Form.Holds]

theorem answer_true (v : Env R) (c : Condition) : v.answer c = Bool.true ↔ c.Is v := decide_eq_true_iff

theorem split_ok (v : Env R) (c) (yes no : Form) : (Form.split c yes no).Holds v ↔ if v.answer c then yes.Holds v else no.Holds v := by
  simp only [answer_true]
  unfold Form.split
  by_cases h : c.Is v <;> split <;> simp [Form.Holds, h]

theorem mkDTypes_ok (v : Env R) (p) (F : FloatDType → Form) :
    (Form.mkDTypes p (F .real) (F .fp32) (F .fp16) (F .bf16) (F .f8e4) (F .f8e5)).Holds v ↔ (F (v.dtype p)).Holds v := by
  unfold Form.mkDTypes
  split
  · next h => obtain ⟨h1, h2, h3, h4, h5⟩ := h; cases v.dtype p <;> simp [← h5, ← h4, ← h3, ← h2, ← h1]
  · split
    · next h =>
      simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
      have key : (F (v.dtype p)).Holds v ↔ F (v.dtype p) = .true := by
        have : F (v.dtype p) = .true ∨ F (v.dtype p) = .false := by cases v.dtype p <;> assumption
        rcases this with e | e <;> simp [e, Form.Holds]
      rw [key]
      simp only [Form.Holds, List.mem_map, List.mem_filter, decide_eq_true_eq]
      generalize v.dtype p = d
      constructor
      · rintro ⟨⟨q, e⟩, ⟨hm, h⟩, rfl⟩
        simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
        rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact h
      · intro h
        exact ⟨(F d, d), ⟨by cases d <;> simp, h⟩, rfl⟩
    · simp only [Form.Holds]; cases v.dtype p <;> simp

theorem ofTest_ok (v : Env R) (yes no : Form) (t : Cases Reject Test) : (Form.ofTest yes no t).Holds v ↔ match value v t with
    | some (.known Bool.true) => yes.Holds v
    | some (.known Bool.false) => no.Holds v
    | some .runtime => yes.Holds v ∧ no.Holds v
    | none => False := by
  induction t with
  | ok o => cases o with
    | runtime => exact mkAnd_ok ..
    | known b => cases b <;> rfl
  | error => rfl
  | ask c r n ih =>
      simp only [Form.ofTest, split_ok, value_ask, ih]; cases v.answer c <;> simp
  | askDType p n ih => simp only [Form.ofTest]; rw [mkDTypes_ok v p fun d => Form.ofTest yes no (n d)]; exact ih _

theorem ofTree_ok (v : Env R) (t : Cases Reject Unit) : (Form.ofTree t).Holds v ↔ value v t = some () := by
  induction t with
  | ok o => simp [Form.ofTree, Form.Holds]
  | error => simp [Form.ofTree, Form.Holds]
  | ask c r n ih => simp only [Form.ofTree, split_ok, value_ask, ih]; cases v.answer c <;> simp
  | askDType p n ih => simp only [Form.ofTree]; rw [mkDTypes_ok v p fun d => Form.ofTree (n d)]; exact ih _

theorem mkAll_ok (v : Env R) (r j first single p) : (Form.mkAll r j first single p).Holds v ↔ (Form.all r j first single p).Holds v := by
  unfold Form.mkAll; split <;> simp [Form.Holds]

mutual
theorem form_ok : ∀ (f : Need) (v : Env R), f.form.Holds v ↔ f.Holds v
  | .tree t, v => by simp only [Need.form, Need.Holds]; exact ofTree_ok v t
  | .cond t yes no, v => by
      simp only [Need.form, Need.Holds, ofTest_ok, forms_ok yes v, forms_ok no v]
      rcases value v t with _ | (b | _)
      · rfl
      · cases b <;> rfl
      · rfl
  | .all r j first single needs, v => by
      simp only [Need.form, mkAll_ok, Form.Holds, Need.Holds]
      exact forall_congr' fun k => forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ => forms_ok needs _
theorem forms_ok : ∀ (fs : List Need) (v : Env R), (forms fs).Holds v ↔ AllHold v fs
  | [], v => by simp [forms, Form.Holds, AllHold]
  | f :: fs, v => by simp only [forms, mkAnd_ok, AllHold, form_ok f v, forms_ok fs v]
end

/-- The constants of the kernel have the kinds that it gives them. -/
def Kernel.Fits (k : Kernel) (v : Env R) : Prop :=
  ∀ p ∈ k.constants.zipIdx, p.1 = .natural → 0 ≤ Eval.constInt (v.const (.num .anonymous p.2))

variable [IsStrictOrderedRing R]

/-- Triton compiles the kernel exactly if the formula holds. -/
theorem accepts_iff {k : Kernel} {φ : Form} (h : residue k = some φ) {v : Env R} (hk : k.Fits v) : Accepts k v ↔ φ.Holds v := by
  unfold residue at h
  rw [Option.map_eq_some_iff] at h
  obtain ⟨⟨needs, S⟩, h, rfl⟩ := h
  rw [forms_ok]
  have known : k.known.Hold v := by
    refine ⟨?_, by simp [Kernel.known]⟩
    intro p hp
    simp only [Kernel.known, List.mem_map, List.mem_filter, decide_eq_true_eq] at hp
    obtain ⟨⟨kind, i⟩, ⟨h1, h2⟩, rfl⟩ := hp
    rw [answer_between]
    have := hk _ h1 h2
    simpa [constant, Eval.int] using this
  have start : Rel v k.tables (k.start.map fun p => (p.1, p.2.slot v)) := by
    intro x
    unfold Kernel.tables
    induction k.start with
    | nil => rfl
    | cons p s ih =>
        simp only [List.map_cons, Tables.get, St.get]; split
        · cases p.2 <;> rfl
        · exact ih
  have := runs_sound v _ known _ _ _ _ _ start h
  unfold Accepts check
  revert this
  cases runs v (KStmt.programs k.body) (k.start.map fun p => (p.1, p.2.slot v)) with
  | error e => intro h; exact ⟨fun h' => (by cases h'), fun h' => absurd h' h⟩
  | ok s => intro h; exact ⟨fun _ => h.1, fun _ => rfl⟩

end

end VeriTile.Triton.DSL.Checked
