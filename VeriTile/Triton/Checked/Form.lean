import VeriTile.Triton.Checked.Sound
import VeriTile.Triton.Checked.Kernel

/-
What a kernel needs of its constants, as a formula.

`residue` is the formula of a kernel. Compiled code computes it, and Lean's kernel checks the
result once. A proof about the constants then has only this formula. `Short.lean` makes it
shorter.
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
  /-- For the iterations from `first` on, or for that one only if `single`. `count` is that of `r`. -/
  | all (r : StaticRange) (count : PyExpr) (j first : Nat) (single : Bool) (p : Form)
  deriving DecidableEq, Repr

namespace Form

/-- `p` is a part of the conjunction `q`. -/
def has (p : Form) : Form → Bool
  | .and q r => p = q || has p r
  | q => p = q

/-- `p` for the iteration `first` alone and `q` for the later ones, as one part if both say the same. -/
def joinLoops : Form → Form → Option Form
  | .all r count j first Bool.true p, .all r' count' j' next Bool.false q =>
      match Nat.beq next (first + 1), Nat.beq j j' with
      | Bool.true, Bool.true => if p = q ∧ r = r' ∧ count = count' then some (.all r count j first Bool.false p) else none
      | _, _ => none
  | _, _ => none

/-- Both, without a part that the other one has. -/
def mkAnd : Form → Form → Form
  | .true, q => q
  | p, .true => p
  | .false, _ | _, .false => .false
  | p, .and q r => match joinLoops p q with
      | some p => .and p r
      | none => if has p (.and q r) then .and q r else .and p (.and q r)
  | p, q => match joinLoops p q with
      | some p => p
      | none => if has p q then q else .and p q

/-! ### Intervals that lie next to each other -/

def meets : Option Int → Option Int → Bool
  | some x, some y => decide (x ≤ y + 1)
  | _, _ => Bool.true
def lower : Option Int → Option Int → Option Int
  | some x, some y => some (min x y)
  | _, _ => none
def upper : Option Int → Option Int → Option Int
  | some x, some y => some (max x y)
  | _, _ => none

/-- The interval that has the integers of both, if there is one. -/
def union (a b c d : Option Int) : Option (Option Int × Option Int) :=
  if meets c b && meets a d then some (lower a c, upper b d) else none

/-- One of them. Two intervals of one integer become one interval if they meet. -/
def mkOr : Form → Form → Form
  | .is (.between e a b) Bool.true, .is (.between f c d) Bool.true => match union a b c d with
      | some (x, y) => if e = f then .is (.between e x y) Bool.true else .or (.is (.between e a b) Bool.true) (.is (.between f c d) Bool.true)
      | none => .or (.is (.between e a b) Bool.true) (.is (.between f c d) Bool.true)
  | p, q => .or p q

/-- The parts of a conjunction that `q` has too. -/
def shared (q : Form) : Form → Form
  | .and a b => mkAnd (shared q a) (shared q b)
  | a => if has a q then a else .true

/-- The parts of a conjunction that `q` does not have. -/
def remove (q : Form) : Form → Form
  | .and a b => mkAnd (remove q a) (remove q b)
  | a => if has a q then .true else a

/-- `yes` where the condition holds, and else `no`. -/
def choose (c : Condition) (yes no : Form) : Form := match yes, no with
  | .true, .true => .true
  | .false, .false => .false
  | .true, .false => .is c Bool.true
  | .false, .true => .is c Bool.false
  | .false, no => .and (.is c Bool.false) no
  | yes, .false => .and (.is c Bool.true) yes
  | .true, no => mkOr (.is c Bool.true) no
  | yes, .true => .or (.is c Bool.false) yes
  | yes, no => .and (.or (.is c Bool.false) yes) (.or (.is c Bool.true) no)

/-- The same, where the parts that both have are written once. -/
def split (c : Condition) (yes no : Form) : Form := match yes, no with
  | .true, _ | .false, _ | _, .true | _, .false => choose c yes no
  | yes, no =>
      let both := shared no yes
      mkAnd (choose c (remove both yes) (remove both no)) both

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

/-- A loop without a condition says nothing. If the condition is never true, the loop has no such iteration. -/
def mkAll (r : StaticRange) (j first : Nat) (single : Bool) : Form → Form
  | .true => .true
  | .false => .is (.between r.count.expr none (some first)) Bool.true
  | p => .all r r.count.expr j first single p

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

/-- What `check m` needs. `none` if a loop does not come to rest, or if a table gets too large. -/
def residue (m : Mode) (k : Kernel) : Option Form := (runTables k.known (KStmt.programs m k.body) k.tables).map fun p => forms p.1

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
  | .all r count j first single p => ∀ k : Nat, first ≤ k → (single = Bool.true → k = first) → (k : Int) < Eval.int v count → p.Holds (v.iteration r j k)

theorem has_ok (v : Env R) (p) : ∀ q : Form, Form.has p q = Bool.true → q.Holds v → p.Holds v := by
  intro q
  fun_induction Form.has p q <;> simp_all [Form.Holds]
  · rename_i ih; rintro (rfl | h) h1 h2
    · exact h1
    · exact ih h h2

theorem joinLoops_ok (v : Env R) {p q s : Form} (h : Form.joinLoops p q = some s) : s.Holds v ↔ p.Holds v ∧ q.Holds v := by
  unfold Form.joinLoops at h
  split at h
  · next r count j first p r' count' j' next q =>
    split at h
    · next h1 h2 =>
      split at h
      · next h3 =>
        obtain ⟨rfl, rfl, rfl⟩ := h3
        have h1 := Nat.eq_of_beq_eq_true h1
        have h2 := Nat.eq_of_beq_eq_true h2
        subst h1; subst h2; cases h
        simp only [Form.Holds, forall_const, Bool.false_eq_true, false_implies]
        refine ⟨fun h => ⟨fun k a _ c => h k a c, fun k a c => h k (by omega) c⟩, fun ⟨h1, h2⟩ k a c => ?_⟩
        by_cases e : k = first
        · exact h1 k a e c
        · exact h2 k (by omega) c
      · cases h
    · cases h
  · cases h

theorem mkAnd_ok (v : Env R) (p q : Form) : (Form.mkAnd p q).Holds v ↔ p.Holds v ∧ q.Holds v := by
  unfold Form.mkAnd
  split
  · simp [Form.Holds]
  · simp [Form.Holds]
  · simp [Form.Holds]
  · simp [Form.Holds]
  all_goals
    split
    · next h => simp only [Form.Holds, joinLoops_ok v h, and_assoc]
    · split
      · next h => exact ⟨fun hq => ⟨has_ok v _ _ h hq, hq⟩, fun h => h.2⟩
      · rfl

theorem union_ok (v : Env R) (e : PyExpr) {a b c d : Option Int} {p} (h : Form.union a b c d = some p) :
    (Condition.between e p.1 p.2).Is v ↔ (Condition.between e a b).Is v ∨ (Condition.between e c d).Is v := by
  unfold Form.union at h
  by_cases hm : (Form.meets c b && Form.meets a d) = Bool.true
  · rw [ite_eq_left hm] at h; cases h
    cases a <;> cases b <;> cases c <;> cases d <;>
      simp [Form.meets, Form.lower, Form.upper, Condition.Is] at hm ⊢ <;> omega
  · rw [ite_eq_right hm] at h; cases h

theorem mkOr_ok (v : Env R) (p q : Form) : (Form.mkOr p q).Holds v ↔ p.Holds v ∨ q.Holds v := by
  unfold Form.mkOr
  split
  · split
    · next h =>
      split
      · next e =>
        subst e
        simp only [Form.Holds, ite_true]
        exact union_ok v _ h
      · rfl
    · rfl
  · rfl

theorem answer_true (v : Env R) (c : Condition) : v.answer c = Bool.true ↔ c.Is v := decide_eq_true_iff

theorem choose_ok (v : Env R) (c) (yes no : Form) : (Form.choose c yes no).Holds v ↔ if v.answer c then yes.Holds v else no.Holds v := by
  simp only [answer_true]
  unfold Form.choose
  by_cases h : c.Is v <;> split <;> simp [Form.Holds, mkOr_ok, h]

theorem shared_ok (v : Env R) (q p : Form) : (p.Holds v → (Form.shared q p).Holds v) ∧ (q.Holds v → (Form.shared q p).Holds v) := by
  fun_induction Form.shared q p with
  | case1 a b ha hb => simp only [mkAnd_ok]; exact ⟨fun h => ⟨ha.1 h.1, hb.1 h.2⟩, fun h => ⟨ha.2 h, hb.2 h⟩⟩
  | case2 a _ h => exact ⟨id, has_ok v _ _ h⟩
  | case3 => exact ⟨fun _ => trivial, fun _ => trivial⟩

theorem remove_ok (v : Env R) (q p : Form) : (Form.remove q p).Holds v ∧ q.Holds v ↔ p.Holds v ∧ q.Holds v := by
  fun_induction Form.remove q p with
  | case1 a b ha hb => simp only [mkAnd_ok]; change _ ↔ (a.Holds v ∧ b.Holds v) ∧ _; tauto
  | case2 a _ h => exact ⟨fun hq => ⟨has_ok v _ _ h hq.2, hq.2⟩, fun hq => ⟨trivial, hq.2⟩⟩
  | case3 => rfl

theorem split_ok (v : Env R) (c) (yes no : Form) : (Form.split c yes no).Holds v ↔ if v.answer c then yes.Holds v else no.Holds v := by
  have h := shared_ok v no yes
  have h1 := remove_ok v (Form.shared no yes) yes
  have h2 := remove_ok v (Form.shared no yes) no
  unfold Form.split
  split
  iterate 4 exact choose_ok ..
  simp only [mkAnd_ok, choose_ok]
  split <;> tauto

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

theorem mkAll_ok (v : Env R) (r j first single p) : (Form.mkAll r j first single p).Holds v ↔ (Form.all r r.count.expr j first single p).Holds v := by
  unfold Form.mkAll; split
  · simp [Form.Holds]
  · simp only [Form.Holds, ite_true, Condition.Is, true_and, imp_false]
    constructor
    · intro h k hk _; omega
    · intro h; have := h first (le_refl _) (fun _ => rfl); omega
  · rfl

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

/-- The same, one constant after the other. -/
def AllFit : List ConstantKind → List (Const R) → Prop
  | .natural :: kinds, c :: cs => 0 ≤ Eval.constInt c ∧ AllFit kinds cs
  | _ :: kinds, _ :: cs => AllFit kinds cs
  | _, _ => True

omit [Field R] [LinearOrder R] in
theorem fits_of {k : Kernel} {cs : List (Const R)} {ds : List FloatDType} (h : AllFit k.constants cs) : k.Fits (Env.of cs ds) := by
  unfold Kernel.Fits
  suffices ∀ (kinds : List ConstantKind) (cs : List (Const R)) (n : Nat), AllFit kinds cs →
      ∀ p ∈ kinds.zipIdx n, p.1 = .natural → 0 ≤ Eval.constInt (cs.getD (p.2 - n) (.int 0)) from this _ _ 0 h
  intro kinds
  induction kinds with
  | nil => simp
  | cons kind kinds ih =>
      intro cs n h p hp hkind
      rw [List.zipIdx_cons, List.mem_cons] at hp
      rcases hp with rfl | hp
      · simp only at hkind; subst hkind
        cases cs with
        | nil => simp [Eval.constInt]
        | cons c cs => simpa using h.1
      · have hn := List.mem_zipIdx hp
        cases cs with
        | nil => simp [Eval.constInt]
        | cons c cs =>
            have h : AllFit kinds cs := by cases kind <;> first | exact h | exact h.2
            have := ih cs (n + 1) h p hp hkind
            rw [show p.2 - n = p.2 - (n + 1) + 1 by omega]
            simpa using this

variable [IsStrictOrderedRing R]

omit [IsStrictOrderedRing R] in
theorem known_ok {k : Kernel} {v : Env R} (hk : k.Fits v) : k.known.Hold v := by
  refine ⟨?_, by simp [Kernel.known]⟩
  intro p hp
  simp only [Kernel.known, List.mem_map, List.mem_filter, decide_eq_true_eq] at hp
  obtain ⟨⟨kind, i⟩, ⟨h1, h2⟩, rfl⟩ := hp
  rw [answer_between]
  have := hk _ h1 h2
  simpa [constant, Eval.int] using this

/-- `check` accepts the kernel exactly if the formula holds. -/
theorem check_iff {m : Mode} {k : Kernel} {φ : Form} (h : residue m k = some φ) {v : Env R} (hk : k.Fits v) : check m k v = .ok () ↔ φ.Holds v := by
  unfold residue at h
  rw [Option.map_eq_some_iff] at h
  obtain ⟨⟨needs, S⟩, h, rfl⟩ := h
  rw [forms_ok]
  have start : Rel v k.tables (k.start.map fun p => (p.1, p.2.slot v)) := by
    intro x
    unfold Kernel.tables
    induction k.start with
    | nil => rfl
    | cons p s ih =>
        obtain ⟨y, p⟩ := p
        simp only [List.map_cons, Tables.get_cons, St.get]; split
        · cases p <;> rfl
        · exact ih
  have := runs_sound v _ (known_ok hk) _ _ _ _ _ start h
  unfold check
  revert this
  cases runs v (KStmt.programs m k.body) (k.start.map fun p => (p.1, p.2.slot v)) with
  | error e => intro h; exact ⟨fun h' => (by cases h'), fun h' => absurd h' h⟩
  | ok s => intro h; exact ⟨fun _ => h.1, fun _ => rfl⟩

end

end VeriTile.Triton.DSL.Checked
