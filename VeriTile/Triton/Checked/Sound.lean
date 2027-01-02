import VeriTile.Triton.Checked.Table
import VeriTile.Triton.Checked.EnvLemmas
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.List.Basic

/-
The tables say exactly for which constants Triton compiles a kernel (`runTables_sound`).
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

namespace VeriTile.Triton.DSL.Checked
open Types

variable {R : Type} [Field R] [LinearOrder R] {α β : Type}

/-! ## The result of a tree -/

/-- The result for these constants, `none` for an error. -/
def value (v : Env R) (t : Cases Reject α) : Option α := (t.resolve v.answer v.dtype).toOption

@[simp] theorem value_ok (v : Env R) (a : α) : value v (.ok a) = some a := rfl
@[simp] theorem value_error (v : Env R) (r) : value v (.error r : Cases Reject α) = none := rfl
@[simp] theorem value_ask (v : Env R) (c r) (n : Bool → Cases Reject α) : value v (.ask c r n) = value v (n (v.answer c)) := rfl
@[simp] theorem value_askDType (v : Env R) (p) (n : FloatDType → Cases Reject α) :
    value v (.askDType p n) = value v (n (v.dtype p)) := rfl

theorem toOption_bind (x : Except Reject α) (f : α → Except Reject β) :
    (x >>= f).toOption = x.toOption.bind fun a => (f a).toOption := by cases x <;> rfl

@[simp] theorem value_bind (v : Env R) (t : Cases Reject α) (f : α → Cases Reject β) :
    value v (t.bind f) = (value v t).bind fun a => value v (f a) := by
  unfold value
  rw [show t.bind f = t >>= f from rfl, Cases.resolve_bind, toOption_bind]

@[simp] theorem value_ofExcept (v : Env R) (x : Except Reject α) : value v (ofExcept x) = x.toOption := by cases x <;> rfl

theorem sameTree_ok [Same α] (v : Env R) : ∀ a b : Cases Reject α, sameTree a b = true → value v a = value v b
  | .ok a, .ok b, h => by simp [Same.eq a b h]
  | .error _, .error _, _ => rfl
  | .ask c r f, .ask d q g, h => by
      simp only [sameTree, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨rfl, h1⟩, h2⟩ := h
      simp only [value_ask]
      cases v.answer c
      · exact sameTree_ok v _ _ h2
      · exact sameTree_ok v _ _ h1
  | .askDType p f, .askDType q g, h => by
      simp only [sameTree, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨⟨⟨⟨rfl, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
      simp only [value_askDType]
      cases v.dtype p
      · exact sameTree_ok v _ _ h1
      · exact sameTree_ok v _ _ h2
      · exact sameTree_ok v _ _ h3
      · exact sameTree_ok v _ _ h4
      · exact sameTree_ok v _ _ h5
      · exact sameTree_ok v _ _ h6
  | .ok _, .error _, h | .ok _, .ask .., h | .ok _, .askDType .., h | .error _, .ok _, h | .error _, .ask .., h
  | .error _, .askDType .., h | .ask .., .ok _, h | .ask .., .error _, h
  | .ask .., .askDType .., h | .askDType .., .ok _, h | .askDType .., .error _, h | .askDType .., .ask .., h => by simp [sameTree] at h

/-! ## Facts -/

/-- The facts hold for these constants. -/
structure Known.Hold (known : Known) (v : Env R) : Prop where
  answers : ∀ p ∈ known.answers, v.answer p.1 = p.2
  dtypes : ∀ p ∈ known.dtypes, v.dtype p.1 = p.2

theorem answer_between (v : Env R) (e low high) : v.answer (.between e low high) = true ↔
    (∀ n, low = some n → n ≤ Eval.int v e) ∧ (∀ n, high = some n → Eval.int v e ≤ n) := by
  unfold Env.answer; rw [decide_eq_true_iff]; unfold Condition.Is
  cases low <;> cases high <;> simp

theorem bounds_ok (v : Env R) (e : PyExpr) (l : List (Condition × Bool)) (h : ∀ p ∈ l, v.answer p.1 = p.2) :
    (∀ n, (Known.bounds e l).1 = some n → n ≤ Eval.int v e) ∧ (∀ n, (Known.bounds e l).2 = some n → Eval.int v e ≤ n) := by
  induction l with
  | nil => simp [Known.bounds]
  | cons p l ih =>
    obtain ⟨c, b⟩ := p
    have hc := h (c, b) (by simp)
    have ih := ih fun p hp => h p (by simp [hp])
    cases c with
    | between e' low high =>
      simp only [Known.bounds]
      generalize Known.bounds e l = q at ih
      obtain ⟨x, y⟩ := q
      simp only at ih hc
      by_cases he : e' = e
      · subst he
        simp only [ne_eq, not_true_eq_false, if_false]
        cases b
        · have hn : ¬ ((∀ n, low = some n → n ≤ Eval.int v e') ∧ (∀ n, high = some n → Eval.int v e' ≤ n)) := by
            rw [← answer_between]; simp [hc]
          rcases low with _ | lo <;> rcases high with _ | hi <;> rcases x with _ | x <;> rcases y with _ | y <;>
            simp only [reduceCtorEq, false_implies, implies_true, true_and, and_true, Option.some.injEq, forall_eq', not_true_eq_false, not_and, not_le, forall_eq] at ih hn ⊢ <;>
            simp only [Bool.false_eq_true, if_false] <;> (repeat' split) <;>
            simp_all <;> omega
        · have hn := (answer_between v e' low high).mp hc
          rcases low with _ | lo <;> rcases high with _ | hi <;> rcases x with _ | x <;> rcases y with _ | y <;> simp_all
      · simpa [he] using ih
    | _ => exact ih

theorem lookup_ok {κ β} [BEq κ] [LawfulBEq κ] {l : List (κ × β)} {k : κ} {b : β} (h : l.lookup k = some b) : (k, b) ∈ l := by
  obtain ⟨l1, l2, e, _⟩ := List.lookup_eq_some_iff.mp h
  simp [e]

variable [IsStrictOrderedRing R]

theorem answer_ok {v : Env R} {known : Known} (h : known.Hold v) {c b} (hc : known.answer c = some b) : v.answer c = b := by
  unfold Known.answer at hc
  split at hc
  · next hl => cases hc; exact h.answers _ (lookup_ok hl)
  · split at hc
    · next e low high _ =>
      obtain ⟨h1, h2⟩ := bounds_ok v e known.answers h.answers
      generalize Known.bounds e known.answers = q at *
      obtain ⟨x, y⟩ := q
      simp only at hc h1 h2
      have key := answer_between v e low high
      rcases low with _ | lo <;> rcases high with _ | hi <;> rcases x with _ | x <;> rcases y with _ | y <;>
        simp only [reduceCtorEq, false_implies, implies_true, true_and, and_true, Option.some.injEq, forall_eq', Bool.and_true, Bool.true_and,
          Bool.and_false, Bool.false_and, Bool.or_false, Bool.false_or, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
          Bool.false_eq_true, if_false, if_true] at key hc h1 h2 <;>
        cases b <;> (try rw [Bool.eq_false_iff]) <;> (try rw [Ne]) <;> (try rw [key]) <;>
        (repeat' split at hc) <;> simp_all <;> omega
    · exact literal_ok v hc

theorem Known.Hold.add {v : Env R} {known : Known} (h : known.Hold v) {c b} (hc : v.answer c = b) : (known.add c b).Hold v :=
  ⟨by simpa [Known.add, hc] using h.answers, h.dtypes⟩
theorem Known.Hold.addDType {v : Env R} {known : Known} (h : known.Hold v) {p d} (hc : v.dtype p = d) : (known.addDType p d).Hold v :=
  ⟨h.answers, by simpa [Known.addDType, hc] using h.dtypes⟩

theorem pick_ok (f : FloatDType → α) (d) : pick (f .real) (f .fp32) (f .fp16) (f .bf16) (f .f8e4) (f .f8e5) d = f d := by cases d <;> rfl

theorem clean_ok [Same α] {v : Env R} (t : Cases Reject α) : ∀ {known : Known}, known.Hold v → value v (clean known t) = value v t := by
  induction t with
  | ok | error => intro _ _; rfl
  | ask c r n ih =>
      intro known h
      simp only [clean]
      split
      · next b hb => rw [ih b h, value_ask, answer_ok h hb]
      · have key : ∀ b, v.answer c = b → value v (clean (known.add c b) (n b)) = value v (n b) := fun b hb => ih b (h.add hb)
        split
        · next he =>
          have he := sameTree_ok v _ _ he
          rw [value_ask]
          cases hc : v.answer c
          · rw [he]; exact key false hc
          · exact key true hc
        · rw [value_ask, value_ask]
          cases hc : v.answer c
          · simpa using key false hc
          · simpa using key true hc
  | askDType p n ih =>
      intro known h
      simp only [clean]
      split
      · next d hd => rw [ih d h, value_askDType, h.dtypes _ (lookup_ok hd)]
      · have key : ∀ d, v.dtype p = d → value v (clean (known.addDType p d) (n d)) = value v (n d) := fun d hd => ih d (h.addDType hd)
        split
        · next he =>
          simp only [Bool.and_eq_true] at he
          obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := he
          have h1 := sameTree_ok v _ _ h1
          have h2 := sameTree_ok v _ _ h2
          have h3 := sameTree_ok v _ _ h3
          have h4 := sameTree_ok v _ _ h4
          have h5 := sameTree_ok v _ _ h5
          rw [value_askDType]
          cases hc : v.dtype p
          · exact key _ hc
          · rw [h1]; exact key _ hc
          · rw [h1, h2]; exact key _ hc
          · rw [h1, h2, h3]; exact key _ hc
          · rw [h1, h2, h3, h4]; exact key _ hc
          · rw [h1, h2, h3, h4, h5]; exact key _ hc
        · rw [value_askDType, value_askDType, pick_ok (fun d => clean (known.addDType p d) (n d))]
          exact key _ rfl

theorem merge_ok [Same α] (v : Env R) (s t : Cases Reject α) : ∀ {m}, merge s t = some m →
    ∀ {a}, value v s = some a ∨ value v t = some a → value v m = some a := by
  fun_induction merge s t with
  | case1 r t => intro m h a ha; cases h; simpa using ha
  | case2 t r => intro m h a ha; cases h; simpa using ha
  | case3 x y hs => intro m h a ha; cases h; have := Same.eq x y hs; subst this; simpa using ha
  | case5 r f c q g yes no h1 h2 ih1 ih2 =>
      intro m h a ha; cases h
      simp only [value_ask] at ha ⊢
      cases hc : v.answer c <;> simp only [hc] at ha
      · exact ih2 (by assumption) ha
      · exact ih1 (by assumption) ha
  | case8 f p g a b c d e k h1 h2 h3 h4 h5 h6 i1 i2 i3 i4 i5 i6 =>
      intro m h x hx; cases h
      simp only [value_askDType] at hx ⊢
      cases hc : v.dtype p <;> simp only [hc] at hx
      · exact i1 (by assumption) hx
      · exact i2 (by assumption) hx
      · exact i3 (by assumption) hx
      · exact i4 (by assumption) hx
      · exact i5 (by assumption) hx
      · exact i6 (by assumption) hx
  | _ => intro m h; simp_all

theorem prune_ok [Same α] {v : Env R} (t : Cases Reject α) : ∀ {a}, value v t = some a → value v (prune t) = some a := by
  induction t with
  | ok | error => intro _ h; exact h
  | ask c r n ih =>
      intro a h
      rw [value_ask] at h
      have h := ih _ h
      simp only [prune]
      cases hm : merge (prune (n true)) (prune (n false)) with
      | some m =>
          refine merge_ok v _ _ hm ?_
          cases hc : v.answer c <;> rw [hc] at h
          · exact .inr h
          · exact .inl h
      | none =>
          simp only [Option.getD_none, value_ask]
          cases hc : v.answer c <;> rw [hc] at h <;> simpa using h
  | askDType p n ih =>
      intro x h
      rw [value_askDType] at h
      have h := ih _ h
      simp only [prune]
      generalize hm : Option.bind _ _ = m
      cases m with
      | none =>
          simp only [Option.getD_none, value_askDType]
          rw [pick_ok (fun d => prune (n d))]; exact h
      | some m =>
          simp only [Option.bind_eq_some_iff] at hm
          obtain ⟨m4, ⟨m3, ⟨m2, ⟨m1, h1, h2⟩, h3⟩, h4⟩, h5⟩ := hm
          have k5 := merge_ok v _ _ h5 (a := x)
          have k4 := merge_ok v _ _ h4 (a := x)
          have k3 := merge_ok v _ _ h3 (a := x)
          have k2 := merge_ok v _ _ h2 (a := x)
          have k1 := merge_ok v _ _ h1 (a := x)
          simp only [Option.getD_some]
          cases hc : v.dtype p <;> rw [hc] at h
          · exact k5 (.inl (k4 (.inl (k3 (.inl (k2 (.inl (k1 (.inl h)))))))))
          · exact k5 (.inl (k4 (.inl (k3 (.inl (k2 (.inl (k1 (.inr h)))))))))
          · exact k5 (.inl (k4 (.inl (k3 (.inl (k2 (.inr h)))))))
          · exact k5 (.inl (k4 (.inl (k3 (.inr h)))))
          · exact k5 (.inl (k4 (.inr h)))
          · exact k5 (.inr h)

theorem paths_ok {v : Env R} (wanted : α → Bool) (t : Cases Reject α) : ∀ {a}, value v t = some a → wanted a = true →
    ∃ path ∈ paths wanted t, path.Hold v := by
  induction t with
  | ok b => intro a h ha; cases h; exact ⟨{}, by simp [paths, ha], ⟨by simp, by simp⟩⟩
  | error => intro a h; cases h
  | ask c r n ih =>
      intro a h ha
      rw [value_ask] at h
      obtain ⟨p, h1, h2⟩ := ih _ h ha
      cases hc : v.answer c <;> rw [hc] at h1
      · exact ⟨p.add c false, by simp only [paths, List.mem_append, List.mem_map]; exact .inr ⟨p, h1, rfl⟩, h2.add hc⟩
      · exact ⟨p.add c true, by simp only [paths, List.mem_append, List.mem_map]; exact .inl ⟨p, h1, rfl⟩, h2.add hc⟩
  | askDType q n ih =>
      intro a h ha
      rw [value_askDType] at h
      obtain ⟨p, h1, h2⟩ := ih _ h ha
      refine ⟨p.addDType q (v.dtype q), ?_, h2.addDType rfl⟩
      simp only [paths, List.mem_flatMap, List.mem_map]
      exact ⟨v.dtype q, by cases v.dtype q <;> simp, p, h1, rfl⟩

theorem value_void (v : Env R) (t : Cases Reject α) : value v (void t) = some () ↔ (value v t).isSome := by
  unfold void; rw [value_bind]; cases value v t <;> simp

theorem value_replace {v : Env R} (i e) (he : e.kind ≠ .float) (hs : e.kind ≠ .string) (f : α → α) (t : Cases Reject α) :
    value v (replaceTree i e f t) = (value (v.bind i (Eval.int v e)) t).map f := by
  induction t with
  | ok | error => rfl
  | ask c r n ih =>
      have h := answer_replace v i e he hs c
      have : replaceTree i e f (.ask c r n) = .ask (replaceIn i e c) r fun b => replaceTree i e f (n b) := by cases c <;> rfl
      rw [this, value_ask, value_ask, h, ih]
  | askDType p n ih => simp only [replaceTree, value_askDType]; exact ih _

theorem value_free {v : Env R} (i : Lean.Name) (n : Int) (f : α → Bool) (t : Cases Reject α) (h : freeTree i f t = true) :
    value (v.bind i n) t = value v t ∧ ∀ a, value v t = some a → f a = true := by
  induction t with
  | ok a => exact ⟨rfl, by simpa [freeTree] using h⟩
  | error => exact ⟨rfl, by simp⟩
  | ask c r m ih =>
      simp only [freeTree, Bool.and_eq_true] at h
      rw [value_ask, value_ask, answer_free v i n c h.1.1]
      cases v.answer c
      · exact ih _ h.2
      · exact ih _ h.1.2
  | askDType p m ih =>
      simp only [freeTree, Bool.and_eq_true] at h
      obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
      rw [value_askDType, value_askDType, show (v.bind i n).dtype p = v.dtype p from rfl]
      cases v.dtype p <;> exact ih _ (by assumption)

/-! ## Tables and states -/

/-- The tables give what the names hold. -/
def Rel (v : Env R) (S : Tables) (s : St) : Prop := ∀ x, value v (S.get x) = some (s.get x)

theorem on_run {v : Env R} {S : Tables} {s : St} (h : Rel v S s) (w : W α) : value v (w.on S) = (w.run v s).toOption := by
  induction w with
  | ok | error => rfl
  | ask c n ih => exact ih _
  | askDType p n ih => exact ih _
  | read x n ih => simp only [W.on, W.run, value_bind, h x]; exact ih _

section Lists

theorem St.get_filter (s : St) (x y : Var) (h : y ≠ x) : St.get (s.filter (·.1 ≠ x)) y = s.get y := by
  induction s with
  | nil => rfl
  | cons p s ih =>
    obtain ⟨z, a⟩ := p
    by_cases hz : z = x
    · subst hz; simp only [ne_eq, not_true_eq_false, decide_false, List.filter, St.get, h, if_false]; exact ih
    · simp only [ne_eq, hz, not_false_eq_true, decide_true, List.filter, St.get]; split
      · rfl
      · exact ih
theorem St.get_set (s : St) (x y : Var) (a : Slot) : (s.set x a).get y = if y = x then a else s.get y := by
  simp only [St.set, St.get]; split
  · rfl
  · next h => exact St.get_filter s x y h
theorem Tables.get_cons (s : Tables) (x y : Var) (t) : Tables.get ((y, t) :: s) x = if x = y then t else s.get x := by
  simp only [Tables.get]
  by_cases h : x = y
  · simp [h]
  · cases h' : Nat.beq x y with
    | false => simp [h]
    | true => exact absurd (Nat.eq_of_beq_eq_true h') h
theorem Tables.get_without (s : Tables) (x y : Var) (h : y ≠ x) : (s.without x).get y = s.get y := by
  induction s with
  | nil => rfl
  | cons p s ih =>
    obtain ⟨z, a⟩ := p
    unfold Tables.without
    split
    · next hz => rw [ih, Tables.get_cons, if_neg (by rw [← Nat.eq_of_beq_eq_true hz]; exact h)]
    · rw [Tables.get_cons, Tables.get_cons, ih]
theorem Tables.get_set (s : Tables) (x y : Var) (a) : (s.set x a).get y = if y = x then a else s.get y := by
  simp only [Tables.set, Tables.get_cons]; split
  · rfl
  · next h => exact Tables.get_without s x y h

theorem St.get_map (s : St) (f : Slot → Slot) (hf : f .unbound = .unbound) (y : Var) : (s.mapSlots f).get y = f (s.get y) := by
  induction s with
  | nil => exact hf.symm
  | cons p s ih => simp only [St.mapSlots, List.map_cons, St.get]; split; rfl; exact ih

theorem Tables.value_map (v : Env R) (S : Tables) (f : Slot → Slot) (hf : f .unbound = .unbound) (y : Var) :
    value v ((S.mapSlots f).get y) = (value v (S.get y)).map f := by
  induction S with
  | nil => simp [Tables.mapSlots, Tables.get, hf]
  | cons p s ih =>
      obtain ⟨z, t⟩ := p
      simp only [Tables.mapSlots, List.map_cons, Tables.get_cons]; split
      · rw [value_bind]; cases value v t <;> rfl
      · exact ih

theorem Tables.get_replace (S : Tables) (i e) (y : Var) : (S.replace i e).get y = replaceTree i e (Slot.replace i e) (S.get y) := by
  induction S with
  | nil => rfl
  | cons p s ih => obtain ⟨z, t⟩ := p; simp only [Tables.replace, List.map_cons, Tables.get_cons]; split; rfl; exact ih

theorem Tables.get_none (S : Tables) (y : Var) (h : y ∉ keys S) : S.get y = .ok .unbound := by
  induction S with
  | nil => rfl
  | cons p s ih => obtain ⟨z, t⟩ := p; simp only [keys, List.map_cons, List.mem_cons, not_or] at h; simp only [Tables.get_cons, h.1, if_false]; exact ih h.2
theorem St.get_none (S : St) (y : Var) (h : y ∉ keys S) : S.get y = .unbound := by
  induction S with
  | nil => rfl
  | cons p s ih => simp only [keys, List.map_cons, List.mem_cons, not_or] at h; simp only [St.get, h.1, if_false]; exact ih h.2

theorem mem_names (xs : List Var) (x : Var) : x ∈ names xs ↔ x ∈ xs := by
  induction xs with
  | nil => simp [names]
  | cons y ys ih =>
      have : names (y :: ys) = if member y (names ys) then names ys else y :: names ys := rfl
      rw [this]; split
      · next h => have h := (member_iff ..).mp h; rw [ih, List.mem_cons]; exact ⟨.inr, fun h2 => h2.elim (fun e => ih.mp (e ▸ h)) id⟩
      · simp [ih]

theorem Tables.free_ok {S : Tables} {i} (h : S.free i = true) (x : Var) : freeTree i (Slot.free i) (S.get x) = true := by
  by_cases hx : x ∈ keys S
  · exact List.all_eq_true.mp h x hx
  · rw [S.get_none x hx]; rfl
theorem St.free_ok {s : St} {i} (h : ((keys s).all fun y => (s.get y).free i) = true) (x : Var) : (s.get x).free i = true := by
  by_cases hx : x ∈ keys s
  · exact List.all_eq_true.mp h x hx
  · rw [s.get_none x hx]; rfl

end Lists

theorem Rel.set {v : Env R} {S : Tables} {s : St} (h : Rel v S s) (x : Var) {t a} (ht : value v t = some a) :
    Rel v (S.set x t) (s.set x a) := by
  intro y; rw [Tables.get_set, St.get_set]; split; exact ht; exact h y

theorem Rel.map {v : Env R} {S : Tables} {s : St} (h : Rel v S s) (f : Slot → Slot) (hf : f .unbound = .unbound) :
    Rel v (S.mapSlots f) (s.mapSlots f) := by
  intro y; rw [Tables.value_map v S f hf, St.get_map s f hf, h y]; rfl

/-! ## What is needed -/

mutual
def Need.Holds (v : Env R) : Need → Prop
  | .tree t => value v t = some ()
  | .cond t yes no => match value v t with
      | some (.known true) => AllHold v yes
      | some (.known false) => AllHold v no
      | some .runtime => AllHold v yes ∧ AllHold v no
      | none => False
  | .all r j first single needs => ∀ k : Nat, first ≤ k → (single = true → k = first) → (k : Int) < Eval.int v r.count.expr →
      AllHold (v.iteration r j k) needs
def AllHold (v : Env R) : List Need → Prop
  | [] => True
  | f :: fs => f.Holds v ∧ AllHold v fs
end

theorem hold_append (v : Env R) (f g : List Need) : AllHold v (f ++ g) ↔ AllHold v f ∧ AllHold v g := by
  induction f with
  | nil => simp [AllHold]
  | cons a f ih => simp only [List.cons_append, AllHold, ih, and_assoc]
theorem hold_tree (v : Env R) (t) (g : List Need) : AllHold v (needTree t g) ↔ value v t = some () ∧ AllHold v g := by
  cases t <;> simp [needTree, AllHold, Need.Holds]
theorem hold_all (v : Env R) (r j first single needs) : AllHold v (needAll r j first single needs) ↔
    ∀ k : Nat, first ≤ k → (single = true → k = first) → (k : Int) < Eval.int v r.count.expr → AllHold (v.iteration r j k) needs := by
  cases needs <;> simp [needAll, AllHold, Need.Holds]

theorem hold_test (v : Env R) (T : Cases Reject Test) (f g : List Need) : AllHold v (needTest T f g) ↔ match value v T with
    | some (.known true) => AllHold v f
    | some (.known false) => AllHold v g
    | some .runtime => AllHold v f ∧ AllHold v g
    | none => False := by
  unfold needTest
  split
  · rw [hold_tree, value_void]
    cases value v T with
    | none => simp
    | some o => cases o with
      | runtime => simp [AllHold]
      | known b => cases b <;> simp [AllHold]
  · simp only [AllHold, Need.Holds, and_true]

/-- `needs` holds exactly if there is a result, and then `S` has its tables. -/
def Out (v : Env R) (needs : List Need) (S : Tables) : Option St → Prop
  | some s => AllHold v needs ∧ Rel v S s
  | none => ¬ AllHold v needs

/-! ### Joins -/

theorem joinTables_ok {v : Env R} {known : Known} (h : known.Hold v) (join : Var → Cases Reject Slot) (xs : List Var) :
    (AllHold v (joinTables known join xs).1 ↔ ∀ x ∈ xs, (value v (join x)).isSome) ∧
    (∀ x ∈ xs, ∀ a, value v (join x) = some a → value v ((joinTables known join xs).2.get x) = some a) ∧
    (∀ x ∉ xs, (joinTables known join xs).2.get x = .ok .unbound) := by
  induction xs with
  | nil => simp [joinTables, AllHold, Tables.get]
  | cons y ys ih =>
      obtain ⟨h1, h2, h3⟩ := ih
      refine ⟨?_, ?_, ?_⟩
      · simp only [joinTables, hold_tree, h1, value_void, clean_ok _ h, List.mem_cons, forall_eq_or_imp]
      · intro x hx a ha
        simp only [joinTables, Tables.get_cons]
        split
        · next e => subst e; exact prune_ok _ (by rw [clean_ok _ h]; exact ha)
        · next e => exact h2 x (by simpa [e] using hx) a ha
      · intro x hx
        simp only [List.mem_cons, not_or] at hx
        simp only [joinTables, Tables.get_cons, hx.1, if_false]; exact h3 x hx.2

theorem joinAll_ok (f : Var → Except Reject Slot) (xs : List Var) : match (joinAll f xs).toOption with
    | some s => (∀ x ∈ xs, (f x).toOption = some (s.get x)) ∧ ∀ x ∉ xs, s.get x = .unbound
    | none => ∃ x ∈ xs, (f x).toOption = none := by
  induction xs with
  | nil => simp [joinAll, Except.toOption, St.get]
  | cons y ys ih =>
      simp only [joinAll]
      cases hy : f y with
      | error e => simp only [bind, Except.bind]; exact ⟨y, by simp, by rw [hy]; rfl⟩
      | ok a =>
          cases hs : joinAll f ys with
          | error e => rw [hs] at ih; obtain ⟨x, h1, h2⟩ := ih; exact ⟨x, by simp [h1], h2⟩
          | ok s =>
              rw [hs] at ih
              obtain ⟨h1, h2⟩ := ih
              refine ⟨?_, ?_⟩
              · intro x hx
                simp only [St.get]; split
                · next e => subst e; rw [hy]; rfl
                · next e => exact h1 x (by simpa [e] using hx)
              · intro x hx
                simp only [List.mem_cons, not_or] at hx
                simp only [St.get, hx.1, if_false]; exact h2 x hx.2

/-- `xs` and `ys` both have every name that is bound. -/
theorem join_ok {v : Env R} {known : Known} (h : known.Hold v) (join : Var → Cases Reject Slot) (f : Var → Except Reject Slot)
    (xs ys : List Var) (hf : ∀ x, value v (join x) = (f x).toOption) (hx : ∀ x ∉ xs, value v (join x) = some .unbound)
    (hy : ∀ x ∉ ys, (f x).toOption = some .unbound) :
    Out v (joinTables known join xs).1 (joinTables known join xs).2 (joinAll f ys).toOption := by
  obtain ⟨h1, h2, h3⟩ := joinTables_ok h join xs
  have h4 := joinAll_ok f ys
  cases hs : (joinAll f ys).toOption with
  | none =>
      rw [hs] at h4
      obtain ⟨x, h5, h6⟩ := h4
      intro hn
      have := h1.mp hn x (by by_contra hn'; have := hx x hn'; rw [hf, h6] at this; cases this)
      rw [hf, h6] at this; cases this
  | some s =>
      rw [hs] at h4
      obtain ⟨h5, h6⟩ := h4
      have all : ∀ x, (f x).toOption = some (s.get x) := fun x => by
        by_cases hm : x ∈ ys
        · exact h5 x hm
        · rw [h6 x hm]; exact hy x hm
      refine ⟨h1.mpr fun x _ => by rw [hf, all]; rfl, fun x => ?_⟩
      by_cases hm : x ∈ xs
      · exact h2 x hm _ (by rw [hf, all])
      · rw [h3 x hm, value_ok, ← all x, ← hf, hx x hm]

theorem joinTables_all {v : Env R} {known : Known} (h : known.Hold v) (join : Var → Cases Reject Slot) (xs : List Var) (s : St)
    (hj : ∀ x, value v (join x) = some (s.get x)) (hx : ∀ x ∉ xs, s.get x = .unbound) :
    AllHold v (joinTables known join xs).1 ∧ Rel v (joinTables known join xs).2 s := by
  obtain ⟨h1, h2, h3⟩ := joinTables_ok h join xs
  refine ⟨h1.mpr fun x _ => by rw [hj]; rfl, fun x => ?_⟩
  by_cases hm : x ∈ xs
  · exact h2 x hm _ (hj x)
  · rw [h3 x hm, hx x hm]; rfl

/-! ### `tl.static_range` -/

/-- The index `i` is not in the tables. -/
def Indep (i : Lean.Name) (S : Tables) : Prop :=
  ∀ (R : Type) [Field R] [LinearOrder R] [IsStrictOrderedRing R] (v : Env R) (n : Int) (x : Var), value (v.bind i n) (S.get x) = value v (S.get x)

theorem Indep.of_free {i S} (h : Tables.free S i = true) : Indep i S  := fun _ _ _ _ _ _ x => (value_free i _ _ _ (Tables.free_ok h x)).1

/-- The tables before an iteration, where only the index of `x` counts. -/
def Before (v : Env R) (r : StaticRange) (j : Nat) (x : Var) (S : Tables) (s : St) : Prop :=
  (∀ y, y ≠ x → value v (S.get y) = some (s.get y)) ∧ value v (indexed r j x S) = some (indexSlot r j (s.get x))

theorem Rel.before {v : Env R} {S : Tables} {s : St} (h : Rel v S s) (r j x) : Before v r j x S s :=
  ⟨fun y _ => h y, by simp [indexed, h x]⟩

theorem Tables.get_mk (f : Var → Cases Reject Slot) (xs : List Var) (x : Var) :
    Tables.get (xs.map fun y => (y, f y)) x = if x ∈ xs then f x else .ok .unbound := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
      simp only [List.map_cons, Tables.get_cons, List.mem_cons]
      by_cases h : x = y
      · subst h; simp
      · simp only [h, if_false, false_or]; exact ih

theorem after_ok {v : Env R} {known : Known} (h : known.Hold v) (r : StaticRange) (k : Nat) (more less : Tables) (s : St)
    (h1 : (k : Int) < Eval.int v r.count.expr → Rel v more s) (h2 : ¬ (k : Int) < Eval.int v r.count.expr → Rel v less s) :
    Rel v (after known r k more less) s := by
  intro y
  unfold after
  rw [Tables.get_mk]
  have hb : ∀ b, v.answer (.between r.count.expr (some (k + 1)) none) = b → (b = true ↔ (k : Int) < Eval.int v r.count.expr) := by
    rintro b rfl; rw [answer_between]; simp; omega
  split
  · rw [clean_ok _ h, value_ask]
    cases hc : v.answer (.between r.count.expr (some (k + 1)) none)
    · exact h2 (by rw [← hb _ hc]; simp) y
    · exact h1 (by rw [← hb _ hc]) y
  · next hn =>
    simp only [mem_names, List.mem_append, not_or] at hn
    by_cases hk : (k : Int) < Eval.int v r.count.expr
    · have := h1 hk y; rwa [more.get_none y hn.1] at this
    · have := h2 hk y; rwa [less.get_none y hn.2] at this

theorem index_ne (j : Nat) : indexName (2 * j) ≠ indexName (2 * j + 1) := by simp [indexName]

theorem indexExpr_eq (r n) : indexExpr r n = .name n .natural ∨ indexExpr r n = .name n .integer := by
  unfold indexExpr
  generalize (r.start.expr.nonneg && _) = b
  cases b <;> simp
theorem iteration_index (v : Env R) (r j k) : Eval.int (v.iteration r j k) (indexExpr r (indexName (2 * j))) = indexAt v r k := by
  have h := index_ne j
  rcases indexExpr_eq r (indexName (2 * j)) with e | e <;> rw [e] <;> simp [Eval.int, Env.iteration, Env.bind, h, Eval.constInt]
theorem index_eval (v : Env R) (r i n) : Eval.int (v.bind i n) (indexExpr r i) = n := by
  rcases indexExpr_eq r i with e | e <;> rw [e] <;> simp [Eval.int, Env.bind, Eval.constInt]
theorem index_free (v : Env R) (r i i' n) (h : i' ≠ i) : Eval.int (v.bind i n) (indexExpr r i') = Eval.int v (indexExpr r i') := by
  rcases indexExpr_eq r i' with e | e <;> rw [e] <;> simp [Eval.int, Env.bind, h]
theorem indexExpr_kind (r n) : (indexExpr r n).kind ≠ .float ∧ (indexExpr r n).kind ≠ .string := by
  rcases indexExpr_eq r n with e | e <;> rw [e] <;> simp [PyExpr.kind]

theorem indexFacts_ok (v : Env R) (r : StaticRange) (j k m : Nat) (single : Bool) (hk : k ≤ m) (hs : single = true → m = k)
    (hm : (m : Int) < Eval.int v r.count.expr) : ∀ p ∈ indexFacts r j k single, (v.iteration r j m).answer p.1 = p.2 := by
  intro p hp
  unfold indexFacts at hp
  split at hp
  · next a d ha hd =>
    have hi := iteration_index v r j m
    simp only [indexAt, ha, hd, PyInt.expr, Eval.int] at hi
    have hkm : (k : Int) ≤ m := by exact_mod_cast hk
    split at hp
    · next h =>
      have := hs h; subst this
      simp only [List.mem_singleton] at hp; subst hp
      simp only [answer_between, hi]; simp
    · split at hp
      all_goals
        simp only [List.mem_singleton] at hp; subst hp
        simp only [answer_between, hi]
        refine ⟨?_, ?_⟩ <;> intro n hn
      · simp only [Option.some.injEq] at hn; subst hn; nlinarith
      · split at hn
        · next c hc => rw [hc] at hm; simp only [PyInt.expr, Eval.int] at hm; simp only [Option.some.injEq] at hn; subst hn; nlinarith
        · cases hn
      · split at hn
        · next c hc => rw [hc] at hm; simp only [PyInt.expr, Eval.int] at hm; simp only [Option.some.injEq] at hn; subst hn; nlinarith
        · cases hn
      · simp only [Option.some.injEq] at hn; subst hn; nlinarith
  · simp at hp

theorem lastIndex_eval (v : Env R) (r : StaticRange) : Eval.int v (lastIndex r) = indexAt v r (Eval.int v r.count.expr - 1) := by
  unfold lastIndex indexAt
  split
  · next h1 h2 h3 => simp [h1, h2, h3, PyInt.expr, Eval.int]
  · next h1 h2 _ => rw [h1, h2]; simp [PyInt.expr, Eval.int, Eval.intOp]
  · simp [Eval.int, Eval.intOp]

/-- One visit of the body, for the iteration `m`. -/
def VisitOk (v : Env R) (r : StaticRange) (j : Nat) (x : Var) (step : Nat → St → Except Reject St)
    (visit : List (Condition × Bool) → Tables → Option (List Need × Tables)) : Prop :=
  ∀ facts S needs A, visit facts S = some (needs, A) → Indep (indexName (2 * j)) A ∧
    ∀ (m : Nat) s, (∀ p ∈ facts, (v.iteration r j m).answer p.1 = p.2) → Before (v.iteration r j m) r j x S s →
      match (step m s).toOption with
      | some s' => AllHold (v.iteration r j m) needs ∧ Rel (v.iteration r j (m + 1 : Nat)) A s'
      | none => ¬ AllHold (v.iteration r j m) needs

theorem iterate_succ {σ} (step : Nat → σ → Except Reject σ) (n k s) :
    (iterate step (n + 1) k s).toOption = (step k s).toOption.bind fun s => (iterate step n (k + 1) s).toOption := by
  simp only [iterate]; cases step k s <;> rfl

/-- A visit that leaves the tables as they were stands for all later ones. -/
theorem steady_ok {v : Env R} {r j x step visit} (hv : VisitOk v r j x step visit) {k : Nat} {S needs A}
    (h : visit (indexFacts r j k false) S = some (needs, A))
    (same1 : ∀ w : Env R, value w (indexed r j x A) = value w (indexed r j x S))
    (same2 : ∀ (w : Env R) y, y ≠ x → value w (A.get y) = value w (S.get y)) :
    ∀ (n m : Nat) s, k ≤ m → ((m + n : Nat) : Int) = max (m : Int) (Eval.int v r.count.expr) → Before (v.iteration r j m) r j x S s →
      match (iterate step n m s).toOption with
      | some s' => (∀ q : Nat, m ≤ q → (q : Int) < Eval.int v r.count.expr → AllHold (v.iteration r j q) needs) ∧
          (0 < n → Rel (v.iteration r j (m + n : Nat)) A s') ∧ (n = 0 → s' = s)
      | none => ¬ ∀ q : Nat, m ≤ q → (q : Int) < Eval.int v r.count.expr → AllHold (v.iteration r j q) needs := by
  intro n
  induction n with
  | zero =>
      intro m s hk hn hb
      simp only [iterate, Except.toOption]
      exact ⟨fun q h1 h2 => by omega, by simp, by simp⟩
  | succ n ih =>
      intro m s hk hn hb
      have hm : (m : Int) < Eval.int v r.count.expr := by omega
      have h0 := (hv _ _ _ _ h).2 m s (indexFacts_ok v r j k m false hk (by simp) hm) hb
      rw [iterate_succ]
      cases hs : (step m s).toOption with
      | none => rw [hs] at h0; exact fun hq => h0 (hq m (le_refl _) hm)
      | some s1 =>
          rw [hs] at h0
          obtain ⟨h1, h2⟩ := h0
          have hb' : Before (v.iteration r j (m + 1 : Nat)) r j x S s1 := by
            obtain ⟨b1, b2⟩ := h2.before r j x
            exact ⟨fun y hy => by rw [← same2 _ y hy]; exact b1 y hy, by rw [← same1]; exact b2⟩
          have h3 := ih (m + 1) s1 (by omega) (by omega) hb'
          simp only [Option.bind_some]
          cases hs' : (iterate step n (m + 1) s1).toOption with
          | none => rw [hs'] at h3; exact fun hq => h3 fun q h1 h2 => hq q (by omega) h2
          | some s2 =>
              rw [hs'] at h3
              obtain ⟨h4, h5, h6⟩ := h3
              refine ⟨fun q hq hq' => ?_, fun _ => ?_, by simp⟩
              · by_cases e : q = m
                · subst e; exact h1
                · exact h4 q (by omega) hq'
              · by_cases e : n = 0
                · subst e; rw [h6 rfl]; exact h2
                · have := h5 (by omega); rwa [show m + 1 + n = m + (n + 1) by omega] at this

/-- After the last iteration the names speak of its index. -/
theorem last_ok {v : Env R} {r : StaticRange} {j : Nat} (h1 : (lastIndex r).kind ≠ .float) (h2 : (lastIndex r).kind ≠ .string)
    {k : Nat} {S : Tables} {s : St} (hS : Indep (indexName (2 * j)) S) (h0 : k = 0 → Indep (indexName (2 * j + 1)) S)
    (hk : (k : Int) = max 0 (Eval.int v r.count.expr)) (h : Rel (v.iteration r j k) S s) :
    Rel v (S.last r j) (s.mapSlots (.replace (indexName (2 * j + 1)) (lastIndex r))) := by
  intro y
  rw [Tables.last, Tables.get_replace, value_replace _ _ h1 h2, St.get_map _ _ rfl]
  have : value (v.bind (indexName (2 * j + 1)) (Eval.int v (lastIndex r))) (S.get y) = value (v.iteration r j k) (S.get y) := by
    unfold Env.iteration
    by_cases hz : k = 0
    · rw [h0 hz, h0 hz, hS]
    · rw [bind_same _ _ _ _ _ (index_ne j), hS, lastIndex_eval, show (k : Int) = Eval.int v r.count.expr by omega]
  rw [this, h y]; rfl

/-- Without iterations nothing is needed. -/
theorem settle_none {v : Env R} {known : Known} {r j x visit} : ∀ (fuel k : Nat) S needs S',
    settle known r j x visit fuel k S = some (needs, S') → ¬ (k : Int) < Eval.int v r.count.expr → AllHold v needs := by
  intro fuel
  have none_ (k : Nat) (hk : ¬ (k : Int) < Eval.int v r.count.expr) (single needs) : AllHold v (needAll r j k single needs) :=
    (hold_all ..).mpr fun q h1 _ h2 => by omega
  have steady_ {k : Nat} {S found needs S'} (hk : ¬ (k : Int) < Eval.int v r.count.expr)
      (h : steady known r j x k S found = some (needs, S')) : AllHold v needs := by
    unfold steady at h
    split at h
    · split at h <;> cases h; exact none_ k hk _ _
    · cases h
  induction fuel with
  | zero => intro k S needs S' h hk; simp only [settle] at h; exact steady_ hk h
  | succ fuel ih =>
      intro k S needs S' h hk
      have alone_ {found} (h : alone known r j k S (settle known r j x visit fuel (k + 1)) found = some (needs, S')) : AllHold v needs := by
        unfold alone at h
        split at h
        · split at h
          · next he => cases h; exact (hold_append ..).mpr ⟨none_ k hk _ _, ih _ _ _ _ he (by push_cast; omega)⟩
          · cases h
        · cases h
      simp only [settle] at h
      split at h
      · next he => cases h; exact steady_ hk he
      · split at h
        · next he => cases h; exact alone_ he
        · exact alone_ h

theorem settle_ok {v : Env R} {known : Known} (hknown : known.Hold v) {r j x step visit} (hv : VisitOk v r j x step visit)
    (hl1 : (lastIndex r).kind ≠ .float) (hl2 : (lastIndex r).kind ≠ .string) :
    ∀ (fuel k : Nat) S needs S', settle known r j x visit fuel k S = some (needs, S') →
      Indep (indexName (2 * j)) S → (k = 0 → Indep (indexName (2 * j + 1)) S) →
      ∀ (n : Nat) s, ((k + n : Nat) : Int) = max (k : Int) (Eval.int v r.count.expr) → (k = 0 ∨ (k : Int) ≤ Eval.int v r.count.expr) →
        Rel (v.iteration r j k) S s →
        Out v needs S' ((iterate step n k s).toOption.map fun s => s.mapSlots (.replace (indexName (2 * j + 1)) (lastIndex r))) := by
  intro fuel
  have steady_ {k : Nat} {S needs S'} (h : steady known r j x k S (visit (indexFacts r j k false) S) = some (needs, S'))
      (hi : Indep (indexName (2 * j)) S) (hi' : k = 0 → Indep (indexName (2 * j + 1)) S) {n : Nat} {s : St}
      (hn : ((k + n : Nat) : Int) = max (k : Int) (Eval.int v r.count.expr)) (hk : k = 0 ∨ (k : Int) ≤ Eval.int v r.count.expr)
      (hr : Rel (v.iteration r j k) S s) :
      Out v needs S' ((iterate step n k s).toOption.map fun s => s.mapSlots (.replace (indexName (2 * j + 1)) (lastIndex r))) := by
    unfold steady at h
    split at h
    · next needs A he =>
      split at h
      · next same =>
        cases h
        simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq] at same
        have h0 := steady_ok hv he (fun w => sameTree_ok w _ _ same.1) (fun w y hy => by
          by_cases hm : y ∈ names (keys A ++ keys S)
          · exact sameTree_ok w _ _ ((same.2 y hm).resolve_left fun e => hy (Nat.eq_of_beq_eq_true e))
          · simp only [mem_names, List.mem_append, not_or] at hm; rw [A.get_none y hm.1, S.get_none y hm.2]) n k s (le_refl _) hn (hr.before ..)
        cases hs : (iterate step n k s).toOption with
        | none => rw [hs] at h0; exact fun hq => h0 fun q h1 h2 => (hold_all ..).mp hq q h1 (by simp) h2
        | some s1 =>
            rw [hs] at h0
            obtain ⟨h1, h2, h3⟩ := h0
            refine ⟨(hold_all ..).mpr fun q hq _ hq' => h1 q hq hq', after_ok hknown _ _ _ _ _ (fun hc => ?_) fun hc => ?_⟩
            · exact last_ok hl1 hl2 (hv _ _ _ _ he).1 (fun hz => by omega) (by omega) (h2 (by omega))
            · have : n = 0 := by omega
              subst this
              rw [h3 rfl]
              exact last_ok hl1 hl2 hi hi' (by omega) hr
      · cases h
    · cases h
  induction fuel with
  | zero => intro k S needs S' h hi hi' n s hn hk hr; simp only [settle] at h; exact steady_ h hi hi' hn hk hr
  | succ fuel ih =>
      intro k S needs S' h hi hi' n s hn hk hr
      have alone_ {single} (h : alone known r j k S (settle known r j x visit fuel (k + 1)) (visit (indexFacts r j k single) S) = some (needs, S')) :
          Out v needs S' ((iterate step n k s).toOption.map fun s => s.mapSlots (.replace (indexName (2 * j + 1)) (lastIndex r))) := by
        unfold alone at h
        split at h
        · next first A hvis =>
          split at h
          · next rest S1 he =>
            cases h
            by_cases hc : (k : Int) < Eval.int v r.count.expr
            · obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
              have h0 := (hv _ _ _ _ hvis).2 k s (indexFacts_ok v r j k k single (le_refl _) (fun _ => rfl) hc) (hr.before ..)
              rw [iterate_succ]
              cases hs : (step k s).toOption with
              | none => rw [hs] at h0; exact fun hq => h0 ((hold_all ..).mp ((hold_append ..).mp hq).1 k (le_refl _) (fun _ => rfl) hc)
              | some s1 =>
                  rw [hs] at h0
                  obtain ⟨h1, h2⟩ := h0
                  have h3 := ih _ _ _ _ he (hv _ _ _ _ hvis).1 (by omega) n s1 (by omega) (.inr (by push_cast; omega)) h2
                  simp only [Option.bind_some]
                  cases hs' : (iterate step n (k + 1) s1).toOption with
                  | none => rw [hs'] at h3; exact fun hq => h3 ((hold_append ..).mp hq).2
                  | some s2 =>
                      rw [hs'] at h3
                      refine ⟨(hold_append ..).mpr ⟨(hold_all ..).mpr fun q _ hq _ => by rw [hq rfl]; exact h1, h3.1⟩,
                        after_ok hknown _ _ _ _ _ (fun _ => h3.2) fun hc' => absurd hc hc'⟩
            · have : n = 0 := by omega
              subst this
              exact ⟨(hold_append ..).mpr ⟨(hold_all ..).mpr fun q h1 _ h2 => by omega, settle_none _ _ _ _ _ he (by push_cast; omega)⟩,
                after_ok hknown _ _ _ _ _ (fun h => absurd h hc) fun _ => last_ok hl1 hl2 hi hi' (by omega) hr⟩
          · cases h
        · cases h
      simp only [settle] at h
      split at h
      · next he => cases h; exact steady_ he hi hi' hn hk hr
      · split at h
        · next he => cases h; exact alone_ he
        · exact alone_ h

theorem Known.without_ok {v : Env R} {known : Known} (h : known.Hold v) (i n) : (known.without i).Hold (v.bind i n) := by
  refine ⟨fun p hp => ?_, h.dtypes⟩
  simp only [Known.without, List.mem_filter] at hp
  rw [answer_free v i n p.1 hp.2]; exact h.answers p hp.1

/-- After a visit, the index of its iteration is that of the one before. -/
theorem visited {v : Env R} {r : StaticRange} {j m : Nat} {A : Tables} {s : St} (h : Rel (v.iteration r j m) A s)
    (hf : A.free (indexName (2 * j + 1)) = true) :
    ∃ s', (s.next r j).toOption = some s' ∧
      Rel (v.iteration r j (m + 1 : Nat)) (A.replace (indexName (2 * j)) (indexExpr r (indexName (2 * j + 1)))) s' := by
  refine ⟨s.mapSlots (.replace (indexName (2 * j)) (indexExpr r (indexName (2 * j + 1)))), ?_, ?_⟩
  · unfold St.next
    rw [if_pos]
    · rfl
    · rw [List.all_eq_true]
      intro y _
      exact (value_free (indexName (2 * j + 1)) 0 _ _ (Tables.free_ok hf y)).2 _ (h y)
  · intro y
    have hk := indexExpr_kind r (indexName (2 * j + 1))
    have hi := index_ne j
    rw [Tables.get_replace, value_replace _ _ hk.1 hk.2, St.get_map _ _ rfl]
    have : value ((v.iteration r j (m + 1 : Nat)).bind (indexName (2 * j)) (Eval.int (v.iteration r j (m + 1 : Nat)) (indexExpr r (indexName (2 * j + 1)))))
        (A.get y) = value (v.iteration r j m) (A.get y) := by
      unfold Env.iteration
      rw [index_eval, bind_same _ _ _ _ _ hi.symm, bind_again, Indep.of_free hf, Indep.of_free hf]
      congr 2; congr 1; push_cast; ring
    rw [this, h y]; rfl

theorem visited_indep {r : StaticRange} {j : Nat} {A : Tables} : Indep (indexName (2 * j)) (A.replace (indexName (2 * j)) (indexExpr r (indexName (2 * j + 1)))) := by
  intro R _ _ _ w n y
  have hk := indexExpr_kind r (indexName (2 * j + 1))
  rw [Tables.get_replace, value_replace _ _ hk.1 hk.2, value_replace _ _ hk.1 hk.2, bind_again, index_free _ _ _ _ _ (index_ne j).symm]

/-! ## The main theorem -/

mutual
theorem P.sound (v : Env R) (known : Known) (hknown : known.Hold v) : ∀ (p : P) (S : Tables) (s : St) (needs S'),
    Rel v S s → p.tables known S = some (needs, S') → Out v needs S' (p.run v s).toOption
  | .set x w, S, s, needs, S', hr, h => by
      simp only [P.tables] at h; cases h
      have h1 := on_run hr w
      simp only [P.run]
      cases hw : w.run v s with
      | error e =>
          rw [hw] at h1
          intro hn
          rw [hold_tree, value_void, clean_ok _ hknown, h1] at hn
          exact absurd hn.1 (by simp [Except.toOption])
      | ok a =>
          rw [hw] at h1
          have h2 : value v (clean known (w.on S)) = some a := by rw [clean_ok _ hknown, h1]; rfl
          exact ⟨by rw [hold_tree, value_void, h2]; simp [AllHold], hr.set x (prune_ok _ h2)⟩
  | .check w, S, s, needs, S', hr, h => by
      simp only [P.tables] at h; cases h
      have h1 := on_run hr w
      simp only [P.run]
      cases hw : w.run v s with
      | error e =>
          rw [hw] at h1
          intro hn
          rw [hold_tree, clean_ok _ hknown, h1] at hn
          exact absurd hn.1 (by simp [Except.toOption])
      | ok a =>
          rw [hw] at h1
          exact ⟨by rw [hold_tree, clean_ok _ hknown, h1]; simp [AllHold, Except.toOption], hr⟩
  | .branch t yes no repeated, S, s, needs, S', hr, h => by
      have ht := on_run hr t
      rw [← clean_ok _ hknown] at ht
      simp only [P.tables] at h
      generalize clean known (t.on S) = T at h ht
      have hrc (b : Bool) := hr.map (.enterArm repeated b) rfl
      -- An arm that is visited.
      have arm (truth : Bool) (ps : List P) (f A) (o : Test) (ho : value v T = some o) (hw : o = .runtime ∨ o = .known truth)
          (hrun : ∀ (known : Known), known.Hold v → ∀ f A, runTables known ps (S.mapSlots (.enterArm repeated truth)) = some (f, A) →
            Out v f A (runs v ps (s.mapSlots (.enterArm repeated truth))).toOption)
          (h : (match paths (fun o => o = .runtime || o = .known truth) T with
            | [] => some ([], [])
            | [path] => runTables { answers := path.answers ++ known.answers, dtypes := path.dtypes ++ known.dtypes } ps (S.mapSlots (.enterArm repeated truth))
            | _ => runTables known ps (S.mapSlots (.enterArm repeated truth))) = some (f, A)) :
          Out v f A (runs v ps (s.mapSlots (.enterArm repeated truth))).toOption := by
        obtain ⟨path, h1, h2⟩ := paths_ok (fun o => o = .runtime || o = .known truth) T ho (by simpa using hw)
        split at h
        · next e => rw [e] at h1; cases h1
        · next q e =>
          rw [e, List.mem_singleton] at h1; subst h1
          refine hrun _ ⟨fun p hp => ?_, fun p hp => ?_⟩ _ _ h
          · rcases List.mem_append.mp hp with hp | hp; exact h2.answers p hp; exact hknown.answers p hp
          · rcases List.mem_append.mp hp with hp | hp; exact h2.dtypes p hp; exact hknown.dtypes p hp
        · exact hrun known hknown _ _ h
      have arm1 := arm true yes
      have arm2 := arm false no
      split at h
      · next f A g B hA hB =>
        cases h
        have hA := fun o ho hw => arm1 f A o ho hw (fun known hk f A h => runs_sound v known hk yes _ _ _ _ (hrc true) h) hA
        have hB := fun o ho hw => arm2 g B o ho hw (fun known hk f A h => runs_sound v known hk no _ _ _ _ (hrc false) h) hB
        have test := hold_test v T f g
        simp only [P.run]
        cases hw : t.run v s with
        | error e =>
            rw [hw] at ht
            rw [ht] at test
            exact fun hn => test.mp ((hold_append ..).mp hn).1
        | ok o =>
            rw [hw] at ht
            have ht : value v T = some o := ht
            rw [ht] at test
            have outside (y : Var) (hy : y ∉ names (keys S ++ keys A ++ keys B)) : S.get y = .ok .unbound ∧ A.get y = .ok .unbound ∧ B.get y = .ok .unbound := by
              simp only [mem_names, List.mem_append, not_or] at hy
              exact ⟨S.get_none y hy.1.1, A.get_none y hy.1.2, B.get_none y hy.2⟩
            have get_restore (a : St) (y : Var) : (s.restore a).get y = (s.get y).restore (a.get y) := by
              induction a with
              | nil => rfl
              | cons p a ih =>
                  simp only [St.restore, List.map_cons, St.get]; split
                  · next e => rw [e]
                  · exact ih
            cases o with
            | runtime =>
                have hA := hA _ ht (.inl rfl)
                have hB := hB _ ht (.inl rfl)
                cases ha : runs v yes (s.mapSlots (.enterArm repeated true)) with
                | error e => rw [ha] at hA; exact fun hn => hA (test.mp ((hold_append ..).mp hn).1).1
                | ok a =>
                    cases hb : runs v no (s.mapSlots (.enterArm repeated false)) with
                    | error e => rw [hb] at hB; exact fun hn => hB (test.mp ((hold_append ..).mp hn).1).2
                    | ok b =>
                        rw [ha] at hA
                        rw [hb] at hB
                        obtain ⟨hA1, hA2⟩ := hA
                        obtain ⟨hB1, hB2⟩ := hB
                        have hj := join_ok hknown (joinArms T S A B repeated) (fun x => joinIf (s.get x) (a.get x) (b.get x) repeated) (names (keys S ++ keys A ++ keys B)) (names (keys s ++ keys a ++ keys b))
                          (fun y => by
                            rw [joinArms, value_bind, ht]
                            simp only [Option.bind_some, value_bind, hr y, hA2 y, hB2 y, value_ofExcept])
                          (fun y hy => by
                            obtain ⟨h1, h2, h3⟩ := outside y hy
                            rw [joinArms, value_bind, ht]
                            simp only [Option.bind_some, h1, h2, h3]; rfl)
                          (fun y hy => by
                            simp only [mem_names, List.mem_append, not_or] at hy
                            simp only [s.get_none y hy.1.1, a.get_none y hy.1.2, b.get_none y hy.2]; rfl)
                        change Out v _ _ (joinAll _ _).toOption
                        revert hj
                        cases (joinAll (fun x => joinIf (s.get x) (a.get x) (b.get x) repeated) (names (keys s ++ keys a ++ keys b))).toOption with
                        | none => exact fun hj hn => hj ((hold_append ..).mp hn).2
                        | some s1 => exact fun hj => ⟨(hold_append ..).mpr ⟨test.mpr ⟨hA1, hB1⟩, hj.1⟩, hj.2⟩
            | known b =>
                cases b with
                | true =>
                    have hA := hA _ ht (.inr rfl)
                    cases ha : runs v yes (s.mapSlots (.enterArm repeated true)) with
                    | error e => rw [ha] at hA; exact fun hn => hA (test.mp ((hold_append ..).mp hn).1)
                    | ok a =>
                        rw [ha] at hA
                        obtain ⟨hA1, hA2⟩ := hA
                        obtain ⟨h1, h2⟩ := joinTables_all hknown (joinArms T S A B repeated) (names (keys S ++ keys A ++ keys B)) (s.restore a)
                          (fun y => by
                            rw [joinArms, value_bind, ht]
                            simp only [Option.bind_some, value_bind, hr y, hA2 y, value_ok, get_restore])
                          (fun y hy => by
                            obtain ⟨h1, h2, h3⟩ := outside y hy
                            have q := hA2 y; rw [h2] at q
                            rw [get_restore, ← Option.some.inj q]; rfl)
                        exact ⟨(hold_append ..).mpr ⟨test.mpr hA1, h1⟩, h2⟩
                | false =>
                    have hB := hB _ ht (.inr rfl)
                    cases hb : runs v no (s.mapSlots (.enterArm repeated false)) with
                    | error e => rw [hb] at hB; exact fun hn => hB (test.mp ((hold_append ..).mp hn).1)
                    | ok a =>
                        rw [hb] at hB
                        obtain ⟨hB1, hB2⟩ := hB
                        obtain ⟨h1, h2⟩ := joinTables_all hknown (joinArms T S A B repeated) (names (keys S ++ keys A ++ keys B)) (s.restore a)
                          (fun y => by
                            rw [joinArms, value_bind, ht]
                            simp only [Option.bind_some, value_bind, hr y, hB2 y, value_ok, get_restore])
                          (fun y hy => by
                            obtain ⟨h1, h2, h3⟩ := outside y hy
                            have q := hB2 y; rw [h3] at q
                            rw [get_restore, ← Option.some.inj q]; rfl)
                        exact ⟨(hold_append ..).mpr ⟨test.mpr hB1, h1⟩, h2⟩
      · cases h
  | .staticFor x j w body, S, s, needs, S', hr, h => by
      have ht := on_run hr w
      rw [← clean_ok _ hknown] at ht
      simp only [P.tables] at h
      generalize clean known (w.on S) = T at h ht
      split at h
      · next r hp =>
        split at h
        · cases h
        · next hc =>
          simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, not_or, Bool.not_eq_false] at hc
          obtain ⟨⟨⟨hi, hi'⟩, hl1⟩, hl2⟩ := hc
          split at h
          · next needs1 S1 hset =>
            cases h
            simp only [P.run]
            cases hw : w.run v s with
            | error e =>
                rw [hw] at ht
                intro hn
                rw [hold_tree, value_void, ht] at hn
                exact absurd hn.1 (by simp [Except.toOption])
            | ok r' =>
                rw [hw] at ht
                have ht : value v T = some r' := ht
                have : r' = r := by have := prune_ok _ ht; rw [hp] at this; exact (Option.some.inj this).symm
                subst this
                have hset := fun hv => settle_ok (step := (fun k s => do (← runs (v.iteration r' j k) body (s.set x (indexSlot r' j (s.get x)))).next r' j)) hknown hv hl1 hl2 3 0 S needs1 S' hset (.of_free hi) (fun _ => .of_free hi')
                  (Eval.int v r'.count.expr).toNat s (by omega) (.inl rfl) (fun y => by
                    unfold Env.iteration
                    rw [Indep.of_free hi', Indep.of_free hi]; exact hr y)
                have hset := hset (by
                  intro facts S needs A hvis
                  dsimp only at hvis
                  split at hvis
                  · next needs' A' hbody =>
                    split at hvis
                    · next hfree =>
                      cases hvis
                      refine ⟨visited_indep, fun m s hf hb => ?_⟩
                      have hk : Known.Hold { answers := facts ++ ((known.without (indexName (2 * j))).without (indexName (2 * j + 1))).answers, dtypes := known.dtypes }
                          (v.iteration r' j m) := ⟨fun p hp => by
                        rcases List.mem_append.mp hp with hp | hp
                        · exact hf p hp
                        · exact (Known.without_ok (Known.without_ok hknown _ _) _ _).answers p hp, fun p hp => hknown.dtypes p hp⟩
                      have hrun := runs_sound (v.iteration r' j m) _ hk body
                        (S.set x (indexed r' j x S)) (s.set x (indexSlot r' j (s.get x))) _ _ ?_ hbody
                      · rw [toOption_bind]
                        cases hs : (runs (v.iteration r' j m) body (s.set x (indexSlot r' j (s.get x)))).toOption with
                        | none => rw [hs] at hrun; exact hrun
                        | some s1 =>
                            rw [hs] at hrun
                            obtain ⟨s2, h1, h2⟩ := visited hrun.2 hfree
                            simp only [Option.bind_some, h1]
                            exact ⟨hrun.1, h2⟩
                      · intro y
                        rw [Tables.get_set, St.get_set]
                        split
                        · exact hb.2
                        · next e => exact hb.1 y e
                    · cases hvis
                  · cases hvis)
                change Out v _ _ ((iterate _ _ 0 s) >>= fun s => (.ok (s.mapSlots _) : Except Reject St)).toOption
                rw [toOption_bind]
                revert hset
                cases (iterate (fun k s => do (← runs (v.iteration r' j k) body (s.set x (indexSlot r' j (s.get x)))).next r' j)
                  (Eval.int v r'.count.expr).toNat 0 s).toOption with
                | none => exact fun hset hn => hset ((hold_tree ..).mp hn).2
                | some s1 => exact fun hset => ⟨(hold_tree ..).mpr ⟨by rw [value_void, ht]; rfl, hset.1⟩, hset.2⟩
          · cases h
      · cases h
  | .loop none body, S, s, needs, S', hr, h => by
      simp only [P.tables] at h
      split at h
      · next f A hbody =>
        cases h
        have hrun := runs_sound v known hknown body _ _ _ _ (hr.map .clear rfl) hbody
        simp only [P.run]
        cases ha : runs v body (s.mapSlots .clear) with
        | error e => rw [ha] at hrun; exact fun hn => hrun ((hold_append ..).mp ((hold_append ..).mp hn).1).2
        | ok a =>
            rw [ha] at hrun
            obtain ⟨hA1, hA2⟩ := hrun
            have hj := join_ok hknown (fun y => if false = true then .ok .unbound else (S.get y).bind fun s => (A.get y).bind fun a => ofExcept (joinLoop s a))
              (fun x => joinLoop (s.get x) (a.get x)) (names (keys S ++ keys A)) (names (keys s ++ keys a))
              (fun y => by simp only [Bool.false_eq_true, if_false, value_bind, hr y, hA2 y, Option.bind_some, value_ofExcept])
              (fun y hy => by
                simp only [mem_names, List.mem_append, not_or] at hy
                simp only [S.get_none y hy.1, A.get_none y hy.2]; rfl)
              (fun y hy => by
                simp only [mem_names, List.mem_append, not_or] at hy
                simp only [s.get_none y hy.1, a.get_none y hy.2]; rfl)
            change Out v _ _ (joinAll _ _).toOption
            revert hj
            cases (joinAll (fun x => joinLoop (s.get x) (a.get x)) (names (keys s ++ keys a))).toOption with
            | none => exact fun hj hn => hj ((hold_append ..).mp hn).2
            | some s1 => exact fun hj => ⟨(hold_append ..).mpr ⟨(hold_append ..).mpr ⟨trivial, hA1⟩, hj.1⟩, hj.2⟩
      · cases h
  | .loop (some (i, w)) body, S, s, needs, S', hr, h => by
      have ht := on_run hr w
      rw [← clean_ok _ hknown] at ht
      simp only [P.tables] at h
      generalize clean known (w.on S) = T at h ht
      split at h
      · next f A hbody =>
        cases h
        simp only [P.run]
        cases hw : w.run v s with
        | error e =>
            rw [hw] at ht
            intro hn
            have hn := ((hold_append ..).mp ((hold_append ..).mp hn).1).1
            rw [hold_tree, value_void, ht] at hn
            exact absurd hn.1 (by simp [Except.toOption])
        | ok c =>
          rw [hw] at ht
          have ht : value v T = some c := ht
          have hrun := runs_sound v known hknown body _ _ _ _ ((hr.set i (prune_ok _ ht)).map .clear rfl) hbody
          cases ha : runs v body ((s.set i c).mapSlots .clear) with
          | error e => simp only [bind, Except.bind, ha]; rw [ha] at hrun; exact fun hn => hrun ((hold_append ..).mp ((hold_append ..).mp hn).1).2
          | ok a =>
            simp only [bind, Except.bind, ha]
            rw [ha] at hrun
            obtain ⟨hA1, hA2⟩ := hrun
            have hj := join_ok hknown (fun y => if decide (y = i) = true then .ok .unbound else (S.get y).bind fun s => (A.get y).bind fun a => ofExcept (joinLoop s a))
              (fun x => if x = i then .ok .unbound else joinLoop (s.get x) (a.get x)) (names (keys S ++ keys A)) (names (keys s ++ keys a))
              (fun y => by
                by_cases hy : y = i
                · simp only [hy, decide_true, if_true]; rfl
                · simp only [hy, decide_false, Bool.false_eq_true, if_false, value_bind, hr y, hA2 y, Option.bind_some, value_ofExcept])
              (fun y hy => by
                simp only [mem_names, List.mem_append, not_or] at hy
                simp only [S.get_none y hy.1, A.get_none y hy.2]; split <;> rfl)
              (fun y hy => by
                simp only [mem_names, List.mem_append, not_or] at hy
                simp only [s.get_none y hy.1, a.get_none y hy.2]; split <;> rfl)
            revert hj
            cases joinAll (fun x => if x = i then .ok .unbound else joinLoop (s.get x) (a.get x)) (names (keys s ++ keys a)) with
            | error e => exact fun hj hn => hj ((hold_append ..).mp hn).2
            | ok s1 => exact fun hj => ⟨(hold_append ..).mpr ⟨(hold_append ..).mpr ⟨(hold_tree ..).mpr ⟨by rw [value_void, ht]; rfl, trivial⟩, hA1⟩, hj.1⟩, hj.2.set i (prune_ok _ ht)⟩
      · cases h
theorem runs_sound (v : Env R) (known : Known) (hknown : known.Hold v) : ∀ (ps : List P) (S : Tables) (s : St) (needs S'),
    Rel v S s → runTables known ps S = some (needs, S') → Out v needs S' (runs v ps s).toOption
  | [], S, s, needs, S', hr, h => by
      simp only [runTables] at h; cases h
      exact ⟨trivial, hr⟩
  | p :: ps, S, s, needs, S', hr, h => by
      simp only [runTables] at h
      split at h
      · next f S1 h1 =>
        split at h
        · cases h
        split at h
        · next g S2 h2 =>
          cases h
          have hp := P.sound v known hknown p S s f S1 hr h1
          simp only [runs]
          rw [toOption_bind]
          cases hs : (p.run v s).toOption with
          | none => rw [hs] at hp; exact fun hn => hp ((hold_append ..).mp hn).1
          | some s1 =>
              rw [hs] at hp
              have hps := runs_sound v known hknown ps S1 s1 g S' hp.2 h2
              simp only [Option.bind_some]
              cases hs' : (runs v ps s1).toOption with
              | none => rw [hs'] at hps; exact fun hn => hps ((hold_append ..).mp hn).2
              | some s2 => rw [hs'] at hps; exact ⟨(hold_append ..).mpr ⟨hp.1, hps.1⟩, hps.2⟩
        · cases h
      · cases h
end

end VeriTile.Triton.DSL.Checked
