/-
VeriTile.Triton.Core.FirstValue

The value of a run that is given a bound on its number of steps. Shared by
the real-valued and the structural execution of a `while` loop.
-/

import Mathlib.Order.Basic
import Mathlib.Order.Nat

namespace VeriTile.Triton

/-- The value `f` has at the first bound where it has one. A `while` loop is
run with a bound on its iterations; its result is the result under any bound
that is large enough, and there is none when no bound is. -/
noncomputable def firstValue {α : Type*} (f : Nat → Option α) : Option α :=
  open Classical in if h : ∃ n, (f n).isSome then f (Nat.find h) else none

theorem firstValue_eq_some {α : Type*} {f : Nat → Option α}
    (mono : ∀ n v, f n = some v → f (n + 1) = some v) {v : α} :
    firstValue f = some v ↔ ∃ n, f n = some v := by
  classical
  have up : ∀ n k v, f n = some v → f (n + k) = some v := by
    intro n k v h
    induction k with
    | zero => exact h
    | succ k ih => exact mono _ _ ih
  unfold firstValue
  constructor
  · intro h
    split at h
    · exact ⟨_, h⟩
    · cases h
  · rintro ⟨n, h⟩
    have ex : ∃ n, (f n).isSome := ⟨n, by simp [h]⟩
    rw [dite_eq_left ex]
    obtain ⟨w, hw⟩ := Option.isSome_iff_exists.mp (Nat.find_spec ex)
    have h1 := up _ n _ hw
    have h2 := up _ (Nat.find ex) _ h
    rw [Nat.add_comm] at h2
    rw [h1] at h2
    exact hw.trans h2

/-- Two bounded runs related at every bound have related values. -/
theorem firstValue_rel {α β : Type*} {f : Nat → Option α} {g : Nat → Option β}
    (P : Option α → Option β → Prop) (hs : ∀ x y, P x y → x.isSome = y.isSome)
    (h0 : P none none) (h : ∀ n, P (f n) (g n)) : P (firstValue f) (firstValue g) := by
  classical
  have hiff : ∀ n, (f n).isSome ↔ (g n).isSome := fun n => by rw [hs _ _ (h n)]
  unfold firstValue
  by_cases ex : ∃ n, (f n).isSome
  · have ex' : ∃ n, (g n).isSome := ex.imp fun n => (hiff n).mp
    rw [dite_eq_left ex, dite_eq_left ex', Nat.find_congr' (hp := ex) (hq := ex') (fun {n} => hiff n)]
    exact h _
  · have ex' : ¬ ∃ n, (g n).isSome := fun ⟨n, hn⟩ => ex ⟨n, (hiff n).mpr hn⟩
    rw [dite_eq_right ex, dite_eq_right ex']
    exact h0

theorem firstValue_map {α β : Type*} (f : Nat → Option α) (g : α → β) :
    firstValue (fun n => (f n).map g) = (firstValue f).map g :=
  firstValue_rel (fun x y => x = y.map g) (fun x y h => by rw [h]; simp) rfl fun _ => rfl

theorem exists_of_firstValue {α : Type*} {f : Nat → Option α} {v : α}
    (h : firstValue f = some v) : ∃ n, f n = some v := by
  unfold firstValue at h
  split at h
  · exact ⟨_, h⟩
  · cases h

end VeriTile.Triton
