/-
VeriTile.Triton.KernelLemmas.WhileInvariant

Rules for a `while` loop: an invariant for its result, a decreasing measure
for its end, and an invariant for the safety of its memory accesses, in each
execution semantics.
-/

import VeriTile.Triton.Memory.FlattenR
import VeriTile.Triton.Float.StructuralSafety

namespace VeriTile.Triton

/-! ## The exact semantics -/

/-- What holds before every test of the condition holds after the loop, and
the condition is false there. This says nothing about whether the loop ends. -/
theorem stepWhile_inv {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (hbody : ∀ s v t, Inv s → evalOp c s = some v → v.data PUnit.unit = true →
      stepStmts body s = some t → Inv t)
    {s t : BlockState} (hs : Inv s) (h : stepStmt (.whileLoop c body) s = some t) :
    Inv t ∧ ∃ v, evalOp c t = some v ∧ v.data PUnit.unit = false := by
  obtain ⟨n, hn⟩ := stepStmt_whileLoop.mp h
  clear h
  rename' hn => h
  induction n generalizing s with
  | zero => simp [stepWhileAux] at h
  | succ n ih =>
      rw [stepWhileAux] at h
      cases hc : evalOp c s with
      | none => simp [hc] at h
      | some v =>
          simp only [hc] at h
          by_cases hv : v.data PUnit.unit = true
          · rw [ite_eq_left hv] at h
            cases hr : stepStmts body s with
            | none => simp [hr] at h
            | some u =>
                simp only [hr] at h
                exact ih (hbody s v u hs hc hv hr) h
          · rw [ite_eq_right hv] at h
            obtain rfl := Option.some_inj.mp h
            exact ⟨hs, v, hc, by simpa using hv⟩

/-- A loop ends when a natural number decreases with every iteration. -/
theorem stepWhile_ends {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (measure : BlockState → Nat)
    (hbody : ∀ s, Inv s → ∃ v, evalOp c s = some v ∧ (v.data PUnit.unit = true →
      ∃ t, stepStmts body s = some t ∧ Inv t ∧ measure t < measure s))
    {s : BlockState} (hs : Inv s) :
    ∃ t, stepStmt (.whileLoop c body) s = some t ∧ Inv t ∧
      ∃ v, evalOp c t = some v ∧ v.data PUnit.unit = false := by
  have ends : ∀ n s, Inv s → measure s < n → ∃ t, stepWhileAux c body n s = some t := by
    intro n
    induction n with
    | zero => intro s _ h; exact absurd h (Nat.not_lt_zero _)
    | succ n ih =>
        intro s hs hn
        obtain ⟨v, hc, hb⟩ := hbody s hs
        rw [stepWhileAux]
        simp only [hc]
        by_cases hv : v.data PUnit.unit = true
        · obtain ⟨u, hr, hu, hlt⟩ := hb hv
          rw [ite_eq_left hv]
          simp only [hr]
          exact ih u hu (by omega)
        · rw [ite_eq_right hv]
          exact ⟨s, rfl⟩
  obtain ⟨t, ht⟩ := ends (measure s + 1) s hs (Nat.lt_succ_self _)
  have h := stepStmt_whileLoop.mpr ⟨_, ht⟩
  refine ⟨t, h, stepWhile_inv Inv ?_ hs h⟩
  intro a v u ha hc hv hr
  obtain ⟨w, hw, hb⟩ := hbody a ha
  obtain rfl := Option.some_inj.mp (hc.symm.trans hw)
  obtain ⟨x, hx, hix, _⟩ := hb hv
  obtain rfl := Option.some_inj.mp (hr.symm.trans hx)
  exact hix

/-- A `while` loop is safe when its condition is, and its body is wherever the
condition is true. A loop that never ends needs no measure here: each of its
iterations is safe. -/
theorem Stmt.whileTraceSafe_inv (bounds : RegionBounds)
    {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (hbody : ∀ s, Inv s → c.SafeAt bounds s ∧ ∀ v, evalOp c s = some v → v.data PUnit.unit = true →
      Stmt.TraceSafeList bounds body s ∧ ∀ t, stepStmts body s = some t → Inv t)
    {s : BlockState} (hs : Inv s) : Stmt.TraceSafe bounds (.whileLoop c body) s := by
  simp only [Stmt.TraceSafe]
  intro n
  induction n generalizing s with
  | zero => simp [Stmt.whileTraceSafe]
  | succ n ih =>
      obtain ⟨hc, hb⟩ := hbody s hs
      rw [Stmt.whileTraceSafe]
      refine ⟨hc, ?_⟩
      cases hv : evalOp c s with
      | none => trivial
      | some v =>
          by_cases ht : v.data PUnit.unit = true
          · obtain ⟨hl, hn⟩ := hb v hv ht
            simp only [ite_eq_left ht]
            refine ⟨hl, ?_⟩
            cases hr : stepStmts body s with
            | none => trivial
            | some t => exact ih (hn t hr)
          · simp only [ite_eq_right ht]

/-! ## A machine model -/

/-- What holds before every test of the condition holds after the loop, and
the condition is false there. This says nothing about whether the loop ends. -/
theorem stepWhileR_inv (R : MachineModel) {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (hbody : ∀ s v t, Inv s → evalOpR R c s = some v → v.data PUnit.unit = true →
      stepStmtsR R body s = some t → Inv t)
    {s t : BlockState} (hs : Inv s) (h : stepStmtR R (.whileLoop c body) s = some t) :
    Inv t ∧ ∃ v, evalOpR R c t = some v ∧ v.data PUnit.unit = false := by
  obtain ⟨n, hn⟩ := stepStmtR_whileLoop.mp h
  clear h
  rename' hn => h
  induction n generalizing s with
  | zero => simp [stepWhileAuxR] at h
  | succ n ih =>
      rw [stepWhileAuxR] at h
      cases hc : evalOpR R c s with
      | none => simp [hc] at h
      | some v =>
          simp only [hc] at h
          by_cases hv : v.data PUnit.unit = true
          · rw [ite_eq_left hv] at h
            cases hr : stepStmtsR R body s with
            | none => simp [hr] at h
            | some u =>
                simp only [hr] at h
                exact ih (hbody s v u hs hc hv hr) h
          · rw [ite_eq_right hv] at h
            obtain rfl := Option.some_inj.mp h
            exact ⟨hs, v, hc, by simpa using hv⟩

/-- A loop ends when a natural number decreases with every iteration. -/
theorem stepWhileR_ends (R : MachineModel) {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (measure : BlockState → Nat)
    (hbody : ∀ s, Inv s → ∃ v, evalOpR R c s = some v ∧ (v.data PUnit.unit = true →
      ∃ t, stepStmtsR R body s = some t ∧ Inv t ∧ measure t < measure s))
    {s : BlockState} (hs : Inv s) :
    ∃ t, stepStmtR R (.whileLoop c body) s = some t ∧ Inv t ∧
      ∃ v, evalOpR R c t = some v ∧ v.data PUnit.unit = false := by
  have ends : ∀ n s, Inv s → measure s < n → ∃ t, stepWhileAuxR R c body n s = some t := by
    intro n
    induction n with
    | zero => intro s _ h; exact absurd h (Nat.not_lt_zero _)
    | succ n ih =>
        intro s hs hn
        obtain ⟨v, hc, hb⟩ := hbody s hs
        rw [stepWhileAuxR]
        simp only [hc]
        by_cases hv : v.data PUnit.unit = true
        · obtain ⟨u, hr, hu, hlt⟩ := hb hv
          rw [ite_eq_left hv]
          simp only [hr]
          exact ih u hu (by omega)
        · rw [ite_eq_right hv]
          exact ⟨s, rfl⟩
  obtain ⟨t, ht⟩ := ends (measure s + 1) s hs (Nat.lt_succ_self _)
  have h := stepStmtR_whileLoop.mpr ⟨_, ht⟩
  refine ⟨t, h, stepWhileR_inv R Inv ?_ hs h⟩
  intro a v u ha hc hv hr
  obtain ⟨w, hw, hb⟩ := hbody a ha
  obtain rfl := Option.some_inj.mp (hc.symm.trans hw)
  obtain ⟨x, hx, hix, _⟩ := hb hv
  obtain rfl := Option.some_inj.mp (hr.symm.trans hx)
  exact hix

/-- A `while` loop is safe when its condition is, and its body is wherever the
condition is true. A loop that never ends needs no measure here: each of its
iterations is safe. -/
theorem Stmt.whileTraceSafeR_inv (R : MachineModel) (bounds : RegionBounds)
    {c : Op .bool []} {body : List Stmt} (Inv : BlockState → Prop)
    (hbody : ∀ s, Inv s → c.SafeAtR R bounds s ∧ ∀ v, evalOpR R c s = some v → v.data PUnit.unit = true →
      Stmt.TraceSafeListR R bounds body s ∧ ∀ t, stepStmtsR R body s = some t → Inv t)
    {s : BlockState} (hs : Inv s) : Stmt.TraceSafeR R bounds (.whileLoop c body) s := by
  simp only [Stmt.TraceSafeR]
  intro n
  induction n generalizing s with
  | zero => simp [Stmt.whileTraceSafeR]
  | succ n ih =>
      obtain ⟨hc, hb⟩ := hbody s hs
      rw [Stmt.whileTraceSafeR]
      refine ⟨hc, ?_⟩
      cases hv : evalOpR R c s with
      | none => trivial
      | some v =>
          by_cases ht : v.data PUnit.unit = true
          · obtain ⟨hl, hn⟩ := hb v hv ht
            simp only [ite_eq_left ht]
            refine ⟨hl, ?_⟩
            cases hr : stepStmtsR R body s with
            | none => trivial
            | some t => exact ih (hn t hr)
          · simp only [ite_eq_right ht]

end VeriTile.Triton

/-! ## The structural semantics of the floating-point equivalences -/

namespace VeriTile.Triton.FP.Structural

variable {α : Type} [Inhabited α]

/-- What holds before every test of the condition holds after the loop, and
the condition is false there. This says nothing about whether the loop ends. -/
theorem while_inv (M : Algebra α) {c : Op .bool []} {body : List ComputeStmt} (Inv : State α → Prop)
    (hbody : ∀ s v t, Inv s → evalOp M none c s = some v → v PUnit.unit = true →
      run M body s = some t → Inv t)
    {s t : State α} (hs : Inv s) (h : step M (.whileLoop c body) s = some t) :
    Inv t ∧ ∃ v, evalOp M none c t = some v ∧ v PUnit.unit = false := by
  obtain ⟨n, hn⟩ := step_whileLoop.mp h
  clear h
  rename' hn => h
  induction n generalizing s with
  | zero => simp [whileAux] at h
  | succ n ih =>
      rw [whileAux] at h
      cases hc : evalOp M none c s with
      | none => simp [hc] at h
      | some v =>
          simp only [hc, Option.bind_eq_bind, Option.bind_some] at h
          by_cases hv : v PUnit.unit = true
          · rw [ite_eq_left hv] at h
            cases hr : run M body s with
            | none => simp [hr] at h
            | some u =>
                simp only [hr, Option.bind_some] at h
                exact ih (hbody s v u hs hc hv hr) h
          · rw [ite_eq_right hv] at h
            obtain rfl := Option.some_inj.mp h
            exact ⟨hs, v, hc, by simpa using hv⟩

/-- A loop ends when a natural number decreases with every iteration. -/
theorem while_ends (M : Algebra α) {c : Op .bool []} {body : List ComputeStmt} (Inv : State α → Prop)
    (measure : State α → Nat)
    (hbody : ∀ s, Inv s → ∃ v, evalOp M none c s = some v ∧ (v PUnit.unit = true →
      ∃ t, run M body s = some t ∧ Inv t ∧ measure t < measure s))
    {s : State α} (hs : Inv s) :
    ∃ t, step M (.whileLoop c body) s = some t ∧ Inv t ∧
      ∃ v, evalOp M none c t = some v ∧ v PUnit.unit = false := by
  have ends : ∀ n s, Inv s → measure s < n → ∃ t, whileAux M c body n s = some t := by
    intro n
    induction n with
    | zero => intro s _ h; exact absurd h (Nat.not_lt_zero _)
    | succ n ih =>
        intro s hs hn
        obtain ⟨v, hc, hb⟩ := hbody s hs
        rw [whileAux]
        simp only [hc, Option.bind_eq_bind, Option.bind_some]
        by_cases hv : v PUnit.unit = true
        · obtain ⟨u, hr, hu, hlt⟩ := hb hv
          rw [ite_eq_left hv]
          simp only [hr, Option.bind_some]
          exact ih u hu (by omega)
        · rw [ite_eq_right hv]
          exact ⟨s, rfl⟩
  obtain ⟨t, ht⟩ := ends (measure s + 1) s hs (Nat.lt_succ_self _)
  have h := step_whileLoop.mpr ⟨_, ht⟩
  refine ⟨t, h, while_inv M Inv ?_ hs h⟩
  intro a v u ha hc hv hr
  obtain ⟨w, hw, hb⟩ := hbody a ha
  obtain rfl := Option.some_inj.mp (hc.symm.trans hw)
  obtain ⟨x, hx, hix, _⟩ := hb hv
  obtain rfl := Option.some_inj.mp (hr.symm.trans hx)
  exact hix

namespace Safety

/-- A `while` loop is safe when its condition is, and its body is wherever the
condition is true. A loop that never ends needs no measure here: each of its
iterations is safe. -/
theorem whileSafe_of_invariant (M : Algebra α) (bounds : RegionName → Nat)
    {c : Op .bool []} {body : List ComputeStmt} (Inv : State α → Prop)
    (hbody : ∀ s, Inv s → safeOp M none bounds s c ∧ ∀ v, evalOp M none c s = some v → v PUnit.unit = true →
      traceSafeList M bounds body s ∧ ∀ t, run M body s = some t → Inv t)
    {s : State α} (hs : Inv s) : stepSafe M bounds (.whileLoop c body) s := by
  rw [stepSafe]
  intro n
  induction n generalizing s with
  | zero => simp [whileSafe]
  | succ n ih =>
      obtain ⟨hc, hb⟩ := hbody s hs
      rw [whileSafe]
      refine ⟨hc, ?_⟩
      cases hv : evalOp M none c s with
      | none => trivial
      | some v =>
          by_cases ht : v PUnit.unit = true
          · obtain ⟨hl, hn⟩ := hb v hv ht
            simp only [ite_eq_left ht]
            refine ⟨hl, ?_⟩
            cases hr : run M body s with
            | none => trivial
            | some t => exact ih (hn t hr)
          · simp only [ite_eq_right ht]

end Safety

end VeriTile.Triton.FP.Structural
