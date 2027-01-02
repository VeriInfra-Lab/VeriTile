/-
VeriTile.Triton.Memory.StrictLoop

Loops in the strict integer mode. A loop body that steps as in the exact
semantics, and is safe, from every state satisfying an invariant `P` that its
exact steps keep, gives the same for the whole loop. Kernels whose loop
bodies compute in-type integers (or none) use these to reuse their exact
proofs under `MachineModel.strict R`.
-/

import VeriTile.Triton.Memory.FlattenR

namespace VeriTile.Triton

/-- A statement list runs in `M` as in the exact semantics when its first part
does, and its second part does from every state the first part reaches. -/
theorem stepStmtsR_eq_append (M : MachineModel) (l1 l2 : List Stmt) (s : BlockState)
    (h1 : stepStmtsR M l1 s = stepStmts l1 s)
    (h2 : ∀ a, stepStmts l1 s = some a → stepStmtsR M l2 a = stepStmts l2 a) :
    stepStmtsR M (l1 ++ l2) s = stepStmts (l1 ++ l2) s := by
  rw [stepStmtsR_append, h1]
  cases h : stepStmts l1 s with
  | none =>
      cases h' : stepStmts (l1 ++ l2) s with
      | none => rfl
      | some x =>
          obtain ⟨m, hm, _⟩ := stepStmts.append_some_iff.mp h'
          rw [h] at hm
          cases hm
  | some a =>
      rw [stepStmts.append_some h]
      exact h2 a h

/-- The `cons` form of `stepStmtsR_eq_append`. -/
theorem stepStmtsR_eq_cons (M : MachineModel) (st : Stmt) (l : List Stmt) (s : BlockState)
    (h1 : stepStmtR M st s = stepStmt st s)
    (h2 : ∀ a, stepStmt st s = some a → stepStmtsR M l a = stepStmts l a) :
    stepStmtsR M (st :: l) s = stepStmts (st :: l) s := by
  rw [stepStmtsR, h1]
  cases h : stepStmt st s with
  | none => unfold stepStmts; rw [h]
  | some a =>
      rw [stepStmts.cons_some h]
      exact h2 a h

/-- A loop runs in `M` as in the exact semantics when its body does from every
state satisfying an invariant that the body's exact steps keep. -/
theorem stepForLoopAuxR_eq_of_body (M : MachineModel) (idx : RegName) (n : Nat)
    (body : List Stmt) (P : BlockState → Prop)
    (hbody : ∀ (t : BlockState) (k : Nat), P t → k < n →
      stepStmtsR M body (t.setReg idx .nat [] (Tile.scalar k)) =
        stepStmts body (t.setReg idx .nat [] (Tile.scalar k)))
    (hpres : ∀ (t t' : BlockState) (k : Nat), P t → k < n →
      stepStmts body (t.setReg idx .nat [] (Tile.scalar k)) = some t' → P t') :
    ∀ (start : Nat) (t : BlockState), P t →
      stepForLoopAuxR M idx start n body t = stepForLoopAux idx start n body t
  | start, t, ht => by
      rw [stepForLoopAuxR, stepForLoopAux]
      by_cases hlt : start < n
      · simp only [ite_eq_left hlt]
        rw [hbody t start ht hlt]
        cases h : stepStmts body (t.setReg idx .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s' =>
            exact stepForLoopAuxR_eq_of_body M idx n body P hbody hpres (start + 1) s'
              (hpres t s' start ht hlt h)
      · simp only [ite_eq_right hlt]
  termination_by start => n - start

/-- A loop is safe in `M` when its body is, and steps as in the exact
semantics, from every state satisfying an invariant that the body's exact
steps keep. -/
theorem forLoopTraceSafeR_of_body (M : MachineModel) (bounds : RegionBounds)
    (idx : RegName) (n : Nat) (body : List Stmt) (P : BlockState → Prop)
    (hsafe : ∀ (t : BlockState) (k : Nat), P t → k < n →
      Stmt.TraceSafeListR M bounds body (t.setReg idx .nat [] (Tile.scalar k)))
    (hbody : ∀ (t : BlockState) (k : Nat), P t → k < n →
      stepStmtsR M body (t.setReg idx .nat [] (Tile.scalar k)) =
        stepStmts body (t.setReg idx .nat [] (Tile.scalar k)))
    (hpres : ∀ (t t' : BlockState) (k : Nat), P t → k < n →
      stepStmts body (t.setReg idx .nat [] (Tile.scalar k)) = some t' → P t') :
    ∀ (start : Nat) (t : BlockState), P t →
      Stmt.forLoopTraceSafeR M bounds idx start n body t
  | start, t, ht => by
      rw [Stmt.forLoopTraceSafeR]
      by_cases hlt : start < n
      · rw [ite_eq_left hlt]
        refine ⟨hsafe t start ht hlt, ?_⟩
        rw [hbody t start ht hlt]
        cases h : stepStmts body (t.setReg idx .nat [] (Tile.scalar start)) with
        | none => trivial
        | some s' =>
            exact forLoopTraceSafeR_of_body M bounds idx n body P hsafe hbody hpres
              (start + 1) s' (hpres t s' start ht hlt h)
      · rw [ite_eq_right hlt]; trivial
  termination_by start => n - start

/-- Equal runs and strict-mode safety together, over a concatenation. -/
theorem strictAgree_append (M : MachineModel) (bounds : RegionBounds) (l1 l2 : List Stmt)
    (s : BlockState)
    (h1 : stepStmtsR M l1 s = stepStmts l1 s ∧ Stmt.TraceSafeListR M bounds l1 s)
    (h2 : ∀ a, stepStmts l1 s = some a →
      stepStmtsR M l2 a = stepStmts l2 a ∧ Stmt.TraceSafeListR M bounds l2 a) :
    stepStmtsR M (l1 ++ l2) s = stepStmts (l1 ++ l2) s ∧
      Stmt.TraceSafeListR M bounds (l1 ++ l2) s :=
  ⟨stepStmtsR_eq_append M l1 l2 s h1.1 fun a h => (h2 a h).1,
    Stmt.TraceSafeListR.append_intro l1 s h1.2 fun a ha => (h2 a (h1.1 ▸ ha)).2⟩

/-- The `cons` form of `strictAgree_append`. -/
theorem strictAgree_cons (M : MachineModel) (bounds : RegionBounds) (st : Stmt)
    (l : List Stmt) (s : BlockState)
    (h1 : stepStmtR M st s = stepStmt st s ∧ st.TraceSafeR M bounds s)
    (h2 : ∀ a, stepStmt st s = some a →
      stepStmtsR M l a = stepStmts l a ∧ Stmt.TraceSafeListR M bounds l a) :
    stepStmtsR M (st :: l) s = stepStmts (st :: l) s ∧
      Stmt.TraceSafeListR M bounds (st :: l) s :=
  ⟨stepStmtsR_eq_cons M st l s h1.1 fun a h => (h2 a h).1,
    Stmt.TraceSafeListR.cons_intro h1.2 fun a ha => (h2 a (h1.1 ▸ ha)).2⟩

end VeriTile.Triton
