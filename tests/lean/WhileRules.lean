import VeriTile.Triton.KernelLemmas.WhileInvariant

/-!
The rules for `Stmt.whileLoop` on a loop that doubles a number until it
passes a bound, and a loop that does not end, which has no result.
-/

namespace VeriTile.Tests.WhileRules

open VeriTile.Triton

private def i : Op .nat [] := .ref .nat [] "i"
private def double (n : Nat) : Stmt :=
  .whileLoop (.lt .nat .nil i (.constNat n)) [.assign .nat [] "i" (.mul .nat .nil i (.constNat 2))]

private def holds (P : Nat → Prop) (s : BlockState) : Prop :=
  ∃ k, 0 < k ∧ P k ∧ evalOp i s = some ⟨fun _ => k⟩

private theorem body_step (s : BlockState) (k : Nat) (h : evalOp i s = some ⟨fun _ => k⟩) :
    ∃ t, stepStmts [.assign .nat [] "i" (.mul .nat .nil i (.constNat 2))] s = some t ∧
      evalOp i t = some ⟨fun _ => k * 2⟩ := by
  refine ⟨s.setReg "i" .nat [] ⟨fun _ => k * 2⟩, ?_, ?_⟩
  · have product : evalOp (.mul .nat .nil i (.constNat 2)) s = some ⟨fun _ => k * 2⟩ := by
      simp only [evalOp, h]
      rfl
    simp only [stepStmts, stepStmt, product]
    rfl
  · simp [i, evalOp]

/-- The loop ends with a value that is not below the bound. -/
theorem double_ends (n k : Nat) (hk : 0 < k) (s : BlockState)
    (h : evalOp i s = some ⟨fun _ => k⟩) :
    ∃ t m, stepStmt (double n) s = some t ∧ evalOp i t = some ⟨fun _ => m⟩ ∧ n ≤ m := by
  have cond : ∀ (s : BlockState) k, evalOp i s = some ⟨fun _ => k⟩ →
      evalOp (.lt .nat .nil i (.constNat n)) s = some ⟨fun _ => decide (k < n)⟩ := by
    intro s k h
    simp [evalOp, h]
    rfl
  obtain ⟨t, ht, ⟨m, _, _, hm⟩, v, hv, hf⟩ := stepWhile_ends (c := .lt .nat .nil i (.constNat n))
    (body := [.assign .nat [] "i" (.mul .nat .nil i (.constNat 2))])
    (holds fun _ => True) (fun s => n - ((evalOp i s).map fun v => v.data PUnit.unit).getD 0)
    (by
      rintro s ⟨k, hk, -, h⟩
      refine ⟨_, cond s k h, fun hlt => ?_⟩
      obtain ⟨t, ht, hv⟩ := body_step s k h
      have hlt : k < n := by simpa using hlt
      refine ⟨t, ht, ⟨k * 2, by omega, trivial, hv⟩, ?_⟩
      simp only [h, hv, Option.map_some, Option.getD_some]
      omega)
    ⟨k, hk, trivial, h⟩
  refine ⟨t, m, ht, hm, ?_⟩
  obtain rfl := Option.some_inj.mp ((cond t m hm).symm.trans hv)
  simpa using hf

/-- A loop whose condition stays true has no result. -/
theorem endless (s : BlockState) : stepStmt (.whileLoop (.constBool true) []) s = none := by
  cases h : stepStmt (.whileLoop (.constBool true) []) s with
  | none => rfl
  | some t =>
      obtain ⟨-, v, hv, hf⟩ := stepWhile_inv (fun _ => True) (fun _ _ _ _ _ _ _ => trivial) trivial h
      simp only [evalOp, Option.some.injEq] at hv
      subst hv
      simp at hf

/-- It is safe all the same. -/
theorem endless_safe (bounds : RegionBounds) (s : BlockState) :
    Stmt.TraceSafe bounds (.whileLoop (.constBool true) []) s :=
  Stmt.whileTraceSafe_inv bounds (fun _ => True)
    (fun _ _ => ⟨by simp [Op.SafeAt], fun _ _ _ => ⟨by simp [Stmt.TraceSafeList], fun _ _ => trivial⟩⟩)
    trivial

end VeriTile.Tests.WhileRules
