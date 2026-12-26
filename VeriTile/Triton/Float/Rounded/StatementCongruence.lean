import VeriTile.Triton.Float.Rounded.BackendCongruence

/-! Reuse source-level execution and trace-safety correspondence established
for individual statements, including dynamic natural-number loop headers.
The statements compare complete actual states, not projected numerical values. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section
variable {α : Type} [Inhabited α]

/-- The same code has equal executions (including failure) and safety on two
interpreters. -/
def BackendCongruent (A B : Algebra α) (code : List ComputeStmt) : Prop :=
  ∀ s, run A code s=run B code s ∧
    ∀ bounds,Safety.traceSafeList A bounds code s ↔ Safety.traceSafeList B bounds code s

theorem list_backend_congruence_of_steps (A B : Algebra α) (code : List ComputeStmt)
    (steps : ∀ i : Fin code.length, ∀ s,step A code[i] s=step B code[i] s)
    (safe : ∀ i : Fin code.length, ∀ s bounds,Safety.stepSafe A bounds code[i] s ↔ Safety.stepSafe B bounds code[i] s) : BackendCongruent A B code := by
  have hstep : ∀ st∈code,∀ s,step A st s=step B st s := by
    intro st hm s
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hm
    exact steps ⟨i,hi⟩ s
  have hsafe : ∀ st∈code,∀ s bounds,Safety.stepSafe A bounds st s ↔ Safety.stepSafe B bounds st s := by
    intro st hm s bounds
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hm
    exact safe ⟨i,hi⟩ s bounds
  clear steps safe
  induction code with
  | nil=>intro s; simp [run,Safety.traceSafeList_nil]
  | cons st rest ih=>
    have next := ih (fun st hm=>hstep st (List.mem_cons_of_mem _ hm)) (fun st hm=>hsafe st (List.mem_cons_of_mem _ hm))
    intro s
    constructor
    · simp only [run,hstep st (List.mem_cons_self) s]
      cases hs : step B st s <;> simp [Option.bind,(next _).1]
    · intro bounds
      simp only [Safety.traceSafeList_cons,hstep st (List.mem_cons_self) s,hsafe st (List.mem_cons_self) s bounds]
      exact and_congr Iff.rfl (forall_congr' fun t=>imp_congr_right fun _=>(next t).2 bounds)

theorem dynamic_range_backend_congruence (A B : Algebra α) (idx : RegName) (start stop stride : Op .nat []) (body : List ComputeStmt)
    (hi : A.int = B.int) (h : BackendCongruent A B body)
    (he : ∀ s,evalOp A none start s=evalOp B none start s ∧ evalOp A none stop s=evalOp B none stop s ∧ evalOp A none stride s=evalOp B none stride s)
    (hs : ∀ bounds s,(Safety.safeOp A none bounds s start ↔ Safety.safeOp B none bounds s start) ∧
      (Safety.safeOp A none bounds s stop ↔ Safety.safeOp B none bounds s stop) ∧
      (Safety.safeOp A none bounds s stride ↔ Safety.safeOp B none bounds s stride)) :
    BackendCongruent A B [.forRangeDyn idx start stop stride body] := by
  intro s
  have h₀:=he s
  have loops (a b d : Nat) := range_backend_congruence A B idx a b d body
    (fun t=>(h t).1) (fun bounds t=>(h t).2 bounds) s
  constructor
  · simp only [run,step,h₀.1,h₀.2.1,h₀.2.2]
    cases h1 : evalOp B none start s <;> cases h2 : evalOp B none stop s <;> cases h3 : evalOp B none stride s <;>
      simp [Option.bind,hi,(loops _ _ _).1]
  · intro bounds
    have h₁:=hs bounds s
    simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,
      Safety.stepSafe_unfold,h₁.1,h₁.2.1,h₁.2.2,h₀.1,h₀.2.1,h₀.2.2]
    cases h1 : evalOp B none start s <;> cases h2 : evalOp B none stop s <;> cases h3 : evalOp B none stride s <;>
      simp [(loops _ _ _).2 bounds]

#axiomsClean list_backend_congruence_of_steps
#axiomsClean dynamic_range_backend_congruence
end
end VeriTile.Bench.RoundedExt
