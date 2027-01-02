import VeriTile.Triton.Float.Rounded.BackendCongruence
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural Safety
noncomputable section
variable {α : Type} [Inhabited α]
/-- Counted loop specialization: an unchanged body is executed in each
actual successor state. -/
theorem loop_backend_congruence (A B : Algebra α)
    (idx : RegName) (start stop : Nat) (code : List ComputeStmt)
    (runs : ∀ s, run A code s = run B code s)
    (safe : ∀ bounds s, traceSafeList A bounds code s ↔ traceSafeList B bounds code s)
    (initial : State α) :
    loop A idx start stop code initial=loop B idx start stop code initial ∧
      ∀ bounds, loopSafe A bounds idx start stop code initial ↔ loopSafe B bounds idx start stop code initial := by
  induction start using (measure (fun i : Nat=>stop-i)).wf.induction generalizing initial with
  | h cur ih =>
    by_cases inside : cur<stop
    · have less : stop-(cur+1)<stop-cur := by omega
      have next := ih (cur+1) less
      constructor
      · rw [loop,loop]
        simp only [inside,ite_true,runs]
        cases h : run B code (initial.setReg idx .nat [] (fun _=>cur)) with
        | none => rfl
        | some t => exact (next t).1
      · intro bounds
        rw [loopSafe_unfold,loopSafe_unfold]
        simp only [inside,ite_true,runs,safe]
        cases h : run B code (initial.setReg idx .nat [] (fun _=>cur)) with
        | none => rfl
        | some t => exact and_congr Iff.rfl ((next t).2 bounds)
    · simp [loop,loopSafe_unfold,inside]

/-- A single counted-loop statement, lifted as a list for composition. -/
theorem counted_loop_backend_congruence (A B : Algebra α)
    (idx : RegName) (stop : Nat) (code : List ComputeStmt)
    (runs : ∀ s, run A code s = run B code s)
    (safe : ∀ bounds s, traceSafeList A bounds code s ↔ traceSafeList B bounds code s)
    (initial : State α) :
    run A [.forLoop idx stop code] initial=run B [.forLoop idx stop code] initial ∧
      ∀ bounds, traceSafeList A bounds [.forLoop idx stop code] initial ↔ traceSafeList B bounds [.forLoop idx stop code] initial := by
  have h := loop_backend_congruence A B idx 0 stop code runs safe initial
  constructor
  · simp only [run,step,h.1]
  · intro bounds
    simp only [traceSafeList_unfold,stepSafe_unfold,step,h.1,h.2 bounds]
#axiomsClean loop_backend_congruence
#axiomsClean counted_loop_backend_congruence
end
end VeriTile.Bench.RoundedExt
