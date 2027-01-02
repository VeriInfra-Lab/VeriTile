import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit

/-! Transport execution and access safety between interpreters that agree on
each reached iteration. Neither backend is replaced in the conclusion. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural Safety
noncomputable section
variable {α : Type} [Inhabited α]

theorem rangeInt_backend_congruence (A B : Algebra α)
    (idx : RegName) (start stop : Int) (stride : Nat) (code : List ComputeStmt)
    (runs : ∀ s, run A code s = run B code s)
    (safe : ∀ bounds s, traceSafeList A bounds code s ↔ traceSafeList B bounds code s)
    (initial : State α) :
    rangeInt A idx start stop stride code initial = rangeInt B idx start stop stride code initial ∧
      ∀ bounds, rangeIntSafe A bounds idx start stop stride code initial ↔ rangeIntSafe B bounds idx start stop stride code initial := by
  induction start using (measure (fun i : Int => (stop-i).toNat)).wf.induction generalizing initial with
  | h cur ih =>
    by_cases zero : cur < stop ∧ stride = 0
    · simp [rangeInt,rangeIntSafe_unfold,zero]
    by_cases inside : cur < stop
    · have moves : ¬ stride = 0 := fun h => zero ⟨inside, h⟩
      have less : (stop-(cur+stride : Int)).toNat < (stop-cur).toNat := by omega
      have next := ih (cur+stride) less
      constructor
      · rw [rangeInt,rangeInt]
        simp only [moves,and_false,ite_false,inside,ite_true,runs]
        cases h : run B code (initial.setReg idx .int [] (fun _=>cur)) with
        | none => rfl
        | some t => exact (next t).1
      · intro bounds
        rw [rangeIntSafe_unfold,rangeIntSafe_unfold]
        simp only [moves,and_false,ite_false,inside,ite_true,runs,safe]
        cases h : run B code (initial.setReg idx .int [] (fun _=>cur)) with
        | none => rfl
        | some t => exact and_congr Iff.rfl ((next t).2 bounds)
    · simp [rangeInt,rangeIntSafe_unfold,zero,inside]

theorem range_backend_congruence (A B : Algebra α)
    (idx : RegName) (start stop stride : Nat) (code : List ComputeStmt)
    (runs : ∀ s, run A code s = run B code s)
    (safe : ∀ bounds s, traceSafeList A bounds code s ↔ traceSafeList B bounds code s)
    (initial : State α) :
    range A idx start stop stride code initial = range B idx start stop stride code initial ∧
      ∀ bounds, rangeSafe A bounds idx start stop stride code initial ↔ rangeSafe B bounds idx start stop stride code initial := by
  induction start using (measure (fun i : Nat => stop-i)).wf.induction generalizing initial with
  | h cur ih =>
    by_cases zero : cur < stop ∧ stride = 0
    · simp [range,rangeSafe_unfold,zero]
    by_cases inside : cur < stop
    · have moves : ¬ stride = 0 := fun h => zero ⟨inside, h⟩
      have less : stop-(cur+stride) < stop-cur := by omega
      have next := ih (cur+stride) less
      constructor
      · rw [range,range]
        simp only [moves,and_false,ite_false,inside,ite_true,runs]
        cases h : run B code (initial.setReg idx .nat [] (fun _=>cur)) with
        | none => rfl
        | some t => exact (next t).1
      · intro bounds
        rw [rangeSafe_unfold,rangeSafe_unfold]
        simp only [moves,and_false,ite_false,inside,ite_true,runs,safe]
        cases h : run B code (initial.setReg idx .nat [] (fun _=>cur)) with
        | none => rfl
        | some t => exact and_congr Iff.rfl ((next t).2 bounds)
    · simp [range,rangeSafe_unfold,zero,inside]

theorem append_backend_congruence (A B : Algebra α) (a b : List ComputeStmt)
    (ra : ∀ s, run A a s = run B a s) (rb : ∀ s, run A b s = run B b s)
    (sa : ∀ bounds s, traceSafeList A bounds a s ↔ traceSafeList B bounds a s)
    (sb : ∀ bounds s, traceSafeList A bounds b s ↔ traceSafeList B bounds b s)
    (s : State α) :
    run A (a++b) s = run B (a++b) s ∧
      ∀ bounds, traceSafeList A bounds (a++b) s ↔ traceSafeList B bounds (a++b) s := by
  constructor
  · rw [run_append,run_append,ra]
    cases h : run B a s <;> simp [rb]
  · intro bounds
    rw [traceSafeList_append,traceSafeList_append,ra,sa]
    exact and_congr Iff.rfl (forall_congr' fun t=>imp_congr_right fun _=>sb bounds t)

#axiomsClean rangeInt_backend_congruence
#axiomsClean range_backend_congruence
#axiomsClean append_backend_congruence
end
end VeriTile.Bench.RoundedExt
