import VeriTile.Triton.Float.ProgramIO
import VeriTile.Meta.StatementAudit

/-! Compose actual invocations in any order. A local postcondition gives
complete writes and the outside frame for each successful invocation, plus
preservation of a shared read invariant. Compatible overlapping writes
may be admitted; disjoint writers are the usual special case. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

theorem schedule_writes {ι α : Type} [Inhabited α]
    (job : ι → Invocation α) (valid : ι → Prop) (reads : State α → Prop)
    (writes : ι → RegionName → Nat → Prop) (value : ι → RegionName → Nat → Cell α)
    (consistent : ∀ i j, valid i → valid j → ∀ r o, writes i r o → writes j r o → value i r o = value j r o)
    (localRun : ∀ i, valid i → ∀ s, reads s → ∃ t, (job i).run s = some t ∧ reads t ∧
      (∀ r o, writes i r o → t.mem r o = value i r o) ∧
      (∀ r o, ¬writes i r o → t.mem r o = s.mem r o))
    (ids : List ι) (legal : ∀ i∈ids, valid i) (initial : State α) (hread : reads initial) :
    ∃ final, runSchedule (ids.map job) initial = some final ∧ reads final ∧
      (∀ i∈ids, ∀ r o, writes i r o → final.mem r o = value i r o) ∧
      (∀ r o, (∀ i∈ids, ¬writes i r o) → final.mem r o = initial.mem r o) := by
  induction ids generalizing initial with
  | nil => exact ⟨initial,rfl,hread,by simp,by intros; rfl⟩
  | cons i is ih =>
    have hi := legal i (by simp)
    have leg : ∀ j∈is, valid j := fun j hj=>legal j (by simp [hj])
    obtain ⟨t,ran,readT,writeT,frameT⟩ := localRun i hi initial hread
    obtain ⟨u,rest,readU,writeU,frameU⟩ := ih leg t readT
    refine ⟨u,by simp only [List.map_cons,runSchedule,ran,Option.bind_some,rest],readU,?_,?_⟩
    · intro j hj r o hwrite
      rcases List.mem_cons.mp hj with eq|hj
      · subst j
        by_cases hit : ∃ j∈is, writes j r o
        · obtain ⟨j,hj,hw⟩ := hit
          exact (writeU j hj r o hw).trans (consistent j i (leg j hj) hi r o hw hwrite)
        · exact (frameU r o (fun j hj h=>hit ⟨j,hj,h⟩)).trans (writeT r o hwrite)
      · exact writeU j hj r o hwrite
    · intro r o outside
      exact (frameU r o (fun j hj=>outside j (by simp [hj]))).trans
        (frameT r o (outside i (by simp)))

#axiomsClean schedule_writes
end
end VeriTile.Bench.RoundedExt
