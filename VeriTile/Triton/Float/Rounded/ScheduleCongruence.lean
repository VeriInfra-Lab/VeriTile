import VeriTile.Triton.Float.Rounded.LaunchPermutation

/-! Pointwise invocation congruence transfers both execution and access safety
through the actual selected order. It does not establish order independence:
permutation-invariant readback is a separate obligation of the public bridge. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural

theorem schedule_congruence {ι α : Type} [Inhabited α] (left right : ι → Invocation α)
    (same : ∀ i s, (left i).run s = (right i).run s)
    (safe : ∀ i s bounds, (left i).Safe bounds s ↔ (right i).Safe bounds s)
    (ids : List ι) (s : State α) :
    runSchedule (ids.map left) s = runSchedule (ids.map right) s ∧
    ∀ bounds, ScheduleSafe bounds (ids.map left) s ↔ ScheduleSafe bounds (ids.map right) s := by
  induction ids generalizing s with
  | nil => exact ⟨rfl,fun _ => Iff.rfl⟩
  | cons i ids ih =>
    constructor
    · simp only [List.map_cons,runSchedule,same]
      congr 1
      funext t
      exact (ih t).1
    · intro bounds
      simp only [List.map_cons,ScheduleSafe,safe,same]
      exact and_congr Iff.rfl (forall_congr' fun t => imp_congr_right fun _ => (ih t).2 bounds)
#axiomsClean schedule_congruence
end VeriTile.Bench.RoundedExt
