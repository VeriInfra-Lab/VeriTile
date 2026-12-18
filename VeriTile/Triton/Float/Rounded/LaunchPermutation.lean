import VeriTile.Triton.Float.Rounded.StrictLaunches

/-! Recover the actual order of a launch from an injective observable program
identifier, without assuming either side chose the listed order. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

/-- Every allowed serialization of a launch whose program data is mapped from
IDs determines a permutation of those IDs. The supplied reader recovers the
ID from the actual `LaunchProgram`; the full invocation data is retained. -/
theorem serialization_mapped {ι : Type} (k : ComputeKernel) (ids : List ι)
    (program : ι → LaunchProgram) (identify : LaunchProgram → ι)
    (inverse : Function.LeftInverse identify program)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k, ids.map program⟩] order) :
    ∃ actual : List ι, actual.Perm ids ∧ order = actual.map (fun i => (k,program i)) := by
  obtain ⟨ps,perm,rfl⟩ := (serialization_launch _ _).mp h
  let actual := ps.map identify
  have hperm : actual.Perm ids := by
    have hm := perm.map identify
    have eq : (ids.map program).map identify=ids := by
      rw [List.map_map]
      have e : identify ∘ program=id := funext inverse
      rw [e,List.map_id]
    rw [eq] at hm
    exact hm
  have eq : actual.map program=ps := by
    rw [List.map_map]
    calc
      ps.map (program ∘ identify) = ps.map id := by
        apply List.map_congr_left
        intro g hg
        obtain ⟨i,_,rfl⟩ := List.mem_map.mp (perm.subset hg)
        exact congrArg program (inverse i)
      _ = ps := List.map_id _
  refine ⟨actual,hperm,?_⟩
  calc
    ps.map (fun g => (k,g)) = (actual.map program).map (fun g => (k,g)) := congrArg (List.map (fun g => (k,g))) eq.symm
    _ = actual.map (fun i => (k,program i)) := by simp [List.map_map,Function.comp_def]
#axiomsClean serialization_mapped
end
end VeriTile.Bench.RoundedExt
