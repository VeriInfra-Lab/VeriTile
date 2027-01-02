import VeriTile.Triton.Float.Rounded.LaunchPermutation
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

/-- Recover labels on the legal identifier list; no inverse or injection outside
that finite domain is required (e.g. a capped or grouped two-axis grid). -/
theorem serialization_mapped_on {ι : Type} (k : ComputeKernel) (ids : List ι)
    (program : ι → LaunchProgram) (identify : LaunchProgram → ι)
    (inverse : ∀ i∈ids, identify (program i)=i)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k,ids.map program⟩] order) :
    ∃ actual : List ι, actual.Perm ids ∧ order = actual.map (fun i => (k,program i)) := by
  obtain ⟨ps,perm,rfl⟩ := (serialization_launch _ _).mp h
  let actual := ps.map identify
  have hperm : actual.Perm ids := by
    have hm := perm.map identify
    have eq : (ids.map program).map identify=ids := by
      rw [List.map_map]
      calc
        ids.map (identify ∘ program)=ids.map id := List.map_congr_left (fun i hi=>inverse i hi)
        _=ids := List.map_id _
    rw [eq] at hm
    exact hm
  have eq : actual.map program=ps := by
    rw [List.map_map]
    calc
      ps.map (program ∘ identify) = ps.map id := by
        apply List.map_congr_left
        intro g hg
        obtain ⟨i,hi,rfl⟩ := List.mem_map.mp (perm.subset hg)
        exact congrArg program (inverse i hi)
      _=ps := List.map_id _
  refine ⟨actual,hperm,?_⟩
  calc
    ps.map (fun g => (k,g)) = (actual.map program).map (fun g => (k,g)) := congrArg (List.map (fun g => (k,g))) eq.symm
    _ = actual.map (fun i => (k,program i)) := by simp [List.map_map,Function.comp_def]

/-- An injective observation only on scheduled identifiers suffices, including
the empty-domain case. Piecewise index mappings can collide outside the legal
grid without imposing an artificial global inverse. -/
theorem serialization_mapped_injective_on {ι : Type} (k : ComputeKernel) (ids : List ι)
    (program : ι → LaunchProgram)
    (inj : ∀ i∈ids,∀ j∈ids,program i=program j → i=j)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k,ids.map program⟩] order) :
    ∃ actual : List ι, actual.Perm ids ∧ order=actual.map (fun i=>(k,program i)) := by
  classical
  cases ids with
  | nil =>
    obtain ⟨ps,perm,rfl⟩ := (serialization_launch _ _).mp h
    have e : ps=[] := List.perm_nil.mp perm
    subst ps
    exact ⟨[],List.Perm.refl _,rfl⟩
  | cons a rest =>
    let identify (g : LaunchProgram) := if h : ∃ i∈a::rest,program i=g then Classical.choose h else a
    apply serialization_mapped_on k (a::rest) program identify _ order h
    intro i hi
    have ex : ∃ j∈a::rest,program j=program i := ⟨i,hi,rfl⟩
    simp only [identify,dite_eq_left ex]
    exact inj _ (Classical.choose_spec ex).1 i hi (Classical.choose_spec ex).2

#axiomsClean serialization_mapped_on
#axiomsClean serialization_mapped_injective_on
end
end VeriTile.Bench.RoundedExt
