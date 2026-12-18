import VeriTile.Triton.Float.Rounded.LaunchPermutation
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section
/-- An injective schedule descriptor determines its identifier permutation,
including the empty case where there need not exist any identifier. -/
theorem serialization_mapped_injective {ι : Type} (k : ComputeKernel) (ids : List ι)
    (program : ι → LaunchProgram) (injective : Function.Injective program)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k,ids.map program⟩] order) :
    ∃ actual : List ι, actual.Perm ids ∧ order=actual.map (fun i => (k,program i)) := by
  classical
  cases ids with
  | nil =>
    obtain ⟨ps,perm,rfl⟩ := (serialization_launch _ _).mp h
    have e : ps=[] := List.perm_nil.mp perm
    subst ps
    exact ⟨[],List.Perm.refl _,rfl⟩
  | cons a rest =>
    letI : Nonempty ι := ⟨a⟩
    exact serialization_mapped k (a::rest) program (Function.invFun program)
      (Function.leftInverse_invFun injective) order h
#axiomsClean serialization_mapped_injective
end
end VeriTile.Bench.RoundedExt
