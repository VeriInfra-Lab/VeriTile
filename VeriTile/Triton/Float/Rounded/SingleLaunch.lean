import VeriTile.Triton.Float.ProgramEquivalenceSyntax

/-! One single-program launch of one kernel on one backend, observed cell by
cell. A strict proof compares two such launches on every backend and for every
input set. -/
namespace VeriTile.Bench.SingleLaunch
open VeriTile Triton FP.Structural
noncomputable section

/-- One single-program launch of `kernel` on `M`, for the inputs `allowed`
admits. -/
def single {α : Type} {io : ProgramIO α α} (kernel : ComputeKernel) (M : Algebra α)
    (allowed : io.Inputs → Prop) : ProgramIO.Implementation io allowed .exactCells where
  schedule := fun _ => [{ kernel := kernel, backend := M, pids := fun _ => 0 }]
  observe := fun _ _ => id

end
end VeriTile.Bench.SingleLaunch
