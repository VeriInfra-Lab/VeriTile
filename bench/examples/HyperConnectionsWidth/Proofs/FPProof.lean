import bench.examples.HyperConnectionsWidth.Proofs.RoundedScalar
import bench.examples.HyperConnectionsWidth.Proofs.RoundedMatrixSites

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem equivalence_proof (tau : ℝ) (M : TritonConfig) (R : Rules) :
    original tau ≡[M, R] candidate tau :=
  complete_scalar tau M R

#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
