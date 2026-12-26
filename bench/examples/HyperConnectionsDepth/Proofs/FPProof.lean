import bench.examples.HyperConnectionsDepth.Proofs.RoundedScalar
import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixComplete

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem equivalence_proof (tau : ℝ) (M : TritonConfig) (R : Rules) :
    original tau ≡[M, R] candidate tau :=
  complete_scalar tau M R

#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem equivalence_proof (S T D I : Nat) (tau : ℝ) (M : TritonConfig) (R : Rules) :
    original S T D I tau ≡[M, R] candidate S T D I tau :=
  complete_matrix S T D I tau M R

#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
