import bench.examples.HyperConnectionsDepth.Proofs.RoundedScalar
import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixComplete

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem equivalence_proof (tau : ℝ) (R : Rules) : original tau ≡[R] candidate tau :=
  complete_scalar tau R

#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem equivalence_proof (S T D I : Nat) (tau : ℝ) (hShape : MatrixCorrect.MatrixShapes S T D)
    (R : Rules) : original S T D I tau ≡[R] candidate S T D I tau :=
  complete_matrix S T D I tau hShape R

#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
