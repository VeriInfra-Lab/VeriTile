import Lean

/-!
The simp set `shapes` collects the steps that decide `Kernel.ShapesValid` and
`ComputeKernel.ShapesValid` (`VeriTile.Triton.Semantics.ShapeValid`). They are
also in the default simp set; `simp only [shapes, …]` adds them to a
restricted call.
-/

register_simp_attr shapes
