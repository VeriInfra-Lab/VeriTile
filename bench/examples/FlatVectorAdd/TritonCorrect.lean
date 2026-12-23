import bench.examples.FlatVectorAdd.IO
import bench.examples.FlatVectorAdd.Proofs.TritonInt
import VeriTile.Examples.ErasedProjection
import VeriTile.Meta.StatementAudit

/-! FlatVectorAdd's correctness in Triton 3.7.1's integer semantics.

Both kernels (`x + y` and the commuted `y + x`) compute
`offsets = pid * blockSize + tl.arange(0, blockSize)` in int32 for every
lane, then mask the lanes with `offsets < nElements`. With `debug=False` an
overflow wraps and with `debug=True` it traps. The contracts below fix a
launch grid `g` with `g * B ≤ 2^31`, so every offset is an int32 value, and
state the same result under `triton R` (`debug=False`) and `tritonDebug R`
(`debug=True`). They are about the type-erased kernels, with the output read
as reals; the fp32 rounding is not part of them. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

/-- `addMaskedIO` on the type-erased kernel, launched on a grid of `g`
programs. -/
def addMaskedGridIO (B n g : Nat) : MaskedKernelIO₂ :=
  { addMaskedIO B n with
    kernel := (flat_vector_addKernel "x" "y" "out" B n).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem flat_add_strict (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (addMaskedGridIO B n g).ImplementsR (MachineModel.strict R) .real
      (fun xs ys i => xs i + ys i) := by
  have hpid : ∀ p, (∀ g', (addMaskedGridIO B n g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine MaskedKernelIO₂.ImplementsR.intro_grid _ (flat_add_erased_flattenOk B n) ?_ ?_
  · intro bounds s hg hx hy ho _
    exact flat_add_traceSafe_strict B n R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg _ hx hy
    obtain ⟨s1, he, hv, hf⟩ := flat_add_strict_run B n hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j hj => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [addMaskedGridIO, addMaskedIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j hj | simpa using hv j hj

/-- FlatVectorAdd under Triton 3.7.1's default integer semantics
(`debug=False`). -/
theorem flat_add_triton (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    addMaskedGridIO B n g ⊨[triton R, .real] fun xs ys i => xs i + ys i :=
  (flat_add_strict B n g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
theorem flat_add_triton_debug (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    addMaskedGridIO B n g ⊨[MachineModel.tritonDebug R, .real] fun xs ys i => xs i + ys i :=
  MaskedKernelIO₂.ImplementsR.of_strict _ (flat_add_strict B n g hBlock hBlock' hgrid R)
    IntMode.trap

/-- `optimizedIO` on the type-erased commuted kernel, launched on a grid of `g`
programs. -/
def optimizedGridIO (B n g : Nat) : MaskedKernelIO₂ :=
  { optimizedIO B n with
    kernel := (flat_vector_add_commutedKernel "x" "y" "out" B n).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem flat_add_commuted_strict (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (optimizedGridIO B n g).ImplementsR (MachineModel.strict R) .real
      (fun xs ys i => xs i + ys i) := by
  have hpid : ∀ p, (∀ g', (optimizedGridIO B n g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine MaskedKernelIO₂.ImplementsR.intro_grid _ (flat_add_commuted_erased_flattenOk B n) ?_ ?_
  · intro bounds s hg hx hy ho _
    exact flat_add_commuted_traceSafe_strict B n R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg _ hx hy
    obtain ⟨s1, he, hv, hf⟩ := flat_add_commuted_strict_run B n hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j hj => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [optimizedGridIO, addMaskedIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j hj | simpa using hv j hj

/-- The commuted FlatVectorAdd (`y + x`) under Triton 3.7.1's default integer semantics
(`debug=False`). -/
theorem flat_add_commuted_triton (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B n g ⊨[triton R, .real] fun xs ys i => xs i + ys i :=
  (flat_add_commuted_strict B n g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
theorem flat_add_commuted_triton_debug (B n g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B n g ⊨[MachineModel.tritonDebug R, .real] fun xs ys i => xs i + ys i :=
  MaskedKernelIO₂.ImplementsR.of_strict _ (flat_add_commuted_strict B n g hBlock hBlock' hgrid R)
    IntMode.trap

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FlatVectorAdd
