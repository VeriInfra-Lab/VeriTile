import bench.examples.FlatVectorAdd.Proofs.FPProblem
import bench.examples.FlatVectorAdd.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.ScatterMemory

namespace VeriTile.Bench.Examples.FlatVectorAdd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

variable {pid : Nat}

private def leftExecution (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, flat_vector_addKernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, ComputeDType.eraseDType, hB, hB']
  rfl

private def rightExecution (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (optimizedKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [optimizedKernel, flat_vector_add_commutedKernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, ComputeDType.eraseDType, hB, hB']
  rfl

private theorem no_overflow (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (hn : n < 2147483648) (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow M (originalKernel n B) s ∧ NoOverflow M (optimizedKernel n B) s := by
  obtain ⟨h1, h2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor <;>
    structural_no_overflow [originalKernel, flat_vector_addKernel, optimizedKernel, flat_vector_add_commutedKernel, hB, hB']

private theorem sameMemory (M : Algebra Ext) [M.ExactInt] (good : MaskedBinaryAdd.Good M) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    (leftExecution M n B hB hB' s).val.mem = (rightExecution M n B hB hB' s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, State.masked_scatter_memory, State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * B + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good]
  · simp only [hi, ↓reduceIte]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (n B : Nat) (bounds : RegionName → Nat) (s : State Ext)
    (hx : ∀ i : Fin B, s.pids 0 * B + i.val < n → s.pids 0 * B + i.val < bounds "x")
    (hy : ∀ i : Fin B, s.pids 0 * B + i.val < n → s.pids 0 * B + i.val < bounds "y")
    (ho : ∀ i : Fin B, s.pids 0 * B + i.val < n → s.pids 0 * B + i.val < bounds "out") :
    TraceSafe M bounds (originalKernel n B) s ∧ TraceSafe M bounds (optimizedKernel n B) s := by
  constructor <;>
    simp [TraceSafe, originalKernel, flat_vector_addKernel, optimizedKernel, flat_vector_add_commutedKernel, ComputeKernel.surfaceBody,
      Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
      Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
      natLt, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex]
  all_goals exact ⟨hx, hy, ho⟩

private theorem frame_left (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext)
    (vals : (IO.FP.io Ext n B (s.pids 0)).Inputs) :
    (IO.FP.io Ext n B (s.pids 0)).Frame vals s (leftExecution M n B hB hB' s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = "out"
  · right
    intro i _ hi
    have hf := (outside.1 (0 : Fin 1) i (by rw [← linearIndex_flat i] at hi; exact hi)).resolve_left
      (not_not_intro h)
    rw [← linearIndex_flat i]
    exact hf
  · exact Or.inl h

/-- Triton compiles the original only when the block length is a power of two
within the tensor size limit, and then compiles the candidate. -/
theorem sizes (n B : Nat) (h : (originalKernel n B).StandardSizes) :
    (optimizedKernel n B).StandardSizes ∧ BlockSize B ∧ n < 2147483648 := by
  obtain ⟨h, c⟩ := h
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · simpa [originalKernel, flat_vector_addKernel, optimizedKernel, flat_vector_add_commutedKernel] using h
  · simpa [originalKernel, flat_vector_addKernel, optimizedKernel, flat_vector_add_commutedKernel] using c
  · have h' : B.isPowerOfTwo ∧ B ≤ 1048576 := by simpa [originalKernel, flat_vector_addKernel] using h
    exact ⟨h'.1, h'.2⟩
  · have c' : n ≤ 2147483647 := by
      simp [originalKernel, flat_vector_addKernel] at c
      omega
    omega

/-- The two kernels agree for every backend whose addition commutes. The bound
input cells are not needed: commutation holds on all `Ext` values. -/
theorem agree (M : Algebra Ext) [M.ExactInt] (good : MaskedBinaryAdd.Good M) (n B : Nat) (hB : BlockSize B) (hn : n < 2147483648)
    (vals : (IO.FP.io Ext n B pid).Inputs) (launches : List KernelLaunch)
    (launch : StandardLaunch (IO.FP.io Ext n B pid) vals launches) (bounds : RegionName → Nat)
    (inb : (IO.FP.io Ext n B pid).InBounds bounds vals) (s : State Ext) (hs : s.pids = axis0 pid) :
    KernelsAgree M (IO.FP.io Ext n B pid) vals bounds (originalKernel n B) (optimizedKernel n B) s := by
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have hw : s.pids 0 * B + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.write (0 : Fin 1) (i, ())
  have safe := both_safe M n B bounds s
    (fun i hi => by
      rw [← linearIndex_flat (i, ())] at hi ⊢
      exact inb.2.1 (0 : Fin 2) (i, ()) hi)
    (fun i hi => by
      rw [← linearIndex_flat (i, ())] at hi ⊢
      exact inb.2.1 (1 : Fin 2) (i, ()) hi)
    (fun i hi => by
      rw [← linearIndex_flat (i, ())] at hi ⊢
      exact inb.2.2.1 (0 : Fin 1) (i, ()) hi)
  have no := no_overflow M n B hB.pow hB.le hn s hw
  have mem := sameMemory M good n B hB.pow hB.le s
  have frame := frame_left M n B hB.pow hB.le s vals
  refine ⟨no.1, no.2, safe.1, safe.2, _, _, (leftExecution M n B hB.pow hB.le s).property,
    (rightExecution M n B hB.pow hB.le s).property, fun o j _ => by rw [mem], frame, ?_⟩
  intro r o h
  rw [← mem]; exact frame r o h

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (n B : Nat) (hB : BlockSize B) (hn : n < 2147483648) : (original n B).HasStandardLaunch := by
  have hB' := hB.le
  refine (original n B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 2 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, originalKernel, flat_vector_addKernel, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 2 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k; exact flat_lt j
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (n B : Nat) (M : TritonConfig) (R : Rules) : original n B ≡[M, R] candidate n B :=
  of_kernels M R rfl rfl rfl (fun h => (sizes n B h).1)
    fun r _ plans _ vals _ _ launch size bounds inb s hs _ =>
      agree _ (MaskedBinaryAdd.roundedGood r plans) n B (sizes n B size).2.1 (sizes n B size).2.2 vals _ launch bounds inb s hs

#axiomsClean legal_inputs
#axiomsClean agree
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FlatVectorAdd.RoundedFP
