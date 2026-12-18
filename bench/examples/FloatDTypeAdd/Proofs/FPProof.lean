import bench.examples.FloatDTypeAdd.Proofs.FPProblem
import bench.examples.FloatDTypeAdd.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.ScatterMemory

namespace VeriTile.Bench.Examples.FloatDTypeAdd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def leftExecution (M : Algebra Ext) (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, float_addKernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType, hBlock, hBlock']
  rfl

private def rightExecution (M : Algebra Ext) (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (optimizedKernel B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [optimizedKernel, float_add_commutedKernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType, hBlock, hBlock']
  rfl

private theorem sameMemory (M : Algebra Ext) (good : MaskedBinaryAdd.Good M) (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    (leftExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).val.mem = (rightExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    FP.SiluExpansion.scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  rw [good]

private theorem safe_left (M : Algebra Ext) (B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < bounds "x")
    (hy : ∀ i : Fin B, i.val < bounds "y")
    (ho : ∀ i : Fin B, i.val < bounds "out") :
    Safety.traceSafeList M bounds (originalKernel B).surfaceBody s := by
  simp [originalKernel, float_addKernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem safe_right (M : Algebra Ext) (B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < bounds "x")
    (hy : ∀ i : Fin B, i.val < bounds "y")
    (ho : ∀ i : Fin B, i.val < bounds "out") :
    Safety.traceSafeList M bounds (optimizedKernel B).surfaceBody s := by
  simp [optimizedKernel, float_add_commutedKernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem frame_left (M : Algebra Ext) (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext B).Inputs) :
    (IO.FP.io Ext B).Frame vals s (leftExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.scatter_frame
  by_cases h : r = "out"
  · right
    intro i _
    let k : Fin (IO.FP.io Ext B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext B).outputMask k vals i := trivial
    have hf := outside.1 k i hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [B] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

theorem agree (M : Algebra Ext) (good : MaskedBinaryAdd.Good M) (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (allowed : (IO.FP.io Ext B).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (originalKernel B) M (fun v => IO.FP.admissible B v ∧ allowed v))
      (single (optimizedKernel B) M (fun v => IO.FP.admissible B v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext B).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin B, i.val < bounds "x" := by
    intro i
    let k : Fin (IO.FP.io Ext B).inputs.length := ⟨0, by change 0 < 2; decide⟩
    have hm : (IO.FP.io Ext B).inputMask k vals (i,PUnit.unit) := trivial
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "x" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have hy : ∀ i : Fin B, i.val < bounds "y" := by
    intro i
    let k : Fin (IO.FP.io Ext B).inputs.length := ⟨1, by change 1 < 2; decide⟩
    have hm : (IO.FP.io Ext B).inputMask k vals (i,PUnit.unit) := trivial
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "y" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin B, i.val < bounds "out" := by
    intro i
    let k : Fin (IO.FP.io Ext B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext B).outputMask k vals (i,PUnit.unit) := trivial
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "out" at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).val
  let b := (rightExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).val
  have mem : a.mem = b.mem := sameMemory (hBlock := hBlock) (hBlock' := hBlock') M good B s
  have frame : (IO.FP.io Ext B).Frame vals initial a := frame_left (hBlock := hBlock) (hBlock' := hBlock') M B s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := originalKernel B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M B bounds s pid hx hy ho
  · change ScheduleSafe bounds [{ kernel := optimizedKernel B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M B bounds s pid hx hy ho
  · change runSchedule [{ kernel := originalKernel B, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).property
  · change runSchedule [{ kernel := optimizedKernel B, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution (hBlock := hBlock) (hBlock' := hBlock') M B s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

/-- A real whole-table backend and actual legal zero inputs for every shape. -/
theorem legal_inputs (B : Nat) :
    ∃ (r : Rounding), AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext B).Inputs,
      IO.FP.admissible B vals ∧ StandardInputs (IO.FP.io Ext B) vals ∧
      ∃ bounds s, (IO.FP.io Ext B).InBounds bounds vals ∧ (IO.FP.io Ext B).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext B).Inputs := fun i _ => defaultValue (IO.FP.io Ext B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext B).buffers then B else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i <;>
        (change TileShape.linearIndex [B] j < B
         simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt)
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [B] j < B
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

/-- The bound input cells are not needed for this rewrite: commutation holds on all Ext values,
including non-finite values and inactive lanes. The actual stores and frame are proved above. -/
theorem equivalence_proof (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : Rules) : original B ≡[R] candidate B := by
  apply RoundedKernelPair.of_strict_on R.assumptions (original B) (candidate B) rfl rfl rfl
    MaskedBinaryAdd.Good MaskedBinaryAdd.roundedGood
  intro M good allowed
  exact agree (hBlock := hBlock) (hBlock' := hBlock') M good B allowed

#axiomsClean legal_inputs
#axiomsClean agree
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FloatDTypeAdd.RoundedFP
