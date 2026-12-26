import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixLoop
import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixTail
import bench.examples.HyperConnectionsDepth.Proofs.Shapes
namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def flatIndex {a b : Nat} (i : Fin a) (j : Fin b) : Fin (a*b) :=
  ⟨i.val*b+j.val,by have h:=i.isLt;have h':=j.isLt;nlinarith⟩

private theorem flat_cell {a b : Nat} (i : Fin a) (j : Fin b) :
    TileShape.linearIndex [a*b] (flatIndex i j, ()) = i.val*b+j.val := linearIndex_flat _

/-- Triton compiles the original only for these shapes, and then compiles both. -/
theorem sizes (S T D I : Nat) (tau : ℝ) (h : (matrixOriginal S T D I tau).StandardSizes) :
    MatrixCorrect.MatrixShapes S T D ∧ ∀ cand, (source cand S T D I tau).StandardSizes := by
  have shape : MatrixCorrect.MatrixShapes S T D := by
    have h := h.shapes
    simp [matrixOriginal, matrixKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis] at h
    rw [Nat.mul_comm T S] at h
    simp only [MatrixCorrect.MatrixShapes]
    tauto
  refine ⟨shape, fun cand => ⟨?_, ?_⟩⟩
  · cases cand
    · exact MatrixCorrect.matrixOriginal_computeShapesValid shape
    · exact MatrixCorrect.matrixOptimized_computeShapesValid shape
  · obtain ⟨-, -, -, -, hSD, hTD, -, -, -, hS, hT, hD⟩ := shape.facts
    have c := h.constants
    simp [matrixOriginal, matrixKernel, ComputeKernel.surfaceBody, NumericDType.mul] at c
    cases cand <;>
      simp [source, matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.surfaceBody,
        NumericDType.mul]
    all_goals (repeat' apply And.intro) <;> omega

theorem complete_matrix (S T D I : Nat) (tau : ℝ) (M : TritonConfig) (R : Rules) :
    original S T D I tau ≡[M, R] candidate S T D I tau := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes S T D I tau h).2 Bool.true) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have hShape := (sizes S T D I tau size).1
  have shapes (cand : Bool) := ((sizes S T D I tau size).2 cand).shapes
  have pSD := Nat.mul_pos (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.2.1)
  have pTD := Nat.mul_pos (Nat.pos_of_isPowerOfTwo hShape.2.1) (Nat.pos_of_isPowerOfTwo hShape.2.2.1)
  have w : Window (s.pids 0) S T D := .of_ends hShape
    (window_end pSD fun i => by
      rw [← linearIndex_flat (i, ())]
      exact launch.read (0 : Fin 3) (i, ()))
    (window_end pTD fun i => by
      rw [← linearIndex_flat (i, ())]
      exact launch.read (1 : Fin 3) (i, ()))
  have read0 (i : Fin S) (j : Fin D) : s.pids 0*(S*D)+i.val*D+j.val<bounds "res_mix" := by
    rw [Nat.add_assoc, ← flat_cell i j]
    exact inb.2.1 (0 : Fin 3) (flatIndex i j, ()) trivial
  have read1 (i : Fin T) (j : Fin D) : s.pids 0*(T*D)+i.val*D+j.val<bounds "branch_out" := by
    rw [Nat.add_assoc, ← flat_cell i j]
    exact inb.2.1 (1 : Fin 3) (flatIndex i j, ()) trivial
  have read2 (i : Fin T) (j : Fin S) : i.val*S+j.val<bounds "h_post" := by
    have h := inb.2.1 (2 : Fin 3) (flatIndex i j, ()) trivial
    change 0 + TileShape.linearIndex [T*S] (flatIndex i j, ()) < bounds "h_post" at h
    rwa [flat_cell, Nat.zero_add] at h
  have write (i : TileIndex [S,D]) : s.pids 0*(S*D)+i.1.val*D+i.2.1.val<bounds "out" := by
    rw [Nat.add_assoc, ← flat_cell i.1 i.2.1]
    exact inb.2.2.1 (0 : Fin 1) (flatIndex i.1 i.2.1, ()) trivial
  let A := model r plans
  obtain ⟨pre,ran,ready⟩:=prefix_run A S T D I tau s
  have preSafe:=prefix_safe A S T D I tau s bounds read0 read1 read2
  obtain ⟨mid,loopRan,loopSafe,midReady⟩:=loop_complete A S T D I tau s pre ready 0 I bounds
  rw [Nat.zero_add] at loopRan loopSafe
  obtain ⟨u,v,ru,rv,mem,fr⟩:=tail_complete r plans S T D I tau s mid midReady
  have frame : (IO.FP.io Ext S T D I tau (s.pids 0)).Frame vals s u := by
    intro rg off outside
    apply fr
    by_cases ne : rg = "out"
    · right
      intro i
      rw [Nat.add_assoc, ← flat_cell i.1 i.2.1]
      exact (outside.1 (0 : Fin 1) (flatIndex i.1 i.2.1, ()) trivial).resolve_left (not_not_intro ne)
    · exact Or.inl ne
  have no (cand : Bool) : NoOverflow A (source cand S T D I tau) s := by
    obtain ⟨pre',ran',ready'⟩:=prefix_strict A S T D I tau s w
    obtain ⟨mid',loop',midReady'⟩:=loop_strict A S T D I tau s pre' ready'
    obtain ⟨t,rt⟩:=tail_strict r plans cand S T D I tau s mid' midReady' w
    refine noOverflow_of_run A (t := t) (shapes cand) ?_
    rw [source_split,List.append_assoc,run_append,ran']
    simp only [List.singleton_append,run,step]
    change (loop (A.withInt .strict) "iter" 0 I (loopCode S T D I tau) pre').bind
      (fun x=>run (A.withInt .strict) (suffix cand S T D I tau) x)=some t
    rw [loop']
    exact rt
  have safe (cand : Bool) : TraceSafe A bounds (source cand S T D I tau) s := by
    unfold TraceSafe
    rw [source_split,List.append_assoc,Safety.traceSafeList_append]
    refine ⟨preSafe,?_⟩
    intro t ht
    rw [ran] at ht;cases ht
    apply Safety.traceSafeList_cons_of_step
    · simpa [Safety.stepSafe_unfold] using loopSafe
    · simpa [step] using loopRan
    · exact tail_safe r plans cand S T D I tau s mid midReady bounds write
  have exec (cand : Bool) (t : State Ext) (ht:run A (suffix cand S T D I tau) mid=some t) :
      FP.Structural.exec A (source cand S T D I tau) s=some t := by
    rw [FP.Structural.exec_of_shapesValid _ (shapes cand)]
    rw [source_split,List.append_assoc,run_append,ran]
    simp only [List.singleton_append,run,step]
    change (loop A "iter" 0 I (loopCode S T D I tau) pre).bind (fun x=>run A (suffix cand S T D I tau) x)=some t
    rw [loopRan]
    exact ht
  refine ⟨no Bool.false,no Bool.true,safe Bool.false,safe Bool.true,u,v,
    exec Bool.false u ru,exec Bool.true v rv,?_,frame,?_⟩
  · intro o j _; rw [mem]
  · intro rg off outside; rw [← mem]; exact frame rg off outside

/-- The original has a standard launch, for every shape Triton accepts
and every iteration count of 64 bits. -/
theorem legal_inputs_matrix (S T D I : Nat) (tau : ℝ) (h : MatrixCorrect.MatrixShapes S T D)
    (hI : I ≤ 18446744073709551615) : (original S T D I tau).HasStandardLaunch := by
  obtain ⟨-, -, -, -, hSD, hTD, hTS, -, -, hS, hT, hD⟩ := h.facts
  have valid : (matrixOriginal S T D I tau).StandardSizes := by
    refine ⟨MatrixCorrect.matrixOriginal_computeShapesValid h, ?_⟩
    simp [matrixOriginal, matrixKernel, ComputeKernel.surfaceBody, NumericDType.mul]
    all_goals (repeat' apply And.intro) <;> omega
  refine (original S T D I tau).hasStandardLaunch_of_zero 0 1048576 (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 3 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    exact valid
  · intro k _ j; change Fin 3 at k; fin_cases k
    · exact (flat_lt j).trans_le hSD
    · exact (flat_lt j).trans_le hTD
    · exact (flat_lt (base := 0) j).trans_le hTS
  · intro k _ j; change Fin 1 at k; fin_cases k; exact (flat_lt j).trans_le hSD
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

#axiomsClean complete_matrix
#axiomsClean legal_inputs_matrix
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
