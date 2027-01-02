import bench.examples.AdamUpdateGridLaunch.Proofs.FPProblem
import bench.examples.AdamUpdateGridLaunch.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private abbrev model := RoundedKernelPair.backend
private theorem cmp_lt (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    (model r plans).compareLt p d=some Ext.lt := rfl
private theorem cmp_eq (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    (model r plans).compareEq p d=some Ext.eq := rfl
private theorem strict_lt (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    ((model r plans).withInt .strict).compareLt p d=some Ext.lt := rfl
private theorem strict_eq (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    ((model r plans).withInt .strict).compareEq p d=some Ext.eq := rfl

private theorem no_overflow (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow (model r plans) (originalKernel lr wd b1 b2 n B) s ∧ NoOverflow (model r plans) (optimizedKernel lr wd b1 b2 n B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor <;>
    structural_no_overflow [originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, hB, hB', pos, strict_lt, strict_eq]

private theorem both_safe (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "p")
    (h1 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "grad")
    (h2 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "exp_avg")
    (h3 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "p")
    (h4 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "exp_avg") :
    TraceSafe (model r plans) bounds (originalKernel lr wd b1 b2 n B) s ∧ TraceSafe (model r plans) bounds (optimizedKernel lr wd b1 b2 n B) s := by
  constructor <;>
    simp [TraceSafe, originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1, h2, h3, h4, cmp_lt, cmp_eq, numericEq, State.scatter_regs, State.masked_scatter_regs, State.masked_scatter_pids, decide_eq_true_eq]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (lr wd b1 b2 : ℝ) (n B : Nat) (h : (originalKernel lr wd b1 b2 n B).StandardSizes) :
    (optimizedKernel lr wd b1 b2 n B).StandardSizes ∧ BlockSize B := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩⟩
  · simp [originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega

/-- The original has a standard launch, for every block length Triton accepts
and every element count of 64 bits. -/
theorem legal_inputs (lr wd b1 b2 : ℝ) (n B : Nat) (hB : BlockSize B)
    (hn : n ≤ 18446744073709551615) : (original lr wd b1 b2 n B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original lr wd b1 b2 n B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 3 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, originalKernel, optimizedKernel, update_fn_kernel, commuted_updateKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 3 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 2 at k; fin_cases k <;> exact flat_lt j
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

private def leftExecution (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec (model r plans) (originalKernel lr wd b1 b2 n B) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp (maxSteps:=1000000) [originalKernel,update_fn_kernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,State.setReg,
    ComputeDType.eraseDType,cmp_lt,cmp_eq,State.scatter_regs,State.masked_scatter_regs,State.masked_scatter_pids,decide_eq_true_eq,hBlock,hBlock']
  rfl

private def rightExecution (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec (model r plans) (optimizedKernel lr wd b1 b2 n B) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp (maxSteps:=1000000) [optimizedKernel,commuted_updateKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,State.setReg,
    ComputeDType.eraseDType,cmp_lt,cmp_eq,State.scatter_regs,State.masked_scatter_regs,State.masked_scatter_pids,decide_eq_true_eq,hBlock,hBlock']
  rfl

private theorem sameMemory (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    (leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val.mem=(rightExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val.mem := by
  simp only [leftExecution,rightExecution,bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,
    State.masked_scatter_memory,State.setReg_mem]
  congr 1
  funext mem i
  by_cases h : s.pids 0*B+i.1.val<n
  · simp only [h,ite_true]
    rw [MaskedBinaryAdd.roundedGood r plans]
  · simp [h]

private theorem frame_left (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext)
    (vals : (IO.FP.io Ext lr wd b1 b2 n B (s.pids 0)).Inputs) :
    (IO.FP.io Ext lr wd b1 b2 n B (s.pids 0)).Frame vals s
      (leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val := by
  intro rg off outside
  have h0 : rg≠"p" ∨ ∀ i : TileIndex [B], i∈TileShape.allIndices [B] →
      s.pids 0*B+i.1.val<n → off≠s.pids 0*B+i.1.val := by
    by_cases h:rg="p"
    · right
      intro i _ hi
      rw [← linearIndex_flat i] at hi ⊢
      exact (outside.1 (0:Fin 2) i hi).resolve_left (not_not_intro h)
    · exact Or.inl h
  have h1 : rg≠"exp_avg" ∨ ∀ i : TileIndex [B], i∈TileShape.allIndices [B] →
      s.pids 0*B+i.1.val<n → off≠s.pids 0*B+i.1.val := by
    by_cases h:rg="exp_avg"
    · right
      intro i _ hi
      rw [← linearIndex_flat i] at hi ⊢
      exact (outside.1 (1:Fin 2) i hi).resolve_left (not_not_intro h)
    · exact Or.inl h
  simp only [leftExecution,bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq]
  rw [State.masked_scatter_frame _ _ _ _ _ _ _ h1,State.masked_scatter_frame _ _ _ _ _ _ _ h0]

theorem equivalence_proof (lr wd b1 b2 : ℝ) (n B : Nat) (M : TritonConfig) (R : Rules) :
    original lr wd b1 b2 n B ≡[M, R] candidate lr wd b1 b2 n B := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes lr wd b1 b2 n B h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have sz := sizes lr wd b1 b2 n B size
  have hB := sz.2
  have hw : s.pids 0 * B + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 3) (i, ())
  have h0 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "p" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.1 (0 : Fin 3) (j, ()) hj
  have h1 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "grad" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.1 (1 : Fin 3) (j, ()) hj
  have h2 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "exp_avg" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.1 (2 : Fin 3) (j, ()) hj
  have h3 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "p" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.2.1 (0 : Fin 2) (j, ()) hj
  have h4 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "exp_avg" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.2.1 (1 : Fin 2) (j, ()) hj
  have no := no_overflow r plans lr wd b1 b2 n B hB.pow hB.le s hw
  have safe := both_safe r plans lr wd b1 b2 n B hB.pos s bounds h0 h1 h2 h3 h4
  let a := leftExecution (hBlock := hB.pow) (hBlock' := hB.le) r plans lr wd b1 b2 n B s
  let b := rightExecution (hBlock := hB.pow) (hBlock' := hB.le) r plans lr wd b1 b2 n B s
  have mem : a.val.mem = b.val.mem := sameMemory (hBlock := hB.pow) (hBlock' := hB.le) r plans lr wd b1 b2 n B s
  have frame := frame_left (hBlock := hB.pow) (hBlock' := hB.le) r plans lr wd b1 b2 n B s vals
  refine ⟨no.1, no.2, safe.1, safe.2, a.val, b.val, a.property, b.property, ?_, frame, ?_⟩
  · intro o j _; rw [mem]
  · intro rg off outside; rw [← mem]; exact frame rg off outside

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
