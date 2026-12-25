import VeriTile.Triton.Float.Rounded.KernelRun
import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.MaskedScatter

/-! Proof template for commuting a binary pointwise addition over a masked
vector, for the program with any id. The actual tasks assert a definitional equality of both
source instances and the complete public IO before applying this theorem. -/
namespace VeriTile.Bench.MaskedBinaryAdd
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
def callSignature : CallSignature where
  pointers := [("in_ptr0",.fp32),("in_ptr1",.fp32),("out_ptr",.fp32)]
  scalars := [("n_elements",.i32)]
  constexpr := ["BLOCK_SIZE"]



/-- Proof template: checked against each actual source by definitional equality. -/
def add_kernel (X Y O : RegionName) (n_elements BLOCK_SIZE : Nat) : ComputeKernel :=
  let in_ptr0 : RegionName := X
  let in_ptr1 : RegionName := Y
  let out_ptr : RegionName := O
  with_triton_call callSignature call_args [n_elements := n_elements] in
  triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)
  }

/-- Existing ADD-COMMUTE candidate, retaining the original statement placement. -/
def add_commuted_kernel (X Y O : RegionName) (n_elements BLOCK_SIZE : Nat) : ComputeKernel :=
  let in_ptr0 : RegionName := X
  let in_ptr1 : RegionName := Y
  let out_ptr : RegionName := O
  with_triton_call callSignature call_args [n_elements := n_elements] in
  triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    output = y + x
    tl.store(out_ptr + offsets, output, mask=mask)
  }

def originalKernel (n B : Nat) : ComputeKernel := add_kernel "x" "y" "out" n B

def commutedKernel (n B : Nat) : ComputeKernel := add_commuted_kernel "x" "y" "out" n B

/-- The public windows of the program with id `pid`. -/
def io (α : Type) (n B pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩, ⟨.real, [B], "y"⟩]
  outputs := [⟨.real, [B], "out"⟩]
  scratch := []
  buffers := ["x", "y", "out"]
  read := fun _ _ j => pid * B + TileShape.linearIndex _ j
  inputMask := fun _ _ j => pid * B + TileShape.linearIndex _ j < n
  write := fun _ _ j => pid * B + TileShape.linearIndex _ j
  outputMask := fun _ _ j => pid * B + TileShape.linearIndex _ j < n
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def Good (M : Algebra Ext) : Prop :=
  ∀ p d a b, M.binary p d .add a b = M.binary p d .add b a

theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.add b) = r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add, add_comm]

variable {pid : Nat}

private def leftExecution (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, add_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, ComputeDType.eraseDType, hB, hB']
  rfl

private def rightExecution (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (commutedKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [commutedKernel, add_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, ComputeDType.eraseDType, hB, hB']
  rfl

private theorem no_overflow (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow M (originalKernel n B) s ∧ NoOverflow M (commutedKernel n B) s := by
  obtain ⟨h1, h2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor <;>
    structural_no_overflow [originalKernel, add_kernel, commutedKernel, add_commuted_kernel, hB, hB']

private theorem sameMemory (M : Algebra Ext) [M.ExactInt] (good : Good M) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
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
    TraceSafe M bounds (originalKernel n B) s ∧ TraceSafe M bounds (commutedKernel n B) s := by
  constructor <;>
    simp [TraceSafe, originalKernel, add_kernel, commutedKernel, add_commuted_kernel, ComputeKernel.surfaceBody,
      Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
      Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
      natLt, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex]
  all_goals exact ⟨hx, hy, ho⟩

private theorem frame_left (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext)
    (vals : (io Ext n B (s.pids 0)).Inputs) :
    (io Ext n B (s.pids 0)).Frame vals s (leftExecution M n B hB hB' s).val := by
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
    (commutedKernel n B).StandardSizes ∧ BlockSize B := by
  obtain ⟨h, c⟩ := h
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · simpa [originalKernel, add_kernel, commutedKernel, add_commuted_kernel] using h
  · simpa [originalKernel, add_kernel, commutedKernel, add_commuted_kernel] using c
  · have h' : B.isPowerOfTwo ∧ B ≤ 1048576 := by simpa [originalKernel, add_kernel] using h
    exact ⟨h'.1, h'.2⟩

/-- The two kernels agree for every backend whose addition commutes. The bound
input cells are not needed: commutation holds on all `Ext` values. -/
theorem agree (M : Algebra Ext) [M.ExactInt] (good : Good M) (n B : Nat) (hB : BlockSize B)
    (vals : (io Ext n B pid).Inputs) (launches : List KernelLaunch)
    (launch : StandardLaunch (io Ext n B pid) vals launches) (bounds : RegionName → Nat)
    (inb : (io Ext n B pid).InBounds bounds vals) (s : State Ext) (hs : s.pids = axis0 pid) :
    KernelsAgree M (io Ext n B pid) vals bounds (originalKernel n B) (commutedKernel n B) s := by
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
  have no := no_overflow M n B hB.pow hB.le s hw
  have mem := sameMemory M good n B hB.pow hB.le s
  have frame := frame_left M n B hB.pow hB.le s vals
  refine ⟨no.1, no.2, safe.1, safe.2, _, _, (leftExecution M n B hB.pow hB.le s).property,
    (rightExecution M n B hB.pow hB.le s).property, fun o j _ => by rw [mem], frame, ?_⟩
  intro r o h
  rw [← mem]; exact frame r o h

#axiomsClean roundedGood
#axiomsClean agree
end
end VeriTile.Bench.MaskedBinaryAdd
