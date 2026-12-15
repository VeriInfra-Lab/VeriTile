import VeriTile.Triton.Float.Rounded.StrictBridge
import VeriTile.Triton.Float.Rounded.Roundings
import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.MaskedScatter

/-! Proof template for commuting a binary pointwise addition over a masked
single-program vector. The actual tasks assert a definitional equality of both
source instances and the complete public IO before applying this theorem. -/
namespace VeriTile.Bench.MaskedBinaryAdd
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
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
def io (α : Type) (n B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩, ⟨.real, [B], "y"⟩]
  outputs := [⟨.real, [B], "out"⟩]
  scratch := []
  buffers := ["x", "y", "out"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => TileShape.linearIndex _ j < n
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => TileShape.linearIndex _ j < n
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => TileShape.linearIndex _ j < n
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (n B : Nat) (_vals : (io α n B).Inputs) : Prop :=
  True
def Good (M : Algebra Ext) : Prop :=
  ∀ p d a b, M.binary p d .add a b = M.binary p d .add b a

theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.add b) = r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add, add_comm]

private def leftExecution (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, add_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType, hB, hB']
  rfl

private def rightExecution (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (commutedKernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [commutedKernel, add_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType, hB, hB']
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (s : State Ext) :
    (leftExecution M n B hB hB' s).val.mem = (rightExecution M n B hB hB' s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    State.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * B + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good]
  · simp only [hi, ↓reduceIte]

private theorem safe_left (M : Algebra Ext) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin B, i.val < n → i.val < bounds "y")
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (originalKernel n B).surfaceBody s := by
  simp [originalKernel, add_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem safe_right (M : Algebra Ext) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin B, i.val < n → i.val < bounds "y")
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (commutedKernel n B).surfaceBody s := by
  simp [commutedKernel, add_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem frame_left (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (io Ext n B).Inputs) :
    (io Ext n B).Frame vals s (leftExecution M n B hB hB' s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = "out"
  · right
    intro i _ hi
    let k : Fin (io Ext n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (io Ext n B).outputMask k vals i := by
      change TileShape.linearIndex [B] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [B] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

/-- Triton compiles the kernel only when `BLOCK_SIZE` is a power of 2 within
the tensor size limit; otherwise neither program executes. -/
theorem agree (M : Algebra Ext) (good : Good M) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (allowed : (io Ext n B).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (originalKernel n B) M (fun v => admissible n B v ∧ allowed v))
      (single (commutedKernel n B) M (fun v => admissible n B v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (io Ext n B).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin B, i.val < n → i.val < bounds "x" := by
    intro i hi
    let k : Fin (io Ext n B).inputs.length := ⟨0, by change 0 < 2; decide⟩
    have hm : (io Ext n B).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "x" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have hy : ∀ i : Fin B, i.val < n → i.val < bounds "y" := by
    intro i hi
    let k : Fin (io Ext n B).inputs.length := ⟨1, by change 1 < 2; decide⟩
    have hm : (io Ext n B).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "y" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin B, i.val < n → i.val < bounds "out" := by
    intro i hi
    let k : Fin (io Ext n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (io Ext n B).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "out" at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M n B hB hB' s).val
  let b := (rightExecution M n B hB hB' s).val
  have mem : a.mem = b.mem := sameMemory M good n B hB hB' s
  have frame : (io Ext n B).Frame vals initial a := frame_left M n B hB hB' s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := originalKernel n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M n B bounds s pid hx hy ho
  · change ScheduleSafe bounds [{ kernel := commutedKernel n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M n B bounds s pid hx hy ho
  · change runSchedule [{ kernel := originalKernel n B, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M n B hB hB' s).property
  · change runSchedule [{ kernel := commutedKernel n B, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M n B hB hB' s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

/-- A real whole-table backend and actual legal zero inputs for every shape. -/
theorem legal_inputs (n B : Nat) :
    ∃ (r : Rounding), AdmitsTable r ∧ ∃ vals : (io Ext n B).Inputs,
      admissible n B vals ∧ StandardInputs (io Ext n B) vals ∧
      ∃ bounds s, (io Ext n B).InBounds bounds vals ∧ (io Ext n B).InputCells vals s := by
  classical
  let vals : (io Ext n B).Inputs := fun i _ => defaultValue (io Ext n B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (io Ext n B).buffers then B else 0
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

#axiomsClean legal_inputs
#axiomsClean roundedGood
#axiomsClean agree
end
end VeriTile.Bench.MaskedBinaryAdd
