/-
VeriTile.Triton.Memory.NoOverflow

Integer overflow as a condition of its own. A kernel is proved correct with
mathematical integers (`io ⊨ f`). `io.RunsSafely` says that no standard
launch of `io` has an integer result outside its Triton type or accesses
memory outside its buffers. Together they give `io ⊨[M] f`, correctness and
memory safety with Triton 3.7.1's integers (`Implements.toTriton`).
`io.RunsSafely P` is the same for the programs that satisfy another condition
`P`, and gives `io ⊨[M, P] f`.
-/

import VeriTile.Triton.Memory.KernelSpec.StandardLaunch
import VeriTile.Triton.Float.IntSimulation
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Memory.TraceProofs
import VeriTile.Triton.Memory.SafetySimulation

namespace VeriTile.Triton

/-- The machine model in which an integer outside its type has no value. -/
abbrev strictInt : MachineModel := MachineModel.strict .triv

theorem evalOp_of_strict {dtype : TileDType} {shape : TileShape} {op : Op dtype shape}
    {s : BlockState} {v : Tile dtype shape} (h : evalOpR strictInt op s = some v) :
    evalOp op s = some v := by
  rw [← evalOpR_triv]
  exact evalOpR_of_strict .triv .exact op s v h

theorem stepStmt_of_strict {st : Stmt} {s s' : BlockState}
    (h : stepStmtR strictInt st s = some s') : stepStmt st s = some s' := by
  rw [← stepStmtR_triv]
  exact stepStmtR_of_strict .triv .exact st s s' h

theorem stepStmts_of_strict {l : List Stmt} {s s' : BlockState}
    (h : stepStmtsR strictInt l s = some s') : stepStmts l s = some s' := by
  rw [← stepStmtsR_triv]
  exact stepStmtsR_of_strict .triv .exact l s s' h

theorem exec_of_strict {k : Kernel} {s s' : BlockState}
    (h : execR strictInt k s = some s') : exec k s = some s' := by
  rw [← execR_triv]
  exact execR_of_strict .triv .exact h

/-! ### Memory safety carries over

Safety bounds the addresses an execution reaches. The strict mode reaches
only addresses the exact semantics reaches. -/

theorem MaskOpt.active_of_strict {dtype : TileDType} {shape : TileShape} {s : BlockState}
    {mask : MaskOpt dtype shape} {i : TileIndex shape} (h : mask.ActiveR strictInt s i) :
    mask.Active s i := by
  cases mask with
  | none => trivial
  | mask m => obtain ⟨v, hv, hi⟩ := h; exact ⟨v, evalOp_of_strict hv, hi⟩
  | maskOther m o => obtain ⟨v, hv, hi⟩ := h; exact ⟨v, evalOp_of_strict hv, hi⟩

theorem MemAccess.activeAddressSafeR_strict {dtype : TileDType} {shape : TileShape}
    {bounds : RegionBounds} {s : BlockState} {mem : MemAccess dtype shape}
    {mask : MaskOpt dtype shape} (h : mem.ActiveAddressSafe bounds s (mask.Active s)) :
    mem.ActiveAddressSafeR strictInt bounds s (mask.ActiveR strictInt s) := by
  cases mem with
  | region r off => exact fun v hv i hi => h v (evalOp_of_strict hv) i (MaskOpt.active_of_strict hi)
  | ptr p => exact fun v hv i hi => h.2 v (evalOp_of_strict hv) i (MaskOpt.active_of_strict hi)
  | blockPtr p c =>
      exact fun v hv i hi hb => h.2 v (evalOp_of_strict hv) i (MaskOpt.active_of_strict hi) hb

/-- One arm of `Op.safeAtR_strict`: the subexpressions, in order. -/
syntax "safe_arm " term : tactic
macro_rules
  | `(tactic| safe_arm $ih) => `(tactic| (
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      try trivial
      try (refine_lift ?_
           first
           | exact $ih _ _ hs hf
           | exact $ih _ _ hs hf.2
           | exact ⟨$ih _ _ hs.1 hf.2.1, $ih _ _ hs.2 hf.2.2⟩
           | exact ⟨$ih _ _ hs.1 hf.1, $ih _ _ hs.2 hf.2⟩
           | exact ⟨$ih _ _ hs.1 hf.1, $ih _ _ hs.2.1 hf.2.1, $ih _ _ hs.2.2 hf.2.2⟩
           | exact ⟨$ih _ _ hs.1 hf.1, $ih _ _ hs.2.1 hf.2.1, $ih _ _ hs.2.2.1 hf.2.2.1,
               $ih _ _ hs.2.2.2.1 hf.2.2.2.1, $ih _ _ hs.2.2.2.2 hf.2.2.2.2⟩
           | exact ⟨$ih _ _ hs.1 hf.1, $ih _ _ hs.2 hf.2.1, fun p o hp ho =>
               hf.2.2 _ p o (evalOp_of_strict hp) (evalOp_of_strict ho)⟩
           | exact ⟨$ih _ _ hs.1 hf.1, fun o ho => $ih o _ (hs.2 o ho) (hf.2 o ho)⟩
           | exact ⟨$ih _ _ hs.1 hf.1, fun o ho => $ih o _ (hs.2.1 o ho) (hf.2.1 o ho),
               fun o ho => $ih o _ (hs.2.2 o ho) (hf.2.2 o ho)⟩
           | exact ⟨$ih _ _ hs.1 hf.1, fun o ho => $ih o _ (hs.2.1 o ho) (hf.2.1 o ho),
               fun o ho => $ih o _ (hs.2.2.1 o ho) (hf.2.2.1 o ho),
               fun o ho => $ih o _ (hs.2.2.2 o ho) (hf.2.2.2 o ho)⟩)))

set_option maxHeartbeats 1600000 in
/-- An expression safe in the exact semantics is safe in the strict mode. -/
theorem Op.safeAtR_strict {bounds : RegionBounds} :
    ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape) (s : BlockState),
      op.SafeAt bounds s → op.FlattenOk → op.SafeAtR strictInt bounds s
  | _, _, .const _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .constFloat _ _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .constNat _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .constInt _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .constBool _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .negInf, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .programId _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .numPrograms _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ref _ _ _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .arange _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .uniform32 word, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .rand _ seed offsets, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .randTensor _ seed offsets, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .broadcast e _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .full _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .withPrecision _ _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .castFloat _ _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .castFloatTowardZero _ _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .castNatToInt e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .negFloat _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .absFloat _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .floatToInt _ _ _ e, s => by
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      exact ⟨Op.safeAtR_strict _ _ hs.1 hf, fun v hv => hs.2 v (evalOp_of_strict hv)⟩
  | _, _, .floatToNat _ _ _ e, s => by
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      exact ⟨Op.safeAtR_strict _ _ hs.1 hf, fun v hv => hs.2 v (evalOp_of_strict hv)⟩
  | _, _, .castIntToNat e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .castRealToInt8 e, s => by
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      exact ⟨Op.safeAtR_strict _ _ hs.1 hf, fun v hv => hs.2 v (evalOp_of_strict hv)⟩
  | _, _, .decodeFloat8E5 _ e, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .add _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sub _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .mul _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .div _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .divRN _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .floorDiv _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .mod _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .bitAnd _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .bitOr _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .bitXor _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .shiftLeft _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .shiftIn _ _ _ a b, s => by
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      exact ⟨Op.safeAtR_strict _ _ hs.1 hf.1, Op.safeAtR_strict _ _ hs.2.1 hf.2,
        fun v hv => hs.2.2 v (evalOp_of_strict hv)⟩
  | _, _, .shiftRight _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .exp a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceExp a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceLog a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceExpm1 a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceTanh a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceLog1p a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .exp2 a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .log a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .log2 a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sigmoid a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sqrt a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sqrtRN a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .rsqrt a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdeviceRsqrt a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .tanh a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sin a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .cos a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .tan a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .atan a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .cosh a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sinh a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .erf a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .minPosInf a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .lt _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .le _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .eq _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .gt _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ge _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ne _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .boolAnd _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .boolOr _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .boolNot a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .max2 _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .maximumFloat _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .minimumFloat _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .pow _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .libdevicePowi _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .where c a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ite c a b, s => by
      intro hs hf
      simp only [Op.SafeAt, Op.FlattenOk] at hs hf
      simp only [Op.SafeAtR]
      refine ⟨Op.safeAtR_strict c s hs.1 hf.1, fun _ _ => ?_⟩
      split_ifs
      · exact Op.safeAtR_strict a s hs.2.1 hf.2.1
      · exact Op.safeAtR_strict b s hs.2.2 hf.2.2
  | _, _, .natRequire c a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .intRequire c a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .natFit _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .intFit _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceMin _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceMax _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceMaxNat _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceMaxInt _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceSumInt _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceSum _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceSumBool _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceBitNat _ _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceSumTyped _ _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reduceMaxTyped _ _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .scan _ _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .scanInt _ _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .argMax _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .argMaxInt _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .argMaxTyped _ _ a _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .indexedMaxValue _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .argMin _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sort _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .bitonicMerge _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .sortInt _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .bitonicMergeInt _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .dot a b _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .dotAcc _ _ _ a b acc _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .dotTyped _ _ _ a b _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .dotInt a b _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .transpose a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .reshape _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .remap _ _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .join a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .gather _ _ a b, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .split _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .expandDim _ a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ptrBase _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ptrAdd _ ptr off, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ptrAddInt _ ptr off, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .ptrSub bc ptr off, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .makeBlockPtr _ _ _ _ _ _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .advanceBlockPtr ptr _, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .advanceBlockPtrDyn ptr deltas, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .natToReal a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .intToReal a, s => by safe_arm (Op.safeAtR_strict)
  | _, _, .load _ (.region _ p) .none _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, trivial,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.region _ p) (.mask m) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, Op.safeAtR_strict m s hs.2.1 hf.2.2.2,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.region _ p) (.maskOther m o) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, ⟨Op.safeAtR_strict m s hs.2.1.1 hf.2.2.2.1, Op.safeAtR_strict o s hs.2.1.2 hf.2.2.2.2⟩,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.ptr p) .none _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, trivial,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.ptr p) (.mask m) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, Op.safeAtR_strict m s hs.2.1 hf.2.2.2,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.ptr p) (.maskOther m o) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, ⟨Op.safeAtR_strict m s hs.2.1.1 hf.2.2.2.1, Op.safeAtR_strict o s hs.2.1.2 hf.2.2.2.2⟩,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.blockPtr p _) .none _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, trivial,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.blockPtr p _) (.mask m) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, Op.safeAtR_strict m s hs.2.1 hf.2.2.2,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
  | _, _, .load _ (.blockPtr p _) (.maskOther m o) _, s => by
      intro hs hf
      rw [Op.SafeAt.eq_def] at hs
      rw [Op.FlattenOk.eq_def] at hf
      rw [Op.SafeAtR.eq_def]
      exact ⟨Op.safeAtR_strict p s hs.1 hf.2.2.1, ⟨Op.safeAtR_strict m s hs.2.1.1 hf.2.2.2.1, Op.safeAtR_strict o s hs.2.1.2 hf.2.2.2.2⟩,
        MemAccess.activeAddressSafeR_strict hs.2.2⟩
termination_by dtype shape op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> first | omega | 
  (have := List.sizeOf_lt_of_mem (by assumption : _ ∈ (_ : List (Op _ []))); omega))

private theorem MemAccess.safeAtR_strict {d : TileDType} {sh : TileShape} {bounds : RegionBounds}
    {s : BlockState} (mem : MemAccess d sh)
    (hf : match mem with
      | .region _ off => off.FlattenOk
      | .ptr p => p.FlattenOk
      | .blockPtr p _ => p.FlattenOk)
    (hs : mem.SafeAt bounds s) : mem.SafeAtR strictInt bounds s := by
  cases mem <;> exact Op.safeAtR_strict _ s hs hf

private theorem MaskOpt.safeAtR_strict {d : TileDType} {sh : TileShape} {bounds : RegionBounds}
    {s : BlockState} (mask : MaskOpt d sh)
    (hf : match mask with
      | .none => True
      | .mask m => m.FlattenOk
      | .maskOther m o => m.FlattenOk ∧ o.FlattenOk)
    (hs : mask.SafeAt bounds s) : mask.SafeAtR strictInt bounds s := by
  cases mask with
  | none => trivial
  | mask m => exact Op.safeAtR_strict _ s hs hf
  | maskOther m o => exact Op.safeAtR_strict _ s hs.1 hf.1

mutual

/-- A statement safe in the exact semantics is safe in the strict mode. -/
theorem Stmt.traceSafeR_strict {bounds : RegionBounds} : ∀ (st : Stmt) (s : BlockState),
    st.TraceSafe bounds s → st.FlattenOk → st.TraceSafeR strictInt bounds s
  | .assign _ _ _ e, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact Op.safeAtR_strict e s hs hf
  | .store _ _ mem val mask, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact ⟨mem.safeAtR_strict hf.1 hs.1, Op.safeAtR_strict val s hs.2.1 hf.2.1,
        mask.safeAtR_strict hf.2.2 hs.2.2.1, MemAccess.activeAddressSafeR_strict hs.2.2.2⟩
  | .atomicAdd _ _ mem val mask _, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact ⟨mem.safeAtR_strict hf.1 hs.1, Op.safeAtR_strict val s hs.2.1 hf.2.1,
        mask.safeAtR_strict hf.2.2 hs.2.2.1, MemAccess.activeAddressSafeR_strict hs.2.2.2⟩
  | .atomicRMW _ _ _ _ _ _ _ _ _, s, hs, _ => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.TraceSafeR]
      exact hs
  | .forLoop idx n body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact Stmt.forLoopTraceSafeR_strict idx 0 n body s hs hf
  | .forRange idx start stop step body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact Stmt.forRangeTraceSafeR_strict idx start stop step body s hs hf
  | .forRangeDyn idx start stop step body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      refine ⟨Op.safeAtR_strict _ s hs.1 hf.1, Op.safeAtR_strict _ s hs.2.1 hf.2.1,
        Op.safeAtR_strict _ s hs.2.2.1 hf.2.2.1, ?_⟩
      split
      · rename_i a b c ha hb hc
        have h := hs.2.2.2
        simp only [evalOp_of_strict ha, evalOp_of_strict hb, evalOp_of_strict hc] at h
        exact Stmt.forRangeTraceSafeR_strict idx _ _ _ body s h hf.2.2.2
      · trivial
  | .forRangeInt idx start stop step body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      refine ⟨Op.safeAtR_strict _ s hs.1 hf.1, Op.safeAtR_strict _ s hs.2.1 hf.2.1,
        Op.safeAtR_strict _ s hs.2.2.1 hf.2.2.1, ?_⟩
      split
      · rename_i a b c ha hb hc
        have h := hs.2.2.2
        simp only [evalOp_of_strict ha, evalOp_of_strict hb, evalOp_of_strict hc] at h
        exact Stmt.forRangeIntTraceSafeR_strict idx _ _ _ body s h hf.2.2.2
      · trivial
  | .whileLoop c body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      exact fun n => Stmt.whileTraceSafeR_strict c body n s (hs n) hf.1 hf.2
  | .ifThen c body, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      refine ⟨Op.safeAtR_strict _ s hs.1 hf.1, ?_⟩
      split
      · rename_i v hv
        have h := hs.2
        simp only [evalOp_of_strict hv] at h
        split_ifs at h ⊢
        · exact Stmt.traceSafeListR_strict body s h hf.2
      · trivial
  | .ifThenElse c tb eb, s, hs, hf => by
      rw [Stmt.TraceSafe] at hs; rw [Stmt.FlattenOk.eq_def] at hf; rw [Stmt.TraceSafeR]
      refine ⟨Op.safeAtR_strict _ s hs.1 hf.1, ?_⟩
      split
      · rename_i v hv
        have h := hs.2
        simp only [evalOp_of_strict hv] at h
        split_ifs at h ⊢
        · exact Stmt.traceSafeListR_strict tb s h hf.2.1
        · exact Stmt.traceSafeListR_strict eb s h hf.2.2
      · trivial
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

theorem Stmt.traceSafeListR_strict {bounds : RegionBounds} : ∀ (l : List Stmt) (s : BlockState),
    Stmt.TraceSafeList bounds l s → StmtList.FlattenOk l → Stmt.TraceSafeListR strictInt bounds l s
  | [], _, _, _ => by rw [Stmt.TraceSafeListR]; trivial
  | st :: rest, s, hs, hf => by
      rw [Stmt.TraceSafeList] at hs; rw [StmtList.FlattenOk] at hf; rw [Stmt.TraceSafeListR]
      refine ⟨Stmt.traceSafeR_strict st s hs.1 hf.1, ?_⟩
      split
      · rename_i s' hv
        have h := hs.2
        simp only [stepStmt_of_strict hv] at h
        exact Stmt.traceSafeListR_strict rest s' h hf.2
      · trivial
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

theorem Stmt.forLoopTraceSafeR_strict {bounds : RegionBounds} (idx : RegName) (start n : Nat)
    (body : List Stmt) (s : BlockState) (hs : Stmt.forLoopTraceSafe bounds idx start n body s)
    (hf : StmtList.FlattenOk body) : Stmt.forLoopTraceSafeR strictInt bounds idx start n body s := by
  rw [Stmt.forLoopTraceSafe] at hs; rw [Stmt.forLoopTraceSafeR]
  split_ifs at hs ⊢
  · refine ⟨Stmt.traceSafeListR_strict body _ hs.1 hf, ?_⟩
    split
    · rename_i s' hv
      have h := hs.2
      simp only [stepStmts_of_strict hv] at h
      exact Stmt.forLoopTraceSafeR_strict idx (start + 1) n body s' h hf
    · trivial
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

theorem Stmt.forRangeTraceSafeR_strict {bounds : RegionBounds} (idx : RegName)
    (cur stop step : Nat) (body : List Stmt) (s : BlockState)
    (hs : Stmt.forRangeTraceSafe bounds idx cur stop step body s)
    (hf : StmtList.FlattenOk body) :
    Stmt.forRangeTraceSafeR strictInt bounds idx cur stop step body s := by
  rw [Stmt.forRangeTraceSafe] at hs; rw [Stmt.forRangeTraceSafeR]
  split_ifs at hs ⊢
  · refine ⟨Stmt.traceSafeListR_strict body _ hs.1 hf, ?_⟩
    split
    · rename_i s' hv
      have h := hs.2
      simp only [stepStmts_of_strict hv] at h
      exact Stmt.forRangeTraceSafeR_strict idx (cur + step) stop step body s' h hf
    · trivial
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

theorem Stmt.forRangeIntTraceSafeR_strict {bounds : RegionBounds} (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState)
    (hs : Stmt.forRangeIntTraceSafe bounds idx cur stop step body s)
    (hf : StmtList.FlattenOk body) :
    Stmt.forRangeIntTraceSafeR strictInt bounds idx cur stop step body s := by
  rw [Stmt.forRangeIntTraceSafe] at hs; rw [Stmt.forRangeIntTraceSafeR]
  split_ifs at hs ⊢
  · refine ⟨Stmt.traceSafeListR_strict body _ hs.1 hf, ?_⟩
    split
    · rename_i s' hv
      have h := hs.2
      simp only [stepStmts_of_strict hv] at h
      exact Stmt.forRangeIntTraceSafeR_strict idx (cur + step) stop step body s' h hf
    · trivial
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

theorem Stmt.whileTraceSafeR_strict {bounds : RegionBounds} (c : Op .bool [])
    (body : List Stmt) (n : Nat) (s : BlockState)
    (hs : Stmt.whileTraceSafe bounds c body n s) (hc : c.FlattenOk)
    (hf : StmtList.FlattenOk body) : Stmt.whileTraceSafeR strictInt bounds c body n s := by
  match n with
  | 0 => rw [Stmt.whileTraceSafeR]; trivial
  | n + 1 =>
      rw [Stmt.whileTraceSafe] at hs; rw [Stmt.whileTraceSafeR]
      refine ⟨Op.safeAtR_strict _ s hs.1 hc, ?_⟩
      split
      · rename_i v hv
        have h := hs.2
        simp only [evalOp_of_strict hv] at h
        split_ifs at h ⊢
        · refine ⟨Stmt.traceSafeListR_strict body s h.1 hf, ?_⟩
          split
          · rename_i s' hv'
            have h2 := h.2
            simp only [stepStmts_of_strict hv'] at h2
            exact Stmt.whileTraceSafeR_strict c body n s' h2 hc hf
          · trivial
      · trivial
  termination_by (sizeOf body, n)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-! ### The condition -/

/-- `k` runs from `s` with every integer result inside its Triton type. -/
def Kernel.NoOverflow (k : Kernel) (s : BlockState) : Prop := (execR strictInt k s).isSome

/-- The int32 offsets of a row-major `A × B` window at `base`: every partial
sum Triton computes lies below `base + A * B`. -/
theorem rowMajor_i32 (baseZ : Int) (base A B : Nat) (hbase : baseZ = (base : Int))
    (hB : 0 < B) (hw : base + A * B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, 1] => ((i.1.val : Nat) : Int) * (B : Int)) =
        some (fun i : TileIndex [A, 1] => ((i.1.val : Nat) : Int) * (B : Int)) ∧
      IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, 1] => baseZ + ((i.1.val : Nat) : Int) * (B : Int)) =
        some (fun i : TileIndex [A, 1] => baseZ + ((i.1.val : Nat) : Int) * (B : Int)) ∧
      IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, B] =>
            baseZ + ((i.1.val : Nat) : Int) * (B : Int) + ((i.2.1.val : Nat) : Int)) =
        some (fun i : TileIndex [A, B] =>
            baseZ + ((i.1.val : Nat) : Int) * (B : Int) + ((i.2.1.val : Nat) : Int)) := by
  subst hbase
  have hlt : ∀ (a : Fin A) (b : Fin B), base + a.val * B + b.val < 2147483648 := fun a b =>
    lt_of_lt_of_le (TraceProofs.matrix_offset_lt base A B a b) hw
  refine ⟨fitAll_i32_nat _ (fun i => i.1.val * B) (fun _ => by push_cast; rfl) fun i => ?_,
    fitAll_i32_nat _ (fun i => base + i.1.val * B) (fun _ => by push_cast; rfl) fun i => ?_,
    fitAll_i32_nat _ (fun i => base + i.1.val * B + i.2.1.val) (fun _ => by push_cast; rfl)
      fun i => hlt i.1 i.2.1⟩
  · have := hlt i.1 ⟨0, hB⟩; simp only at this ⊢; omega
  · have := hlt i.1 ⟨0, hB⟩; simp only at this ⊢; omega

theorem Except.ok_bind_eq {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Reduces `Kernel.NoOverflow` of a straight-line kernel: runs the kernel and
proves every int32 range from the bounds in the context. The list names the
kernel and the shape conditions. -/
macro "no_overflow " "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp (maxSteps := 1000000) (disch := first | decide | int32_range) [Kernel.NoOverflow, execR, stepStmtsR, stepStmtR,
    evalOpR.eq_def, fitAll_i32, fitNatAll_i32, BlockState.writeMemTypedR,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, ComparableDType.lt, Tile.reduceSum, Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody, ComputeKernel.seq,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType,
    ComputeDType.eraseDType, Except.ok_bind_eq, $ls,*])

/-- The simplification step of `standard_facts`. -/
macro "standard_facts_core " h₁:ident h₂:ident h₃:ident
    " [" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic| (
  simp [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody, ComputeKernel.seq,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType,
    ComputeDType.eraseDType, Except.ok_bind_eq, TileShape.eraseAxis, $ls,*] at $h₁:ident
  simp [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeKernel.eraseDType, ComputeKernel.surfaceBody, ComputeKernel.seq,
    ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType,
    ComputeDType.eraseDType, Except.ok_bind_eq, IntType.i32, IntType.hi, IntType.lo, NumericDType.add, NumericDType.mul,
    NumericDType.sub, Tile.bop, $ls,*] at $h₂:ident
  simp [$ls,*] at $h₃:ident))

/-- `standard_facts h => h₁ h₂ h₃ [defs]` reads the conditions of
`h : io.StandardLaunch pid` off the kernel: `h₁` the shapes, `h₂` the
constants, `h₃` the windows. `defs` are the definitions to unfold. With
`h via e`, `e` first rewrites the kernel of `io`. -/
syntax "standard_facts " ident (" via " term)? " => " ident ident ident
    " [" Lean.Parser.Tactic.simpLemma,* "]" : tactic

macro_rules
  | `(tactic| standard_facts $h via $e => $h₁ $h₂ $h₃ [$ls,*]) => `(tactic| (
      obtain ⟨⟨$h₁, $h₂⟩, $h₃⟩ := $h
      rw [$e:term] at $h₁:ident $h₂:ident
      standard_facts_core $h₁ $h₂ $h₃ [$ls,*]))
  | `(tactic| standard_facts $h => $h₁ $h₂ $h₃ [$ls,*]) => `(tactic| (
      obtain ⟨⟨$h₁, $h₂⟩, $h₃⟩ := $h
      standard_facts_core $h₁ $h₂ $h₃ [$ls,*]))

/-- A kernel that runs with mathematical integers, and steps in the strict mode
as it does there, has no overflow. -/
theorem Kernel.NoOverflow.of_agree {k : Kernel} {s s' : BlockState}
    (h : stepStmtsR strictInt k.body s = stepStmts k.body s) (he : exec k s = some s') :
    k.NoOverflow s := by
  unfold Kernel.NoOverflow
  unfold execR
  unfold exec at he
  rw [h, he]
  rfl

/-- Without overflow a kernel ends, in either configuration of Triton 3.7.1,
in the state it ends in with mathematical integers. -/
theorem Kernel.NoOverflow.exec_eq {k : Kernel} {s s' : BlockState} (h : k.NoOverflow s)
    (he : exec k s = some s') (M : TritonConfig) : execR M.model k s = some s' := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  obtain rfl : t = s' := Option.some.inj ((exec_of_strict ht).symm.trans he)
  cases M
  · exact execR_of_strict .triv .wrap ht
  · exact execR_of_strict .triv .trap ht

/-- The condition carries over to the kernel on one flat address space. -/
theorem Kernel.NoOverflow.flatten {k : Kernel} {s : BlockState} (h : k.NoOverflow s)
    (A : FlatAlloc) (hd : A.Disjoint) (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    (hok : k.FlattenOk) (hsafe : k.TraceSafe A.extent s) (hu : A.UndefShared s) :
    (A.flattenKernel k).NoOverflow (A.flattenState s) := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  unfold Kernel.NoOverflow
  rw [A.execR_flatten hd hcov strictInt k s (Stmt.traceSafeListR_strict k.body s hsafe hok) hok hu
    (shapesValid_of_execR ht), ht]
  rfl

/-- Without overflow the accesses that are in bounds with mathematical integers
are in bounds in either configuration of Triton 3.7.1. -/
theorem Kernel.NoOverflow.traceSafe {k : Kernel} {s : BlockState} (h : k.NoOverflow s)
    {bounds : RegionBounds} (hok : k.FlattenOk) (hsafe : k.TraceSafe bounds s) (M : TritonConfig) :
    k.TraceSafeR M.model bounds s := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  have strict := Stmt.traceSafeListR_strict k.body s hsafe hok
  cases M
  · exact Kernel.traceSafeR_of_strict .wrap ht strict
  · exact Kernel.traceSafeR_of_strict .trap ht strict

/-- Both conditions for the launch on one flat address space. -/
theorem Kernel.NoOverflow.runsSafely {k : Kernel} {s : BlockState} (h : k.NoOverflow s)
    (A : FlatAlloc) (hd : A.Disjoint) (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    (hok : k.FlattenOk) (hsafe : k.TraceSafe A.extent s) (hu : A.UndefShared s) :
    (A.flattenKernel k).NoOverflow (A.flattenState s) ∧
      ∀ M : TritonConfig, k.TraceSafeR M.model A.extent s :=
  ⟨h.flatten A hd hcov hok hsafe hu, h.traceSafe hok hsafe⟩

namespace KernelIO₁

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : KernelIO₁) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read pid + io.Bin ≤ A.extent io.inp →
    io.write pid + io.Bout ≤ A.extent io.out →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.Bin → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.Bin, s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : KernelIO₁) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      io.read s.pid + io.Bin ≤ bounds io.inp →
      io.write s.pid + io.Bout ≤ bounds io.out →
      (∀ p ∈ io.scratch, p.win s.pid + p.len ≤ bounds p.buf) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs : Fin io.Bin → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.Bin, s.readMem io.inp (io.read s.pid + j.val) = xs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 xs s hpid hu r1
  subst hpid
  exact (hrun xs s hP r1).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : KernelIO₁} {P : Nat → Prop}
    {f : (Fin io.Bin → ℝ) → Fin io.Bout → ℝ}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 xs s hpid hu r1
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 xs s hpid hu r1
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 xs s hpid hu r1
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end KernelIO₁

namespace KernelIO₂

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : KernelIO₂) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.out] →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B ≤ A.extent io.in1 →
    io.read2 pid + io.B ≤ A.extent io.in2 →
    io.write pid + io.B ≤ A.extent io.out →
  ∀ (xs ys : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : KernelIO₂) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      io.read1 s.pid + io.B ≤ bounds io.in1 →
      io.read2 s.pid + io.B ≤ bounds io.in2 →
      io.write s.pid + io.B ≤ bounds io.out →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs ys : Fin io.B → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, s.readMem io.in1 (io.read1 s.pid + j.val) = xs j) →
      (∀ j : Fin io.B, s.readMem io.in2 (io.read2 s.pid + j.val) = ys j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 xs ys s hpid hu r1 r2
  subst hpid
  exact (hrun xs ys s hP r1 r2).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : KernelIO₂} {P : Nat → Prop}
    {f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → Fin io.B → ℝ}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 xs ys s hpid hu r1 r2
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 xs ys s hpid hu r1 r2
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 xs ys s hpid hu r1 r2
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end KernelIO₂

namespace KernelIO₃

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : KernelIO₃) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.in3, io.out] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B1 ≤ A.extent io.in1 →
    io.read2 pid + io.B2 ≤ A.extent io.in2 →
    io.read3 pid + io.B3 ≤ A.extent io.in3 →
    io.write pid + io.Bout ≤ A.extent io.out →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ)
      (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B1, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B2, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B3, s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : KernelIO₃) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      io.read1 s.pid + io.B1 ≤ bounds io.in1 →
      io.read2 s.pid + io.B2 ≤ bounds io.in2 →
      io.read3 s.pid + io.B3 ≤ bounds io.in3 →
      io.write s.pid + io.Bout ≤ bounds io.out →
      (∀ p ∈ io.scratch, p.win s.pid + p.len ≤ bounds p.buf) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B1, s.readMem io.in1 (io.read1 s.pid + j.val) = xs j) →
      (∀ j : Fin io.B2, s.readMem io.in2 (io.read2 s.pid + j.val) = ys j) →
      (∀ j : Fin io.B3, s.readMem io.in3 (io.read3 s.pid + j.val) = zs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  subst hpid
  exact (hrun xs ys zs s hP r1 r2 r3).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3 h4 h5) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : KernelIO₃} {P : Nat → Prop}
    {f : (Fin io.B1 → ℝ) → (Fin io.B2 → ℝ) → (Fin io.B3 → ℝ) →
      Fin io.Bout → ℝ}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end KernelIO₃

namespace KernelIO₁ₓ₂

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : KernelIO₁ₓ₂) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out1, io.out2] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read pid + io.Bin ≤ A.extent io.inp →
    io.write1 pid + io.Bout1 ≤ A.extent io.out1 →
    io.write2 pid + io.Bout2 ≤ A.extent io.out2 →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.Bin → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.Bin, s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : KernelIO₁ₓ₂) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      io.read s.pid + io.Bin ≤ bounds io.inp →
      io.write1 s.pid + io.Bout1 ≤ bounds io.out1 →
      io.write2 s.pid + io.Bout2 ≤ bounds io.out2 →
      (∀ p ∈ io.scratch, p.win s.pid + p.len ≤ bounds p.buf) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs : Fin io.Bin → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.Bin, s.readMem io.inp (io.read s.pid + j.val) = xs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 h4 xs s hpid hu r1
  subst hpid
  exact (hrun xs s hP r1).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3 h4) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : KernelIO₁ₓ₂} {P : Nat → Prop}
    {f : (Fin io.Bin → ℝ) → (Fin io.Bout1 → ℝ) × (Fin io.Bout2 → ℝ)}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 h4 xs s hpid hu r1
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 h4 xs s hpid hu r1
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 h4 xs s hpid hu r1
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end KernelIO₁ₓ₂

namespace KernelIO₃ₓ₂

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : KernelIO₃ₓ₂) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.in3, io.out1, io.out2] →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B1 ≤ A.extent io.in1 →
    io.read2 pid + io.B2 ≤ A.extent io.in2 →
    io.read3 pid + io.B3 ≤ A.extent io.in3 →
    io.write1 pid + io.Bout1 ≤ A.extent io.out1 →
    io.write2 pid + io.Bout2 ≤ A.extent io.out2 →
  ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ)
      (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B1, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B2, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B3, s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : KernelIO₃ₓ₂) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      io.read1 s.pid + io.B1 ≤ bounds io.in1 →
      io.read2 s.pid + io.B2 ≤ bounds io.in2 →
      io.read3 s.pid + io.B3 ≤ bounds io.in3 →
      io.write1 s.pid + io.Bout1 ≤ bounds io.out1 →
      io.write2 s.pid + io.Bout2 ≤ bounds io.out2 →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B1, s.readMem io.in1 (io.read1 s.pid + j.val) = xs j) →
      (∀ j : Fin io.B2, s.readMem io.in2 (io.read2 s.pid + j.val) = ys j) →
      (∀ j : Fin io.B3, s.readMem io.in3 (io.read3 s.pid + j.val) = zs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  subst hpid
  exact (hrun xs ys zs s hP r1 r2 r3).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3 h4 h5) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : KernelIO₃ₓ₂} {P : Nat → Prop}
    {f : (Fin io.B1 → ℝ) → (Fin io.B2 → ℝ) → (Fin io.B3 → ℝ) →
      (Fin io.Bout1 → ℝ) × (Fin io.Bout2 → ℝ)}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end KernelIO₃ₓ₂

namespace MaskedKernelIO₁

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : MaskedKernelIO₁) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out] ++ io.scratch.map Prod.fst →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read pid + j.val < A.extent io.inp) →
    (∀ j : Fin io.B, io.writeMask pid j →
      io.write pid + j.val < A.extent io.out) →
    (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.writeMask pid j →
      p.2 pid + j.val < A.extent p.1) →
  ∀ (xs : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : MaskedKernelIO₁) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j → io.read s.pid + j.val < bounds io.inp) →
      (∀ j : Fin io.B, io.writeMask s.pid j →
        io.write s.pid + j.val < bounds io.out) →
      (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.writeMask s.pid j →
        p.2 s.pid + j.val < bounds p.1) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs : Fin io.B → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.inp (io.read s.pid + j.val) = xs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 xs s hpid hu r1
  subst hpid
  exact (hrun xs s hP r1).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : MaskedKernelIO₁} {P : Nat → Prop}
    {f : (Fin io.B → ℝ) → Fin io.B → ℝ}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 xs s hpid hu r1
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 xs s hpid hu r1
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 xs s hpid hu r1
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end MaskedKernelIO₁

namespace MaskedKernelIO₂

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : MaskedKernelIO₂) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.out] ++ io.scratch.map Prod.fst →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read1 pid + j.val < A.extent io.in1) →
    (∀ j : Fin io.B, io.mask pid j → io.read2 pid + j.val < A.extent io.in2) →
    (∀ j : Fin io.B, io.mask pid j → io.write pid + j.val < A.extent io.out) →
    (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.mask pid j →
      p.2 pid + j.val < A.extent p.1) →
  ∀ (xs ys : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : MaskedKernelIO₂) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j → io.read1 s.pid + j.val < bounds io.in1) →
      (∀ j : Fin io.B, io.mask s.pid j → io.read2 s.pid + j.val < bounds io.in2) →
      (∀ j : Fin io.B, io.mask s.pid j → io.write s.pid + j.val < bounds io.out) →
      (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.mask s.pid j →
        p.2 s.pid + j.val < bounds p.1) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs ys : Fin io.B → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.in1 (io.read1 s.pid + j.val) = xs j) →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.in2 (io.read2 s.pid + j.val) = ys j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 h4 xs ys s hpid hu r1 r2
  subst hpid
  exact (hrun xs ys s hP r1 r2).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3 h4) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : MaskedKernelIO₂} {P : Nat → Prop}
    {f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → Fin io.B → ℝ}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 h4 xs ys s hpid hu r1 r2
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 h4 xs ys s hpid hu r1 r2
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 h4 xs ys s hpid hu r1 r2
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end MaskedKernelIO₂

namespace MaskedKernelIO₃ₓ₂

/-- No launch of `io` whose program satisfies `P` overflows an integer type or
accesses memory outside its buffers. -/
def RunsSafely (io : MaskedKernelIO₃ₓ₂) (P : Nat → Prop := io.StandardLaunch) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = io.bufs →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read1 pid + j.val < A.extent io.in1) →
    (∀ j : Fin io.B, io.mask pid j → io.read2 pid + j.val < A.extent io.in2) →
    (∀ j : Fin io.B, io.mask pid j → io.read3 pid + j.val < A.extent io.in3) →
    (∀ j : Fin io.B, io.mask pid j → io.write1 pid + j.val < A.extent io.out1) →
    (∀ j : Fin io.B, io.mask pid j → io.write2 pid + j.val < A.extent io.out2) →
  ∀ (xs ys zs : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    A.UndefShared s₀ →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    (A.flattenKernel io.kernel.toAlgKernel).NoOverflow (A.flattenState s₀) ∧
      ∀ M : TritonConfig, io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀

/-- `RunsSafely` from the kernel on named buffers. `hsafe` is the safety walk
of the real correctness proof. -/
theorem RunsSafely.intro (io : MaskedKernelIO₃ₓ₂) {P : Nat → Prop}
    (hok : (io.kernel.toAlgKernel).FlattenOk)
    (hsafe : ∀ (bounds : RegionBounds) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j → io.read1 s.pid + j.val < bounds io.in1) →
      (∀ j : Fin io.B, io.mask s.pid j → io.read2 s.pid + j.val < bounds io.in2) →
      (∀ j : Fin io.B, io.mask s.pid j → io.read3 s.pid + j.val < bounds io.in3) →
      (∀ j : Fin io.B, io.mask s.pid j → io.write1 s.pid + j.val < bounds io.out1) →
      (∀ j : Fin io.B, io.mask s.pid j → io.write2 s.pid + j.val < bounds io.out2) →
      (io.kernel.toAlgKernel).TraceSafe bounds s)
    (hrun : ∀ (xs ys zs : Fin io.B → ℝ) (s : BlockState), P s.pid →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.in1 (io.read1 s.pid + j.val) = xs j) →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.in2 (io.read2 s.pid + j.val) = ys j) →
      (∀ j : Fin io.B, io.mask s.pid j →
        s.readMem io.in3 (io.read3 s.pid + j.val) = zs j) →
      (io.kernel.toAlgKernel).NoOverflow s) : io.RunsSafely P := by
  intro A hd _ hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  subst hpid
  exact (hrun xs ys zs s hP r1 r2 r3).runsSafely A hd hcov hok (hsafe A.extent s hP h1 h2 h3 h4 h5) hu

/-- Correct with mathematical integers, free of overflow and memory safe:
correct and memory safe with Triton 3.7.1's integers. -/
theorem Implements.toTriton {io : MaskedKernelIO₃ₓ₂} {P : Nat → Prop}
    {f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → (Fin io.B → ℝ) →
      (Fin io.B → ℝ) × (Fin io.B → ℝ)}
    (h : ∀ pid, P pid → io.Implements f) (ho : io.RunsSafely P) (M : TritonConfig) :
    io.ImplementsOn M P f := by
  intro A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨s', he, post⟩ := h pid hP A hd hregs hcov pid h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  obtain ⟨no, safe⟩ := ho A hd hregs hcov pid hP h1 h2 h3 h4 h5 xs ys zs s hpid hu r1 r2 r3
  exact ⟨s', no.exec_eq he M, safe M, post⟩

end MaskedKernelIO₃ₓ₂

end VeriTile.Triton
