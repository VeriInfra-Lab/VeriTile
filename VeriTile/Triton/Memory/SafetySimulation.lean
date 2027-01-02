/-
VeriTile.Triton.Memory.SafetySimulation

Memory safety in every integer mode. A kernel that runs in the strict mode
computes the same addresses in every mode (`evalOpR_of_strict`), so its
accesses are safe in every mode once they are safe in the strict one
(`Kernel.traceSafeR_of_strict`).
-/

import VeriTile.Triton.Memory.FlattenR
import VeriTile.Triton.Float.IntSimulation

namespace VeriTile.Triton

variable {R : RoundingModel} {bounds : RegionBounds}

/-- The mask of an access, when it has one, has a strict value. -/
def MaskOpt.StrictRuns (R : RoundingModel) (s : BlockState) {dtype : TileDType} {shape : TileShape} :
    MaskOpt dtype shape → Prop
  | .none => True
  | .mask m | .maskOther m _ => ∃ v, evalOpR (MachineModel.strict R) m s = some v

/-- The address of an access has a strict value. -/
def MemAccess.StrictRuns (R : RoundingModel) (s : BlockState) {dtype : TileDType} {shape : TileShape} :
    MemAccess dtype shape → Prop
  | .region _ p => ∃ v, evalOpR (MachineModel.strict R) p s = some v
  | .ptr p => ∃ v, evalOpR (MachineModel.strict R) p s = some v
  | .blockPtr p _ => ∃ v, evalOpR (MachineModel.strict R) p s = some v

theorem MaskOpt.activeR_of_strict (md : IntMode) {dtype : TileDType} {shape : TileShape}
    {s : BlockState} {mask : MaskOpt dtype shape} {i : TileIndex shape}
    (h : mask.ActiveR ⟨R, md⟩ s i) (run : mask.StrictRuns R s) :
    mask.ActiveR (MachineModel.strict R) s i := by
  cases mask with
  | none => trivial
  | mask m | maskOther m _ =>
      obtain ⟨v, hv, hi⟩ := h
      obtain ⟨w, hw⟩ := run
      obtain rfl : w = v := Option.some.inj ((evalOpR_of_strict R md m s w hw).symm.trans hv)
      exact ⟨w, hw, hi⟩

/-- An access whose address and mask have strict values reaches the same
addresses in every mode. -/
theorem MemAccess.activeAddressSafeR_of_strict (md : IntMode) {dtype : TileDType}
    {shape : TileShape} {s : BlockState} {mem : MemAccess dtype shape} {mask : MaskOpt dtype shape}
    (h : mem.ActiveAddressSafeR (MachineModel.strict R) bounds s
      (mask.ActiveR (MachineModel.strict R) s))
    (address : mem.StrictRuns R s) (run : mask.StrictRuns R s) :
    mem.ActiveAddressSafeR ⟨R, md⟩ bounds s (mask.ActiveR ⟨R, md⟩ s) := by
  cases mem with
  | region _ p | ptr p =>
      obtain ⟨w, hw⟩ := address
      intro v hv i hi
      obtain rfl : w = v := Option.some.inj ((evalOpR_of_strict R md p s w hw).symm.trans hv)
      exact h w hw i (MaskOpt.activeR_of_strict md hi run)
  | blockPtr p _ =>
      obtain ⟨w, hw⟩ := address
      intro v hv i hi bp idx hb
      obtain rfl : w = v := Option.some.inj ((evalOpR_of_strict R md p s w hw).symm.trans hv)
      exact h w hw i (MaskOpt.activeR_of_strict md hi run) hb

/-- Every member of a scalar list that evaluates has a value. -/
private theorem mapM_members {dtype : TileDType} {M : MachineModel} {s : BlockState} :
    ∀ {ops : List (Op dtype [])} {l : List (TileCarrier dtype)},
      ops.mapM (fun off => (evalOpR M off s).bind fun v => some (v.data PUnit.unit)) = some l →
      ∀ off ∈ ops, ∃ v, evalOpR M off s = some v
  | [], _, _, _, h => by cases h
  | op :: rest, l, h, off, mem => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨t, ht, -⟩ := Option.bind_eq_some_iff.mp h
      rcases List.mem_cons.mp mem with rfl | mem
      · obtain ⟨v, hv, -⟩ := Option.bind_eq_some_iff.mp ha
        exact ⟨v, hv⟩
      · exact mapM_members ht off mem

set_option linter.unusedSimpArgs false in
set_option maxHeartbeats 1600000 in
/-- An expression that has a strict value and is safe in the strict mode is
safe in every mode. -/
theorem Op.safeAtR_of_strict (md : IntMode) :
    ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape) (s : BlockState)
      (v : Tile dtype shape), evalOpR (MachineModel.strict R) op s = some v →
      op.SafeAtR (MachineModel.strict R) bounds s → op.SafeAtR ⟨R, md⟩ bounds s
  | _, _, .const _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .constFloat _ _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .constNat _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .constInt _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .constBool _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .negInf, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .programId _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .numPrograms _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .ref _ _ _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .arange _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h4, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h5, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        Op.safeAtR_of_strict md _ s _ h3 hs.2.2.1,
        Op.safeAtR_of_strict md _ s _ h4 hs.2.2.2.1,
        Op.safeAtR_of_strict md _ s _ h5 hs.2.2.2.2⟩
  | _, _, .uniform32 word, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .rand _ seed offsets, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .randTensor _ seed offsets, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .broadcast e _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .full _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .withPrecision _ _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      exact Op.safeAtR_of_strict md _ s _ hv hs
  | _, _, .castFloat _ _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .castFloatTowardZero _ _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .castNatToInt e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .negFloat _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .absFloat _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .floatToInt _ _ _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, fun w hw =>
        hs.2 w (h1.trans ((evalOpR_of_strict R md _ s _ h1).symm.trans hw))⟩
  | _, _, .floatToNat _ _ _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, fun w hw =>
        hs.2 w (h1.trans ((evalOpR_of_strict R md _ s _ h1).symm.trans hw))⟩
  | _, _, .castIntToNat e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .castRealToInt8 e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, fun w hw =>
        hs.2 w (h1.trans ((evalOpR_of_strict R md _ s _ h1).symm.trans hw))⟩
  | _, _, .decodeFloat8E5 _ e, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .add _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .sub _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .mul _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .div _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .divRN _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .floorDiv _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .mod _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .bitAnd _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .bitOr _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .bitXor _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .shiftLeft _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .shiftIn _ _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2.1, fun w hw =>
        hs.2.2 w (h2.trans ((evalOpR_of_strict R md _ s _ h2).symm.trans hw))⟩
  | _, _, .shiftRight _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .exp a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceExp a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceLog a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceExpm1 a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceTanh a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceLog1p a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .exp2 a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .log a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .log2 a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sigmoid a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sqrt a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sqrtRN a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .rsqrt a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .libdeviceRsqrt a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .tanh a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sin a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .cos a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .tan a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .atan a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .cosh a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sinh a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .erf a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .minPosInf a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .lt _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .le _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .eq _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .gt _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .ge _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .ne _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .boolAnd _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .boolOr _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .boolNot a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .max2 _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .maximumFloat _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .minimumFloat _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .pow _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .libdevicePowi _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .where c a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        Op.safeAtR_of_strict md _ s _ h3 hs.2.2⟩
  | _, _, .natRequire c a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .intRequire c a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .natFit _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .intFit _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceMin _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceMax _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceMaxNat _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceMaxInt _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceSumInt _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceSum _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceSumBool _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceBitNat _ _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceSumTyped _ _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reduceMaxTyped _ _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .scan _ _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .scanInt _ _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .argMax _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .argMaxInt _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .argMaxTyped _ _ a _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .indexedMaxValue _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .argMin _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sort _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .bitonicMerge _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .sortInt _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .bitonicMergeInt _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .dot a b _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .dotAcc _ _ _ a b acc _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        Op.safeAtR_of_strict md _ s _ h3 hs.2.2⟩
  | _, _, .dotTyped _ _ _ a b _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .dotInt a b _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .transpose a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .reshape _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .remap _ _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .join a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .gather _ _ a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .split _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .expandDim _ a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .ptrBase _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .ptrAdd _ ptr off, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .ptrAddInt _ ptr off, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1,
        Op.safeAtR_of_strict md _ s _ h2 hs.2⟩
  | _, _, .makeBlockPtr _ _ _ _ _ _, s => by intro _ _ _; simp only [Op.SafeAtR]
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .advanceBlockPtr ptr _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .natToReal a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .intToReal a, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact Op.safeAtR_of_strict md _ s _ h1 hs
  | _, _, .ite c a b, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      refine ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, fun w hw => ?_⟩
      obtain rfl := Option.some.inj ((evalOpR_of_strict R md c s _ h1).symm.trans hw)
      have h := hs.2 _ h1
      split_ifs at hv h ⊢
      · exact Op.safeAtR_of_strict md _ s _ hv h
      · exact Op.safeAtR_of_strict md _ s _ hv h
  | _, _, .ptrSub bc ptr off, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      refine ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, Op.safeAtR_of_strict md _ s _ h2 hs.2.1, fun p o hp ho => ?_⟩
      obtain rfl := Option.some.inj ((evalOpR_of_strict R md ptr s _ h1).symm.trans hp)
      obtain rfl := Option.some.inj ((evalOpR_of_strict R md off s _ h2).symm.trans ho)
      exact hs.2.2 _ _ h1 h2
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, (fun o mem => (mapM_members h2 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2 o mem))⟩
  | _, _, .advanceBlockPtrDyn ptr deltas, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, (fun o mem => (mapM_members h2 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2 o mem))⟩
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, (fun o mem => (mapM_members h2 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2.1 o mem)),
        (fun o mem => (mapM_members h3 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2.2 o mem))⟩
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h4, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, (fun o mem => (mapM_members h2 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2.1 o mem)),
        (fun o mem => (mapM_members h3 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2.2.1 o mem)),
        (fun o mem => (mapM_members h4 o mem).elim fun _ h => Op.safeAtR_of_strict md o s _ h (hs.2.2.2 o mem))⟩
  | _, _, .load _ (.region _ p) .none _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, trivial,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ trivial⟩
  | _, _, .load _ (.region _ p) (.mask m) _, s => by
      intro v hv hs
      rw [evalOpR_load_region_mask] at hv
      simp only [Option.bind_eq_bind] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, _, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
  | _, _, .load _ (.region _ p) (.maskOther m o) _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, ⟨Op.safeAtR_of_strict md _ s _ h2 hs.2.1.1, Op.safeAtR_of_strict md _ s _ h3 hs.2.1.2⟩,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
  | _, _, .load _ (.ptr p) .none _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, trivial,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ trivial⟩
  | _, _, .load _ (.ptr p) (.mask m) _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
  | _, _, .load _ (.ptr p) (.maskOther m o) _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      split_ifs at hv
      swap
      · simp at hv
      simp only [h2, Option.bind_some] at hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, ⟨Op.safeAtR_of_strict md _ s _ h2 hs.2.1.1, Op.safeAtR_of_strict md _ s _ h3 hs.2.1.2⟩,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
  | _, _, .load _ (.blockPtr p _) .none _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, trivial,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ trivial⟩
  | _, _, .load _ (.blockPtr p _) (.mask m) _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, Op.safeAtR_of_strict md _ s _ h2 hs.2.1,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
  | _, _, .load _ (.blockPtr p _) (.maskOther m o) _, s => by
      intro v hv hs
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_int,
        Option.bind_some] at hv
      simp only [Op.SafeAtR] at hs ⊢
      obtain ⟨_, h1, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨_, h2, hv⟩ := Option.bind_eq_some_iff.mp hv
      split_ifs at hv
      swap
      · simp at hv
      simp only [h2, Option.bind_some] at hv
      obtain ⟨_, h3, hv⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨Op.safeAtR_of_strict md _ s _ h1 hs.1, ⟨Op.safeAtR_of_strict md _ s _ h2 hs.2.1.1, Op.safeAtR_of_strict md _ s _ h3 hs.2.1.2⟩,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2 ⟨_, h1⟩ ⟨_, h2⟩⟩
termination_by _ _ op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> first | omega |
  (have := List.sizeOf_lt_of_mem (by assumption : _ ∈ (_ : List (Op _ []))); omega))

theorem MemAccess.safeAtR_of_strict (md : IntMode) {dtype : TileDType} {shape : TileShape}
    {s : BlockState} {mem : MemAccess dtype shape} (run : mem.StrictRuns R s)
    (h : mem.SafeAtR (MachineModel.strict R) bounds s) : mem.SafeAtR ⟨R, md⟩ bounds s := by
  cases mem <;> exact run.elim fun v hv => Op.safeAtR_of_strict md _ s v hv h

theorem MaskOpt.safeAtR_of_strict (md : IntMode) {dtype : TileDType} {shape : TileShape}
    {s : BlockState} {mask : MaskOpt dtype shape} (run : mask.StrictRuns R s)
    (h : mask.SafeAtR (MachineModel.strict R) bounds s) : mask.SafeAtR ⟨R, md⟩ bounds s := by
  cases mask with
  | none => trivial
  | mask m | maskOther m _ => exact run.elim fun v hv => Op.safeAtR_of_strict md _ s v hv h

/-- The value, mask and address of a store or an atomic that steps in the
strict mode have strict values. -/
macro "strict_access_runs " h:ident : tactic => `(tactic| (
  simp only [Option.bind_eq_bind, Option.bind_map, Function.comp_def, Option.bind_some] at $h:ident
  obtain ⟨_, h1, $h:ident⟩ := Option.bind_eq_some_iff.mp $h:ident
  first
    | (obtain ⟨_, h2, $h:ident⟩ := Option.bind_eq_some_iff.mp $h:ident
       obtain ⟨_, h3, -⟩ := Option.bind_eq_some_iff.mp $h:ident
       exact ⟨⟨_, h1⟩, ⟨_, h3⟩, ⟨_, h2⟩⟩)
    | (obtain ⟨_, h3, -⟩ := Option.bind_eq_some_iff.mp $h:ident
       exact ⟨⟨_, h1⟩, ⟨_, h3⟩, trivial⟩)))

private theorem store_runs {dtype : TileDType} {shape : TileShape} {mem : MemAccess dtype shape}
    {val : Op dtype shape} {mask : MaskOpt dtype shape} {s s' : BlockState}
    (h : stepStmtR (MachineModel.strict R) (.store dtype shape mem val mask) s = some s') :
    (∃ v, evalOpR (MachineModel.strict R) val s = some v) ∧ mem.StrictRuns R s ∧
      mask.StrictRuns R s := by
  cases mem <;> cases mask <;> simp only [stepStmtR] at h <;> strict_access_runs h

private theorem atomicAdd_runs {dtype : TileDType} {nd : NumericDType dtype} {shape : TileShape}
    {mem : MemAccess dtype shape} {val : Op dtype shape} {mask : MaskOpt dtype shape}
    {width : Option IntCheck} {s s' : BlockState}
    (h : stepStmtR (MachineModel.strict R) (.atomicAdd nd shape mem val mask width) s = some s') :
    (∃ v, evalOpR (MachineModel.strict R) val s = some v) ∧ mem.StrictRuns R s ∧
      mask.StrictRuns R s := by
  rw [stepStmtR.eq_def] at h
  cases hw : (MachineModel.strict R).int.atomicFit? width dtype <;> simp only [hw] at h <;>
    cases mem <;> cases mask <;> strict_access_runs h

mutual

/-- A statement that steps in the strict mode and is safe there is safe in
every mode. -/
theorem Stmt.traceSafeR_of_strict (md : IntMode) : ∀ (st : Stmt) (s s' : BlockState),
    stepStmtR (MachineModel.strict R) st s = some s' →
    st.TraceSafeR (MachineModel.strict R) bounds s → st.TraceSafeR ⟨R, md⟩ bounds s
  | .assign _ _ _ e, s, s', h, hs => by
      simp only [stepStmtR, Option.bind_eq_bind] at h
      obtain ⟨_, h1, -⟩ := Option.bind_eq_some_iff.mp h
      rw [Stmt.TraceSafeR] at hs ⊢
      exact Op.safeAtR_of_strict md e s _ h1 hs
  | .store _ _ mem val mask, s, s', h, hs => by
      obtain ⟨⟨_, h1⟩, h2, h3⟩ := store_runs h
      rw [Stmt.TraceSafeR] at hs ⊢
      exact ⟨MemAccess.safeAtR_of_strict md h2 hs.1, Op.safeAtR_of_strict md val s _ h1 hs.2.1,
        MaskOpt.safeAtR_of_strict md h3 hs.2.2.1,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2.2 h2 h3⟩
  | .atomicAdd _ _ mem val mask _, s, s', h, hs => by
      obtain ⟨⟨_, h1⟩, h2, h3⟩ := atomicAdd_runs h
      rw [Stmt.TraceSafeR] at hs ⊢
      exact ⟨MemAccess.safeAtR_of_strict md h2 hs.1, Op.safeAtR_of_strict md val s _ h1 hs.2.1,
        MaskOpt.safeAtR_of_strict md h3 hs.2.2.1,
        MemAccess.activeAddressSafeR_of_strict md hs.2.2.2 h2 h3⟩
  | .atomicRMW _ _ _ _ _ _ _ _ _, s, s', _, hs => by
      rw [Stmt.TraceSafeR] at hs ⊢
      exact hs
  | .forLoop idx n body, s, s', h, hs => by
      simp only [stepStmtR] at h
      rw [Stmt.TraceSafeR] at hs ⊢
      exact Stmt.forLoopTraceSafeR_of_strict md idx 0 n body s s' h hs
  | .forRange idx start stop step body, s, s', h, hs => by
      simp only [stepStmtR] at h
      rw [Stmt.TraceSafeR] at hs ⊢
      split at h
      · exact Stmt.forRangeTraceSafeR_of_strict md idx start stop step body s s' h hs
      · cases h
  | .forRangeDyn idx start stop step body, s, s', h, hs => by
      simp only [stepStmtR, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      rw [Stmt.TraceSafeR] at hs ⊢
      obtain ⟨h1, h2, h3, h4⟩ := hs
      refine ⟨Op.safeAtR_of_strict md _ s _ ha h1, Op.safeAtR_of_strict md _ s _ hb h2,
        Op.safeAtR_of_strict md _ s _ hc h3, ?_⟩
      simp only [ha, hb, hc] at h4
      simp only [evalOpR_of_strict R md _ s _ ha, evalOpR_of_strict R md _ s _ hb,
        evalOpR_of_strict R md _ s _ hc]
      split at h
      · exact Stmt.forRangeTraceSafeR_of_strict md idx _ _ _ body s s' h h4
      · cases h
  | .forRangeInt idx start stop step body, s, s', h, hs => by
      simp only [stepStmtR, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      rw [Stmt.TraceSafeR] at hs ⊢
      obtain ⟨h1, h2, h3, h4⟩ := hs
      refine ⟨Op.safeAtR_of_strict md _ s _ ha h1, Op.safeAtR_of_strict md _ s _ hb h2,
        Op.safeAtR_of_strict md _ s _ hc h3, ?_⟩
      simp only [ha, hb, hc] at h4
      simp only [evalOpR_of_strict R md _ s _ ha, evalOpR_of_strict R md _ s _ hb,
        evalOpR_of_strict R md _ s _ hc]
      split at h
      · exact Stmt.forRangeIntTraceSafeR_of_strict md idx _ _ _ body s s' h h4
      · cases h
  | .whileLoop c body, s, s', h, hs => by
      rw [stepStmtR_whileLoop] at h
      obtain ⟨k, h⟩ := h
      rw [Stmt.TraceSafeR] at hs ⊢
      exact fun n => Stmt.whileTraceSafeR_of_strict md c body k n s s' h (hs n)
  | .ifThen c body, s, s', h, hs => by
      simp only [stepStmtR, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      rw [Stmt.TraceSafeR] at hs ⊢
      obtain ⟨h1, h2⟩ := hs
      refine ⟨Op.safeAtR_of_strict md _ s _ ha h1, ?_⟩
      simp only [ha] at h2
      simp only [evalOpR_of_strict R md _ s _ ha]
      split_ifs at h h2 ⊢
      · exact Stmt.traceSafeListR_of_strict md body s s' h h2
  | .ifThenElse c tb eb, s, s', h, hs => by
      simp only [stepStmtR, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      rw [Stmt.TraceSafeR] at hs ⊢
      obtain ⟨h1, h2⟩ := hs
      refine ⟨Op.safeAtR_of_strict md _ s _ ha h1, ?_⟩
      simp only [ha] at h2
      simp only [evalOpR_of_strict R md _ s _ ha]
      split_ifs at h h2 ⊢
      · exact Stmt.traceSafeListR_of_strict md tb s s' h h2
      · exact Stmt.traceSafeListR_of_strict md eb s s' h h2
  termination_by st _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

theorem Stmt.traceSafeListR_of_strict (md : IntMode) : ∀ (l : List Stmt) (s s' : BlockState),
    stepStmtsR (MachineModel.strict R) l s = some s' →
    Stmt.TraceSafeListR (MachineModel.strict R) bounds l s → Stmt.TraceSafeListR ⟨R, md⟩ bounds l s
  | [], _, _, _, _ => by rw [Stmt.TraceSafeListR]; trivial
  | st :: rest, s, s', h, hs => by
      rw [stepStmtsR] at h
      rw [Stmt.TraceSafeListR] at hs ⊢
      split at h
      · rename_i t ht
        simp only [ht] at hs
        simp only [stepStmtR_of_strict R md st s t ht]
        exact ⟨Stmt.traceSafeR_of_strict md st s t ht hs.1,
          Stmt.traceSafeListR_of_strict md rest t s' h hs.2⟩
      · cases h
  termination_by l _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

theorem Stmt.forLoopTraceSafeR_of_strict (md : IntMode) (idx : RegName) (start n : Nat)
    (body : List Stmt) (s s' : BlockState)
    (h : stepForLoopAuxR (MachineModel.strict R) idx start n body s = some s')
    (hs : Stmt.forLoopTraceSafeR (MachineModel.strict R) bounds idx start n body s) :
    Stmt.forLoopTraceSafeR ⟨R, md⟩ bounds idx start n body s := by
  rw [stepForLoopAuxR] at h
  dsimp only at h
  rw [Stmt.forLoopTraceSafeR] at hs ⊢
  split_ifs at h hs ⊢
  · split at h
    · rename_i t ht
      simp only [ht] at hs
      simp only [stepStmtsR_of_strict R md body _ t ht]
      exact ⟨Stmt.traceSafeListR_of_strict md body _ t ht hs.1,
        Stmt.forLoopTraceSafeR_of_strict md idx (start + 1) n body t s' h hs.2⟩
    · cases h
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals omega

theorem Stmt.forRangeTraceSafeR_of_strict (md : IntMode) (idx : RegName) (cur stop step : Nat)
    (body : List Stmt) (s s' : BlockState)
    (h : stepForRangeAuxR (MachineModel.strict R) idx cur stop step body s = some s')
    (hs : Stmt.forRangeTraceSafeR (MachineModel.strict R) bounds idx cur stop step body s) :
    Stmt.forRangeTraceSafeR ⟨R, md⟩ bounds idx cur stop step body s := by
  rw [stepForRangeAuxR] at h
  dsimp only at h
  rw [Stmt.forRangeTraceSafeR] at hs ⊢
  split_ifs at h hs ⊢
  · split at h
    · rename_i t ht
      simp only [ht] at hs
      simp only [stepStmtsR_of_strict R md body _ t ht]
      exact ⟨Stmt.traceSafeListR_of_strict md body _ t ht hs.1,
        Stmt.forRangeTraceSafeR_of_strict md idx (cur + step) stop step body t s' h hs.2⟩
    · cases h
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals omega

theorem Stmt.forRangeIntTraceSafeR_of_strict (md : IntMode) (idx : RegName) (cur stop : Int)
    (step : Nat) (body : List Stmt) (s s' : BlockState)
    (h : stepForRangeIntAuxR (MachineModel.strict R) idx cur stop step body s = some s')
    (hs : Stmt.forRangeIntTraceSafeR (MachineModel.strict R) bounds idx cur stop step body s) :
    Stmt.forRangeIntTraceSafeR ⟨R, md⟩ bounds idx cur stop step body s := by
  rw [stepForRangeIntAuxR] at h
  dsimp only at h
  rw [Stmt.forRangeIntTraceSafeR] at hs ⊢
  split_ifs at h hs ⊢
  · split at h
    · rename_i t ht
      simp only [ht] at hs
      simp only [stepStmtsR_of_strict R md body _ t ht]
      exact ⟨Stmt.traceSafeListR_of_strict md body _ t ht hs.1,
        Stmt.forRangeIntTraceSafeR_of_strict md idx (cur + step) stop step body t s' h hs.2⟩
    · cases h
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals omega

theorem Stmt.whileTraceSafeR_of_strict (md : IntMode) (c : Op .bool []) (body : List Stmt)
    (k n : Nat) (s s' : BlockState)
    (h : stepWhileAuxR (MachineModel.strict R) c body k s = some s')
    (hs : Stmt.whileTraceSafeR (MachineModel.strict R) bounds c body n s) :
    Stmt.whileTraceSafeR ⟨R, md⟩ bounds c body n s := by
  match k, n with
  | 0, _ => simp [stepWhileAuxR] at h
  | k + 1, 0 => rw [Stmt.whileTraceSafeR]; trivial
  | k + 1, n + 1 =>
      rw [stepWhileAuxR] at h
      dsimp only at h
      rw [Stmt.whileTraceSafeR] at hs ⊢
      split at h
      · cases h
      · rename_i a ha
        obtain ⟨h1, h2⟩ := hs
        refine ⟨Op.safeAtR_of_strict md _ s _ ha h1, ?_⟩
        simp only [ha] at h2
        simp only [evalOpR_of_strict R md _ s _ ha]
        split_ifs at h h2 ⊢
        · split at h
          · rename_i t ht
            simp only [ht] at h2
            simp only [stepStmtsR_of_strict R md body _ t ht]
            exact ⟨Stmt.traceSafeListR_of_strict md body _ t ht h2.1,
              Stmt.whileTraceSafeR_of_strict md c body k n t s' h h2.2⟩
          · cases h
  termination_by (sizeOf body, k)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-- **Safety in every integer mode.** The accesses of a kernel that runs in the
strict mode are in bounds in every mode once they are in the strict one. -/
theorem Kernel.traceSafeR_of_strict (md : IntMode) {k : Kernel} {s s' : BlockState}
    (h : execR (MachineModel.strict R) k s = some s')
    (hs : k.TraceSafeR (MachineModel.strict R) bounds s) : k.TraceSafeR ⟨R, md⟩ bounds s := by
  unfold execR shapeGuard at h
  split at h
  · exact Stmt.traceSafeListR_of_strict md k.body s s' h hs
  · cases h

end VeriTile.Triton
