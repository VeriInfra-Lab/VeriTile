/-
VeriTile.Triton.Float.IntSimulation

The simulation theorem of the integer modes: a program that has a value in
the strict mode has the same value in every mode.

The strict mode (`MachineModel.strict R`) gives an integer result a value
only when it lies in its Triton type. There every mode agrees on it
(`IntCheck.fit_of_strict`): the exact semantics of `exec`, Triton 3.7.1's
default wrapping (`MachineModel.triton R`) and its `debug=True` checks
(`MachineModel.tritonDebug R`). The theorems below lift that agreement from
one result to expressions, statements, loops and kernels. So a proof that a
kernel runs in the strict mode proves it runs, with the same final state, in
Triton's configurations; the exact proofs of `exec` stay as they are.
-/

import VeriTile.Triton.Float.StepR
import VeriTile.Triton.Core.IntegerFit

namespace VeriTile.Triton

/-- One arm of `evalOpR_of_strict`: unfold both evaluations and match their
binds in order, replacing each strict recursive result by the same result in
the other mode (`ih`). -/
syntax "strict_arm " term : tactic
macro_rules
  | `(tactic| strict_arm $ih) => `(tactic| (
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_round,
        MachineModel.strict_int] at hv ⊢
      repeat' (first
        | exact hv
        | exact ($ih _ _ _ hv)
        | (obtain ⟨_, he, hv⟩ := Option.bind_eq_some_iff.mp hv
           first
           | rw [($ih _ _ _ he), Option.bind_some]
           | rw [he, Option.bind_some])
        | split_ifs at hv ⊢
        | cases hv)))

theorem Op.signedLanesR_mono {R R' : MachineModel} {shape : TileShape} {offset : Op .nat shape}
    {s : BlockState} {offsets : Tile .nat shape} {lanes : TileIndex shape → Int}
    (h : ∀ z, offset.signedOffset? = some z →
      ∀ v, evalOpR R z.op s = some v → evalOpR R' z.op s = some v)
    (hl : offset.signedLanesR R s offsets = some lanes) :
    offset.signedLanesR R' s offsets = some lanes := by
  cases hz : offset.signedOffset? with
  | none => simpa only [Op.signedLanesR, hz] using hl
  | some z =>
      simp only [Op.signedLanesR, hz, Option.bind_eq_bind] at hl ⊢
      obtain ⟨w, hw, hl⟩ := Option.bind_eq_some_iff.mp hl
      rw [h z hz w hw, Option.bind_some]
      exact hl

set_option maxHeartbeats 1600000 in
mutual

/-- An expression with a value in the strict mode has the same value in
every integer mode. -/
theorem evalOpR_of_strict (R : RoundingModel) (md : IntMode) :
    ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape) (s : BlockState)
      (v : Tile dtype shape),
      evalOpR (MachineModel.strict R) op s = some v → evalOpR ⟨R, md⟩ op s = some v
  | _, _, .const _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .constFloat _ _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .constNat _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .constInt _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .constBool _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .negInf, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .programId _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .numPrograms _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ref _ _ _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .arange _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .broadcast e _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .full _ e, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .withPrecision _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .castFloat src dst a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .castFloatTowardZero src dst a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .negFloat dtype a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .absFloat dtype a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .floatToInt .., _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .floatToNat .., _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .castNatToInt a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .castIntToNat a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .castRealToInt8 a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .decodeFloat8E5 dst a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .add _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sub _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .mul _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .div _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .divRN _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .floorDiv _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .mod _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .bitAnd _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .uniform32 word, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .rand _ seed offsets, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .randTensor _ seed offsets, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .bitOr _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .bitXor _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .shiftLeft _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .shiftIn _ _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .shiftRight _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .exp a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceExp a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceLog a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceExpm1 a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceTanh a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceLog1p a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .exp2 a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .log a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .log2 a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sigmoid a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sqrt a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sqrtRN a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .rsqrt a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdeviceRsqrt a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .tanh a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sin a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .cos a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .tan a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .atan a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .cosh a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sinh a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .erf a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .minPosInf a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .lt _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .le _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .eq _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .gt _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ge _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ne _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .boolAnd _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .boolOr _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .boolNot a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .max2 _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .maximumFloat _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .minimumFloat _ _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .pow _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .libdevicePowi _ a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceMin _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceMax _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceMaxNat _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceMaxInt _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceSumInt _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceSum _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceSumBool _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceBitNat _ _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceSumTyped _ _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reduceMaxTyped _ _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .scan _ _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .scanInt _ _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .argMax _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .argMaxInt _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .argMaxTyped _ _ a _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .indexedMaxValue _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .argMin _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sort _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .bitonicMerge _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .sortInt _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .bitonicMergeInt _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .dot a b _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .dotTyped _ _ _ a b _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .dotAcc _ _ _ a b acc _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .dotInt a b _, s => by
      intro v hv
      simp only [evalOpR, MachineModel.strict_int, Option.bind_eq_bind, Option.pure_def] at hv
      obtain ⟨va, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨vb, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨r, hr, hv⟩ := Option.bind_eq_some_iff.mp hv
      cases hv
      have ha' := evalOpR_of_strict R md a s va ha
      have hb' := evalOpR_of_strict R md b s vb hb
      obtain ⟨rfl, -⟩ := IntCheck.fitAll_strict_eq _ hr
      cases md
      case exact =>
        simp only [evalOpR, ha', hb', Option.bind_eq_bind, Option.bind_some]
      all_goals
        simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, ha', hb', Option.bind_some,
          IntCheck.fitAll_of_strict _ hr]
  | _, _, .expandDim _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .where c a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ite c a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .natRequire c a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .intRequire c a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .natFit c a, s => by
      intro v hv
      simp only [evalOpR, MachineModel.strict_int, Option.bind_eq_bind, Option.pure_def] at hv
      obtain ⟨va, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨r, hr, hv⟩ := Option.bind_eq_some_iff.mp hv
      cases hv
      have ha' := evalOpR_of_strict R md a s va ha
      obtain ⟨rfl, hmod⟩ := c.fitNatAll_strict_eq hr
      cases md
      case exact =>
        simp only [evalOpR]
        split
        · exact ha'
        · rename_i hs
          simp only [ha', Option.bind_eq_bind, Option.bind_some]
          have hu : c.ty.signed = false := by
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hs; exact hs.1
          congr 2
          funext i
          exact hmod hu i
      all_goals
        simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, ha', Option.bind_some,
          c.fitNatAll_of_strict hr]
  | _, _, .intFit c a, s => by
      intro v hv
      simp only [evalOpR, MachineModel.strict_int, Option.bind_eq_bind, Option.pure_def] at hv
      obtain ⟨va, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨r, hr, hv⟩ := Option.bind_eq_some_iff.mp hv
      cases hv
      have ha' := evalOpR_of_strict R md a s va ha
      obtain ⟨rfl, hmod⟩ := c.fitAll_strict_eq hr
      cases md
      case exact =>
        simp only [evalOpR]
        split
        · exact ha'
        · rename_i hs
          simp only [ha', Option.bind_eq_bind, Option.bind_some]
          have hu : c.ty.signed = false := by
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hs; exact hs.1
          congr 2
          funext i
          exact hmod hu i
      all_goals
        simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, ha', Option.bind_some,
          c.fitAll_of_strict hr]
  | _, _, .transpose a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .reshape _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .remap _ _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .join a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .gather outSh f a b, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .split _ a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ptrBase _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ptrAdd _ p o, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ptrAddInt _ p o, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .ptrSub _ p o, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .makeBlockPtr _ _ _ _ _ _, _ => by strict_arm (evalOpR_of_strict R md)
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def] at hv ⊢
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨l, hl, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md base s b hb, Option.bind_some,
        evalOpR_of_strict_list R md offsets s l hl, Option.bind_some]
      exact hv
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def] at hv ⊢
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨l, hl, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨k, hk, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md base s b hb, Option.bind_some,
        evalOpR_of_strict_list R md strides s l hl, Option.bind_some,
        evalOpR_of_strict_list R md offsets s k hk, Option.bind_some]
      exact hv
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def] at hv ⊢
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨e, he, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨l, hl, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨k, hk, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md base s b hb, Option.bind_some,
        evalOpR_of_strict_list R md shape s e he, Option.bind_some,
        evalOpR_of_strict_list R md strides s l hl, Option.bind_some,
        evalOpR_of_strict_list R md offsets s k hk, Option.bind_some]
      exact hv
  | _, _, .advanceBlockPtr p _, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .advanceBlockPtrDyn p ds, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def] at hv ⊢
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨l, hl, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md p s b hb, Option.bind_some,
        evalOpR_of_strict_list R md ds s l hl, Option.bind_some]
      exact hv
  | _, _, .load _ (.region region off) .none padding, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .load dt (.region region off) (.mask m) padding, s => by
      intro v hv
      rw [evalOpR_load_region_mask] at hv ⊢
      simp only [Option.bind_eq_bind, MachineModel.strict_round] at hv ⊢
      obtain ⟨offs, ho, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨lanes, hl, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨masks, hm, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md off s offs ho, Option.bind_some,
        Op.signedLanesR_mono (fun z hz w hw =>
          have := z.small
          evalOpR_of_strict R md z.op s w hw) hl, Option.bind_some,
        evalOpR_of_strict R md m s masks hm, Option.bind_some]
      exact hv
  | _, _, .load _ (.region region off) (.maskOther m other) padding, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .load _ (.ptr p) .none padding, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .load dt (.ptr p) (.mask m) padding, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_round,
        MachineModel.strict_int] at hv ⊢
      obtain ⟨ptrs, hp, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨masks, hm, hv⟩ := Option.bind_eq_some_iff.mp hv
      have hp' := evalOpR_of_strict R md p s ptrs hp
      have hm' := evalOpR_of_strict R md m s masks hm
      simp only [hm, Option.bind_some] at hv
      simp only [hp', hm', Option.bind_some]
      split_ifs at hv ⊢
      · try simp only [Option.bind_some] at hv ⊢
        first
          | exact hv
          | (obtain ⟨o, ho, hv⟩ := Option.bind_eq_some_iff.mp hv
             rw [evalOpR_of_strict R md _ s o ho, Option.bind_some]
             exact hv)
      · simp at hv
  | _, _, .load _ (.ptr p) (.maskOther m other) padding, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_round,
        MachineModel.strict_int] at hv ⊢
      obtain ⟨ptrs, hp, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨masks, hm, hv⟩ := Option.bind_eq_some_iff.mp hv
      have hp' := evalOpR_of_strict R md p s ptrs hp
      have hm' := evalOpR_of_strict R md m s masks hm
      simp only [hm, Option.bind_some] at hv
      simp only [hp', hm', Option.bind_some]
      split_ifs at hv ⊢
      · try simp only [Option.bind_some] at hv ⊢
        first
          | exact hv
          | (obtain ⟨o, ho, hv⟩ := Option.bind_eq_some_iff.mp hv
             rw [evalOpR_of_strict R md _ s o ho, Option.bind_some]
             exact hv)
      · simp at hv
  | _, _, .load _ (.blockPtr p _) .none padding, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .load dt (.blockPtr p _) (.mask m) padding, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_round,
        MachineModel.strict_int] at hv ⊢
      obtain ⟨ptrs, hp, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨masks, hm, hv⟩ := Option.bind_eq_some_iff.mp hv
      have hp' := evalOpR_of_strict R md p s ptrs hp
      have hm' := evalOpR_of_strict R md m s masks hm
      simp only [hm, Option.bind_some] at hv
      simp only [hp', hm', Option.bind_some]
      split_ifs at hv ⊢
      · try simp only [Option.bind_some] at hv ⊢
        first
          | exact hv
          | (obtain ⟨o, ho, hv⟩ := Option.bind_eq_some_iff.mp hv
             rw [evalOpR_of_strict R md _ s o ho, Option.bind_some]
             exact hv)
      · simp at hv
  | _, _, .load _ (.blockPtr p _) (.maskOther m other) padding, s => by
      intro v hv
      simp only [evalOpR, Option.bind_eq_bind, Option.pure_def, MachineModel.strict_round,
        MachineModel.strict_int] at hv ⊢
      obtain ⟨ptrs, hp, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨masks, hm, hv⟩ := Option.bind_eq_some_iff.mp hv
      have hp' := evalOpR_of_strict R md p s ptrs hp
      have hm' := evalOpR_of_strict R md m s masks hm
      simp only [hm, Option.bind_some] at hv
      simp only [hp', hm', Option.bind_some]
      split_ifs at hv ⊢
      · try simp only [Option.bind_some] at hv ⊢
        first
          | exact hv
          | (obtain ⟨o, ho, hv⟩ := Option.bind_eq_some_iff.mp hv
             rw [evalOpR_of_strict R md _ s o ho, Option.bind_some]
             exact hv)
      · simp at hv
  | _, _, .natToReal a, s => by strict_arm (evalOpR_of_strict R md)
  | _, _, .intToReal a, s => by strict_arm (evalOpR_of_strict R md)
termination_by dtype shape op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> omega)

/-- `evalOpR_of_strict` across the `List.mapM` of the block-pointer offsets. -/
theorem evalOpR_of_strict_list (R : RoundingModel) (md : IntMode) {dtype : TileDType} :
    ∀ (ops : List (Op dtype [])) (s : BlockState) (l : List (TileCarrier dtype)),
    ops.mapM (fun off => (evalOpR (MachineModel.strict R) off s).bind
      fun v => some (v.data PUnit.unit)) = some l →
    ops.mapM (fun off => (evalOpR ⟨R, md⟩ off s).bind
      fun v => some (v.data PUnit.unit)) = some l
  | [], _, l, h => h
  | off :: rest, s, l, h => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.pure_def] at h ⊢
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨va, hva, ha⟩ := Option.bind_eq_some_iff.mp ha
      obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.mp h
      rw [evalOpR_of_strict R md off s va hva, Option.bind_some, ha, Option.bind_some,
        evalOpR_of_strict_list R md rest s t ht, Option.bind_some]
      exact h
termination_by ops _ _ => sizeOf ops
decreasing_by all_goals (simp_wf <;> omega)

end


/-- A strict atomic sum with a value is that sum, on either integer carrier. -/
private theorem atomic_fitNat_strict_eq (c : IntCheck) {n r : Nat}
    (h : c.fitNat .strict n = some r) : r = n := by
  unfold IntCheck.fitNat at h
  cases hs : c.fit .strict (n : Int) with
  | none => rw [hs] at h; cases h
  | some x =>
      rw [hs] at h
      have hx := (c.fit_strict_eq hs).1
      subst hx
      simp at h
      exact h.symm

/-- Where the strict mode reads an atomic sum exactly (`none`), so does every
mode. -/
theorem IntMode.atomicFit?_of_strict_none {w : Option IntCheck} {d : TileDType}
    (h : IntMode.strict.atomicFit? w d = none) (md : IntMode) :
    md.atomicFit? w d = none := by
  cases md <;> cases w <;> cases d <;> first | rfl | (simp [IntMode.atomicFit?] at h)

/-- Where the strict mode fits an atomic sum, every other mode either reads it
exactly — and a strict value is the exact sum — or fits it to the same value. -/
theorem IntMode.atomicFit?_of_strict_some {w : Option IntCheck} {d : TileDType}
    {f : TileCarrier d → Option (TileCarrier d)}
    (h : IntMode.strict.atomicFit? w d = some f) (md : IntMode) :
    (md.atomicFit? w d = none ∧ ∀ v r, f v = some r → r = v) ∨
      (∃ g, md.atomicFit? w d = some g ∧ ∀ v r, f v = some r → g v = some r) := by
  cases w with
  | none => simp at h
  | some c =>
    cases d <;> simp only [IntMode.atomicFit?, Option.some.injEq, reduceCtorEq] at h
    · -- the signed carrier
      subst h
      cases md
      · exact Or.inl ⟨rfl, fun v r hv => (IntCheck.fit_strict_eq _ hv).1⟩
      all_goals exact Or.inr ⟨_, rfl, fun v r hv => IntCheck.fit_of_strict _ hv _⟩
    · -- the natural carrier
      subst h
      cases md
      · exact Or.inl ⟨rfl, fun v r hv => atomic_fitNat_strict_eq _ hv⟩
      all_goals exact Or.inr ⟨_, rfl, fun v r hv => IntCheck.fitNat_of_strict _ hv _⟩

/-- A lane fold that succeeds under one step function succeeds, to the same
state, under any step function that agrees with it wherever it succeeds. -/
theorem List.foldlM_option_of_imp {α β : Type} :
    ∀ (l : List α) {f g : β → α → Option β},
      (∀ acc i r, f acc i = some r → g acc i = some r) →
      ∀ s r, l.foldlM f s = some r → l.foldlM g s = some r
  | [], _, _, _, s, r, h => h
  | i :: l, f, g, hfg, s, r, h => by
      simp only [List.foldlM_cons, Option.bind_eq_bind] at h ⊢
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      rw [hfg _ _ _ ha, Option.bind_some]
      exact List.foldlM_option_of_imp l hfg a r h

/-- A lane fold that succeeds under a partial step function equals the pure
fold of a total step function that agrees with it wherever it succeeds. -/
theorem List.foldl_of_foldlM_option {α β : Type} :
    ∀ (l : List α) {f : β → α → Option β} {g : β → α → β},
      (∀ acc i r, f acc i = some r → g acc i = r) →
      ∀ s r, l.foldlM f s = some r → l.foldl g s = r
  | [], _, _, _, s, r, h => by simpa using h
  | i :: l, f, g, hfg, s, r, h => by
      simp only [List.foldlM_cons, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      simp only [List.foldl_cons, hfg _ _ _ ha]
      exact List.foldl_of_foldlM_option l hfg a r h

/-- One arm of `stepStmtR_of_strict`: as `strict_arm`, with the statement-list
induction hypothesis for nested bodies. -/
syntax "strict_stmt_arm " term ", " term : tactic
macro_rules
  | `(tactic| strict_stmt_arm $ihop, $ihst) => `(tactic| (
      intro s' hv
      simp only [stepStmtR, Option.bind_eq_bind, Option.pure_def, Option.bind_map,
        Function.comp_def, MachineModel.strict_round, MachineModel.strict_int] at hv ⊢
      repeat' (first
        | exact hv
        | exact ($ihst _ _ _ hv)
        | (obtain ⟨_, he, hv⟩ := Option.bind_eq_some_iff.mp hv
           first
           | rw [($ihop _ _ _ he), Option.bind_some]
           | rw [he, Option.bind_some])
        | split_ifs at hv ⊢
        | cases hv)))

/-- The bind chain of an atomic arm after its integer branch is chosen: as
`strict_stmt_arm` without unfolding, stopping at the lane fold. -/
syntax "strict_bind_loop " term ", " ident : tactic
macro_rules
  | `(tactic| strict_bind_loop $ihop, $hv:ident) => `(tactic| (
      simp only [Option.bind_eq_bind, Option.pure_def, Option.bind_map,
        Function.comp_def, MachineModel.strict_round] at $hv:ident ⊢
      repeat' (first
        | exact $hv:ident
        | (obtain ⟨_, he, $hv:ident⟩ := Option.bind_eq_some_iff.mp $hv:ident
           first
           | rw [($ihop _ _ _ he), Option.bind_some]
           | rw [he, Option.bind_some])
        | (obtain ⟨_, he, $hv:ident⟩ := Option.map_eq_some_iff.mp $hv:ident
           first
           | rw [($ihop _ _ _ he), Option.map_some]
           | rw [he, Option.map_some]))))

set_option maxHeartbeats 1600000 in
mutual

/-- A statement that steps in the strict mode steps to the same state in
every integer mode. -/
theorem stepStmtR_of_strict (R : RoundingModel) (md : IntMode) :
    ∀ (st : Stmt) (s s' : BlockState),
      stepStmtR (MachineModel.strict R) st s = some s' → stepStmtR ⟨R, md⟩ st s = some s'
  | .assign _ _ _ _, _ => by
      strict_stmt_arm (evalOpR_of_strict R md), (stepStmtsR_of_strict R md)
  | .store _ _ mem _ mask, _ => by
      cases mem <;> cases mask <;>
        strict_stmt_arm (evalOpR_of_strict R md), (stepStmtsR_of_strict R md)
  | @Stmt.atomicAdd dtype _ _ mem _ mask width, _ => by
      intro s' hv
      rw [stepStmtR.eq_def] at hv ⊢
      simp only [MachineModel.strict_int] at hv ⊢
      cases hs : IntMode.strict.atomicFit? width dtype with
      | none =>
          -- Both modes read the sum exactly.
          simp only [hs] at hv
          simp only [IntMode.atomicFit?_of_strict_none hs md]
          cases mem <;> cases mask <;>
            strict_bind_loop (evalOpR_of_strict R md), hv
      | some f =>
          simp only [hs] at hv
          rcases IntMode.atomicFit?_of_strict_some hs md with ⟨hmd, hf⟩ | ⟨g, hmd, hf⟩
          · -- The exact mode: the strict lane fold is the exact fold.
            simp only [hmd]
            cases mem <;> cases mask <;>
              strict_bind_loop (evalOpR_of_strict R md), hv
            all_goals try
              (obtain ⟨hvalid, hv⟩ := Option.ite_none_right_eq_some.mp hv
               rw [ite_eq_left hvalid])
            all_goals
              refine congrArg some (List.foldl_of_foldlM_option _ ?_ _ _ hv)
              intro acc i r h
              split_ifs at h ⊢
              · obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp h
                rw [hf _ _ hx]
              · exact Option.some.inj h
          · -- A fitting mode: every strict lane sum fits to the same value.
            simp only [hmd]
            cases mem <;> cases mask <;>
              strict_bind_loop (evalOpR_of_strict R md), hv
            all_goals try
              (obtain ⟨hvalid, hv⟩ := Option.ite_none_right_eq_some.mp hv
               rw [ite_eq_left hvalid])
            all_goals
              refine List.foldlM_option_of_imp _ ?_ _ _ hv
              intro acc i r h
              split_ifs at h ⊢
              · obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp h
                rw [hf _ _ hx]
                rfl
              · exact h
  | .atomicRMW _ _ _ _ _ _ _ _ _, _ => by
      intro s' hv
      simpa only [stepStmtR] using hv
  | .forLoop idx n body, s => by
      intro s' hv
      simp only [stepStmtR] at hv ⊢
      exact stepForLoopAuxR_of_strict R md idx 0 n body s s' hv
  | .forRange idx start stop step body, s => by
      intro s' hv
      simp only [stepStmtR] at hv ⊢
      split at hv
      · rename_i hl
        rw [ite_eq_left (MachineModel.loopEnds_of_strict hl md)]
        exact stepForRangeAuxR_of_strict R md idx start stop step body s s' hv
      · cases hv
  | .forRangeDyn idx start stop step body, s => by
      intro s' hv
      simp only [stepStmtR, Option.bind_eq_bind] at hv ⊢
      obtain ⟨a, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨c, hc, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md start s a ha, Option.bind_some,
        evalOpR_of_strict R md stop s b hb, Option.bind_some,
        evalOpR_of_strict R md step s c hc, Option.bind_some]
      split at hv
      · rename_i hl
        rw [ite_eq_left (MachineModel.loopEnds_of_strict hl md)]
        exact stepForRangeAuxR_of_strict R md idx _ _ _ body s s' hv
      · cases hv
  | .forRangeInt idx start stop step body, s => by
      intro s' hv
      simp only [stepStmtR, Option.bind_eq_bind] at hv ⊢
      obtain ⟨a, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨b, hb, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨c, hc, hv⟩ := Option.bind_eq_some_iff.mp hv
      rw [evalOpR_of_strict R md start s a ha, Option.bind_some,
        evalOpR_of_strict R md stop s b hb, Option.bind_some,
        evalOpR_of_strict R md step s c hc, Option.bind_some]
      split at hv
      · rename_i hl
        rw [ite_eq_left (MachineModel.loopEnds_of_strict hl md)]
        exact stepForRangeIntAuxR_of_strict R md idx _ _ _ body s s' hv
      · cases hv
  | .whileLoop cond body, s => by
      intro s' hv
      rw [stepStmtR_whileLoop] at hv ⊢
      exact hv.imp fun n h => stepWhileAuxR_of_strict R md cond body n s s' h
  | .ifThen _ body, s => by
      strict_stmt_arm (evalOpR_of_strict R md), (stepStmtsR_of_strict R md)
  | .ifThenElse _ thenBody elseBody, s => by
      strict_stmt_arm (evalOpR_of_strict R md), (stepStmtsR_of_strict R md)
termination_by st _ => (sizeOf st, 0)
decreasing_by
  all_goals simp_wf
  all_goals (try omega)
  all_goals (have : 0 < sizeOf idx := by cases idx; simp)
  all_goals omega

/-- `stepStmtR_of_strict` for statement lists. -/
theorem stepStmtsR_of_strict (R : RoundingModel) (md : IntMode) :
    ∀ (l : List Stmt) (s s' : BlockState),
      stepStmtsR (MachineModel.strict R) l s = some s' → stepStmtsR ⟨R, md⟩ l s = some s'
  | [], _, _, h => by simpa only [stepStmtsR] using h
  | st :: rest, s, s', h => by
      rw [stepStmtsR] at h ⊢
      split at h
      · rename_i t ht
        rw [stepStmtR_of_strict R md st s t ht]
        exact stepStmtsR_of_strict R md rest t s' h
      · cases h
termination_by l _ => (sizeOf l, 0)
decreasing_by all_goals (simp_wf; omega)

theorem stepForLoopAuxR_of_strict (R : RoundingModel) (md : IntMode)
    (idx : RegName) (start n : Nat) (body : List Stmt) :
    ∀ (s s' : BlockState),
      stepForLoopAuxR (MachineModel.strict R) idx start n body s = some s' →
      stepForLoopAuxR ⟨R, md⟩ idx start n body s = some s'
  | s, s', h => by
      rw [stepForLoopAuxR] at h ⊢
      split_ifs at h ⊢
      · dsimp only at h ⊢
        split at h
        · rename_i t ht
          rw [stepStmtsR_of_strict R md body _ t ht]
          exact stepForLoopAuxR_of_strict R md idx (start + 1) n body t s' h
        · cases h
      · exact h
termination_by _ => (sizeOf body + 1, n - start)
decreasing_by all_goals omega

theorem stepForRangeAuxR_of_strict (R : RoundingModel) (md : IntMode)
    (idx : RegName) (cur stop step : Nat) (body : List Stmt) :
    ∀ (s s' : BlockState),
      stepForRangeAuxR (MachineModel.strict R) idx cur stop step body s = some s' →
      stepForRangeAuxR ⟨R, md⟩ idx cur stop step body s = some s'
  | s, s', h => by
      rw [stepForRangeAuxR] at h ⊢
      split_ifs at h ⊢
      · dsimp only at h ⊢
        split at h
        · rename_i t ht
          rw [stepStmtsR_of_strict R md body _ t ht]
          exact stepForRangeAuxR_of_strict R md idx (cur + step) stop step body t s' h
        · cases h
      · exact h
termination_by _ => (sizeOf body + 1, stop - cur)
decreasing_by all_goals omega

theorem stepForRangeIntAuxR_of_strict (R : RoundingModel) (md : IntMode)
    (idx : RegName) (cur stop : Int) (step : Nat) (body : List Stmt) :
    ∀ (s s' : BlockState),
      stepForRangeIntAuxR (MachineModel.strict R) idx cur stop step body s = some s' →
      stepForRangeIntAuxR ⟨R, md⟩ idx cur stop step body s = some s'
  | s, s', h => by
      rw [stepForRangeIntAuxR] at h ⊢
      split_ifs at h ⊢
      · dsimp only at h ⊢
        split at h
        · rename_i t ht
          rw [stepStmtsR_of_strict R md body _ t ht]
          exact stepForRangeIntAuxR_of_strict R md idx (cur + step) stop step body t s' h
        · cases h
      · exact h
termination_by _ => (sizeOf body + 1, (stop - cur).toNat)
decreasing_by all_goals omega

theorem stepWhileAuxR_of_strict (R : RoundingModel) (md : IntMode)
    (cond : Op .bool []) (body : List Stmt) (n : Nat) (s s' : BlockState)
    (h : stepWhileAuxR (MachineModel.strict R) cond body n s = some s') :
    stepWhileAuxR ⟨R, md⟩ cond body n s = some s' := by
  match n with
  | 0 => simp [stepWhileAuxR] at h
  | n + 1 =>
      rw [stepWhileAuxR] at h ⊢
      dsimp only at h ⊢
      split at h
      · cases h
      · rename_i c hc
        simp only [evalOpR_of_strict R md cond s c hc]
        split_ifs at h ⊢
        · split at h
          · rename_i t ht
            rw [stepStmtsR_of_strict R md body _ t ht]
            exact stepWhileAuxR_of_strict R md cond body n t s' h
          · cases h
        · exact h
termination_by (sizeOf body, n)
decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-- **The simulation theorem.** A kernel that runs in the strict mode runs to
the same final state in every integer mode. -/
theorem execR_of_strict (R : RoundingModel) (md : IntMode) {k : Kernel} {s s' : BlockState}
    (h : execR (MachineModel.strict R) k s = some s') : execR ⟨R, md⟩ k s = some s' := by
  unfold execR shapeGuard at h ⊢
  split_ifs at h ⊢
  exact stepStmtsR_of_strict R md k.body s s' h

/-- Triton 3.7.1's default configuration (`debug=False`). -/
theorem execR_triton_of_strict (R : RoundingModel) {k : Kernel} {s s' : BlockState}
    (h : execR (MachineModel.strict R) k s = some s') : execR (triton R) k s = some s' :=
  execR_of_strict R .wrap h

/-- Triton 3.7.1 with `debug=True`. -/
theorem execR_tritonDebug_of_strict (R : RoundingModel) {k : Kernel} {s s' : BlockState}
    (h : execR (MachineModel.strict R) k s = some s') :
    execR (MachineModel.tritonDebug R) k s = some s' :=
  execR_of_strict R .trap h

/-- The exact integers of `⊨[R]`. -/
theorem execR_exact_of_strict (R : RoundingModel) {k : Kernel} {s s' : BlockState}
    (h : execR (MachineModel.strict R) k s = some s') : execR R k s = some s' :=
  execR_of_strict R .exact h

end VeriTile.Triton
