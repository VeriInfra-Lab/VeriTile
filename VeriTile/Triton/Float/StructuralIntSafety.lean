/-
VeriTile.Triton.Float.StructuralIntSafety

Memory safety of the structural execution does not depend on the integer mode:
an expression, statement or kernel with a strict run is safe in one mode
exactly when it is safe in another.
-/

import VeriTile.Triton.Float.StructuralIntSimulation

namespace VeriTile.Triton.FP.Structural
open Safety

set_option allowUnsafeReducibility true in
attribute [local irreducible] evalOp safeOp evalOffsets evalDeltas

/-- Two modes agree on an expression that has a strict value. -/
theorem evalOp_agree {α : Type} [Inhabited α] (M : Algebra α) (m n : IntMode)
    (p : Option ComputeDType) {dtype : TileDType} {shape : TileShape} (op : Op dtype shape)
    (s : State α) (v : Values α dtype shape) (h : evalOp (M.withInt .strict) p op s = some v) :
    evalOp (M.withInt m) p op s = evalOp (M.withInt n) p op s :=
  (evalOp_strict_le M m p op s v h).trans (evalOp_strict_le M n p op s v h).symm

/-- Splits the strict evaluation into its parts and transfers each child. -/
macro "strict_safe_arm " ih:term:max ihs:term:max : tactic => `(tactic| (
  intro v hv hs
  try simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Option.map_eq_some_iff] at hv
  try casesm* _ ∧ _, ∃ _, _
  try simp only [safeOp] at hs ⊢
  repeat' apply And.intro
  all_goals first
    | trivial
    | exact $ih _ _ _ _ _ (by assumption) hs
    | exact $ih _ _ _ _ _ (by assumption) hs.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2
    | exact $ih _ _ _ _ _ (by assumption) hs.2.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.2
    | exact $ih _ _ _ _ _ (by assumption) hs.2.2.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.2.2.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.2.2.2
    | exact $ih _ _ _ _ _ (by assumption) (by assumption)
    | exact $ihs _ _ _ _ _ (by assumption) hs.2
    | exact $ihs _ _ _ _ _ (by assumption) hs.2.1
    | exact $ihs _ _ _ _ _ (by assumption) hs.2.2
    | exact $ihs _ _ _ _ _ (by assumption) hs.2.2.1
    | exact $ihs _ _ _ _ _ (by assumption) hs.2.2.2
    | exact $ih _ _ _ _ _ (by assumption) (by assumption)
    | exact $ihs _ _ _ _ _ (by assumption) (by assumption)))

/-- A load: address, mask and fallback have strict values, so both modes test
the same lanes at the same addresses. -/
macro "strict_safe_load " agree:term:max ih:term:max : tactic => `(tactic| (
  intro v hv hs
  try simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Option.map_eq_some_iff] at hv
  try casesm* _ ∧ _, ∃ _, _
  simp only [safeOp, addressSafe, maskActive] at hs ⊢
  repeat' apply And.intro
  all_goals first
    | trivial
    | exact $ih _ _ _ _ _ (by assumption) hs.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.1.1
    | exact $ih _ _ _ _ _ (by assumption) hs.2.1.2
    | (have h := hs.2.2
       repeat (first
         | rw [($agree _ _ _ _ (by assumption))] at h)
       exact h)
    | (have h := hs.2
       repeat (first
         | rw [($agree _ _ _ _ (by assumption))] at h)
       exact h)))

set_option maxHeartbeats 3200000 in
mutual

/-- An expression with a strict value has the same safe accesses in every
integer mode. -/
theorem safeOp_mode {α : Type} [Inhabited α] (M : Algebra α) (m n : IntMode)
    (p : Option ComputeDType) (bounds : RegionName → Nat) :
    ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape) (s : State α)
      (v : Values α dtype shape), evalOp (M.withInt .strict) p op s = some v →
      safeOp (M.withInt m) p bounds s op → safeOp (M.withInt n) p bounds s op
  | _, _, .const _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .constFloat _ _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .constNat _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .constInt _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .constBool _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .negInf, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .programId _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .numPrograms _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ref _ _ _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .arange _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .broadcast e _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .full _ e, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .withPrecision _ q x, s => by
      cases q <;> strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .castFloat src dst a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .castFloatTowardZero src dst a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .negFloat dtype a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .absFloat dtype a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .floatToInt q _ _ x, s => by
      intro v hv hs
      rcases q with _ | _ | _ <;>
      · simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
        obtain ⟨_, _, w, hw, _⟩ := hv
        simp only [safeOp, precisionContext] at hs ⊢
        refine ⟨safeOp_mode M m n _ _ _ _ _ hw hs.1, ?_⟩
        rw [evalOp_agree M n m _ _ _ _ hw]
        exact hs.2
  | _, _, .floatToNat q _ _ x, s => by
      intro v hv hs
      rcases q with _ | _ | _ <;>
      · simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
        obtain ⟨_, _, w, hw, _⟩ := hv
        simp only [safeOp, precisionContext] at hs ⊢
        refine ⟨safeOp_mode M m n _ _ _ _ _ hw hs.1, ?_⟩
        rw [evalOp_agree M n m _ _ _ _ hw]
        exact hs.2
  | _, _, .castNatToInt a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .castIntToNat a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .castRealToInt8 a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .decodeFloat8E5 dst a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .add _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sub _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .mul _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .div _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .divRN _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .floorDiv _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .mod _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .bitAnd _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .uniform32 word, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .rand _ seed offsets, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .randTensor _ seed offsets, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .bitOr _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .bitXor _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .shiftLeft _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .shiftIn _ _ _ x y, s => by
      intro v hv hs
      simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
      obtain ⟨_, hx, _, hy, _⟩ := hv
      simp only [safeOp] at hs ⊢
      refine ⟨safeOp_mode M m n _ _ _ _ _ hx hs.1, safeOp_mode M m n _ _ _ _ _ hy hs.2.1, ?_⟩
      rw [evalOp_agree M n m _ _ _ _ hy]
      exact hs.2.2
  | _, _, .shiftRight _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .exp a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceExp a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceLog a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceExpm1 a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceTanh a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceLog1p a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .exp2 a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .log a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .log2 a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sigmoid a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sqrt a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sqrtRN a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .rsqrt a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdeviceRsqrt a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .tanh a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sin a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .cos a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .tan a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .atan a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .cosh a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sinh a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .erf a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .minPosInf a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .lt _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .le _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .eq _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .gt _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ge _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ne _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .boolAnd _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .boolOr _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .boolNot a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .max2 _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .maximumFloat _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .minimumFloat _ _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .pow _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .libdevicePowi _ x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceMin _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceMax _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceMaxNat _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceMaxInt _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceSumInt _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceSum _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceSumBool _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceBitNat _ _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceSumTyped _ _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reduceMaxTyped _ _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .scan _ _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .scanInt _ _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .argMax _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .argMaxInt _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .argMaxTyped _ _ x q, s => by
      rcases q with _ | _ | _ <;> strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .indexedMaxValue _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .argMin _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sort _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .bitonicMerge _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .sortInt _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .bitonicMergeInt _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .dot a b _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .dotTyped _ _ _ a b _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .dotAcc _ _ _ a b acc _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .dotInt a b _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .expandDim _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .where c x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ite c x y, s => by
      intro v hv hs
      simp only [evalOp, Option.bind_eq_bind] at hv
      obtain ⟨vc, hc, hv⟩ := Option.bind_eq_some_iff.mp hv
      simp only [safeOp] at hs ⊢
      refine ⟨safeOp_mode M m n _ bounds c s vc hc hs.1, fun w hw => ?_⟩
      have hb := evalOp_strict_le M n _ c s vc hc
      have ha := evalOp_strict_le M m _ c s vc hc
      obtain rfl : vc = w := Option.some.inj (hb.symm.trans hw)
      have hs' := hs.2 vc ha
      split at hv
      · rename_i h; rw [ite_eq_left h] at hs' ⊢; exact safeOp_mode M m n _ bounds x s v hv hs'
      · rename_i h; rw [ite_eq_right h] at hs' ⊢; exact safeOp_mode M m n _ bounds y s v hv hs'
  | _, _, .natRequire c x, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .intRequire c x, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .natFit c x, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .intFit c x, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .transpose a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .reshape _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .remap _ _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .join x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .gather outSh f x y, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .split _ a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ptrBase _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ptrAdd _ p o, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ptrAddInt _ p o, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .ptrSub _ p o, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .makeBlockPtr _ _ _ _ _ _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by strict_safe_arm (safeOp_mode M m n) (safeOffsets_mode M m n)
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .advanceBlockPtr p _, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .advanceBlockPtrDyn p ds, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .load _ (.region region off) .none padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load dt (.region region off) (.mask cond) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load _ (.region region off) (.maskOther cond other) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load _ (.ptr p) .none padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load dt (.ptr p) (.mask cond) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load _ (.ptr p) (.maskOther cond other) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load _ (.blockPtr p _) .none padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load dt (.blockPtr p _) (.mask cond) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .load _ (.blockPtr p _) (.maskOther cond other) padding, s => by strict_safe_load (evalOp_agree M m n) (safeOp_mode M m n)
  | _, _, .natToReal a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
  | _, _, .intToReal a, s => by strict_safe_arm (safeOp_mode M m n) (safeDeltas_mode M m n)
termination_by _ _ op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> omega)

theorem safeOffsets_mode {α : Type} [Inhabited α] (M : Algebra α) (m n : IntMode)
    (p : Option ComputeDType) (bounds : RegionName → Nat) :
    ∀ (es : List (Op .nat [])) (s : State α) (l : List Nat),
      evalOffsets (M.withInt .strict) p es s = some l →
      (∀ e ∈ es, safeOp (M.withInt m) p bounds s e) → ∀ e ∈ es, safeOp (M.withInt n) p bounds s e
  | [], _, _, _, _ => fun _ h => nomatch h
  | e :: rest, s, l, hv, hs => by
      simp only [evalOffsets, Option.bind_eq_bind] at hv
      obtain ⟨v, he, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨w, hr, -⟩ := Option.bind_eq_some_iff.mp hv
      simp only [List.forall_mem_cons] at hs ⊢
      exact ⟨safeOp_mode M m n p bounds e s v he hs.1, safeOffsets_mode M m n p bounds rest s w hr hs.2⟩
termination_by es _ => sizeOf es
decreasing_by all_goals (simp_wf <;> omega)

theorem safeDeltas_mode {α : Type} [Inhabited α] (M : Algebra α) (m n : IntMode)
    (p : Option ComputeDType) (bounds : RegionName → Nat) :
    ∀ (es : List (Op .int [])) (s : State α) (l : List Int),
      evalDeltas (M.withInt .strict) p es s = some l →
      (∀ e ∈ es, safeOp (M.withInt m) p bounds s e) → ∀ e ∈ es, safeOp (M.withInt n) p bounds s e
  | [], _, _, _, _ => fun _ h => nomatch h
  | e :: rest, s, l, hv, hs => by
      simp only [evalDeltas, Option.bind_eq_bind] at hv
      obtain ⟨v, he, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨w, hr, -⟩ := Option.bind_eq_some_iff.mp hv
      simp only [List.forall_mem_cons] at hs ⊢
      exact ⟨safeOp_mode M m n p bounds e s v he hs.1, safeDeltas_mode M m n p bounds rest s w hr hs.2⟩
termination_by es _ => sizeOf es
decreasing_by all_goals (simp_wf <;> omega)

end

end VeriTile.Triton.FP.Structural
