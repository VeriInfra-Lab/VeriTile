/-
VeriTile.Triton.Float.StructuralIntSimulation

The simulation theorem of the integer modes for the structural execution: a
program that has a value in the strict mode has the same value in every mode,
and its memory accesses are backed in every mode if they are in one.

It is the structural counterpart of `IntSimulation`. A proof about exact
integers together with a strict run gives the same result in Triton 3.7.1's
configurations.
-/

import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Triton.Core.IntegerFit

namespace VeriTile.Triton.FP.Structural

/-- Where `x` has a value, `y` has the same value. -/
def OptionLe {β : Type*} (x y : Option β) : Prop := ∀ v, x = some v → y = some v

namespace OptionLe

theorem refl {β : Type*} (x : Option β) : OptionLe x x := fun _ h => h

theorem none {β : Type*} (y : Option β) : OptionLe Option.none y := fun _ h => nomatch h

theorem bind {β γ : Type*} {x y : Option β} {f g : β → Option γ} (h : OptionLe x y)
    (hf : ∀ v, OptionLe (f v) (g v)) : OptionLe (x.bind f) (y.bind g) := by
  intro r hr
  obtain ⟨v, hv, hr⟩ := Option.bind_eq_some_iff.mp hr
  rw [h v hv]
  exact hf v r hr

theorem map {β γ : Type*} {x y : Option β} {f : β → γ} (h : OptionLe x y) :
    OptionLe (x.map f) (y.map f) := by
  intro r hr
  obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp hr
  rw [h v hv]
  rfl

theorem ite {β : Type*} {c : Prop} [Decidable c] {x y x' y' : Option β} (h : OptionLe x x')
    (h' : OptionLe y y') : OptionLe (if c then x else y) (if c then x' else y') := by
  split <;> assumption

theorem foldlM {β γ : Type*} (l : List γ) {f g : β → γ → Option β}
    (h : ∀ a i, OptionLe (f a i) (g a i)) : ∀ s, OptionLe (l.foldlM f s) (l.foldlM g s) := by
  induction l with
  | nil => exact fun s => .refl _
  | cons i l ih =>
      intro s
      simp only [List.foldlM_cons, Option.bind_eq_bind]
      exact .bind (h s i) ih

end OptionLe

/-- Matches the two evaluations bind by bind, closing recursive results with
the simulation theorem for smaller expressions. -/
macro "strict_le_loop " op:term:max offs:term:max ds:term:max : tactic => `(tactic|
  repeat' (first
    | exact OptionLe.refl _
    | exact $op _ _ _
    | exact $offs _ _ _
    | exact $ds _ _ _
    | exact OptionLe.none _
    | (refine OptionLe.bind ?_ fun _ => ?_)
    | (refine OptionLe.map ?_)
    | (refine OptionLe.ite ?_ ?_)))

macro "strict_le_arm " op:term:max offs:term:max ds:term:max : tactic => `(tactic| (
  simp only [evalOp, Option.bind_eq_bind, Option.pure_def]
  strict_le_loop $op $offs $ds))

set_option maxHeartbeats 3200000 in
mutual

/-- An expression with a value in the strict mode has the same value in every
integer mode. -/
theorem evalOp_strict_le {α : Type} [Inhabited α] (M : Algebra α) (md : IntMode)
    (p : Option ComputeDType) :
    ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape) (s : State α),
      OptionLe (evalOp (M.withInt .strict) p op s) (evalOp (M.withInt md) p op s)
  | _, _, .const _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .constFloat _ _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .constNat _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .constInt _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .constBool _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .negInf, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .programId _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .numPrograms _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ref _ _ _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .arange _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .broadcast e _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .full _ e, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .withPrecision _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .castFloat src dst a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .castFloatTowardZero src dst a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .negFloat dtype a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .absFloat dtype a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .floatToInt .., s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .floatToNat .., s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .castNatToInt a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .castIntToNat a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .castRealToInt8 a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .decodeFloat8E5 dst a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .add _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sub _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .mul _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .div _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .divRN _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .floorDiv _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .mod _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .bitAnd _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .uniform32 word, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .rand _ seed offsets, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .randTensor _ seed offsets, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .bitOr _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .bitXor _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .shiftLeft _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .shiftIn _ _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .shiftRight _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .exp a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceExp a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceLog a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceExpm1 a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceTanh a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceLog1p a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .exp2 a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .log a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .log2 a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sigmoid a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sqrt a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sqrtRN a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .rsqrt a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdeviceRsqrt a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .tanh a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sin a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .cos a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .tan a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .atan a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .cosh a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sinh a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .erf a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .minPosInf a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .lt _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .le _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .eq _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .gt _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ge _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ne _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .boolAnd _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .boolOr _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .boolNot a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .max2 _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .maximumFloat _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .minimumFloat _ _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .pow _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .libdevicePowi _ a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceMin _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceMax _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceMaxNat _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceMaxInt _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceSumInt _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceSum _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceSumBool _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceBitNat _ _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceSumTyped _ _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reduceMaxTyped _ _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .scan _ _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .scanInt _ _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .argMax _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .argMaxInt _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .argMaxTyped _ _ a _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .indexedMaxValue _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .argMin _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sort _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .bitonicMerge _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .sortInt _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .bitonicMergeInt _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .dot a b _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .dotTyped _ _ _ a b _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .dotAcc _ _ _ a b acc _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .dotInt a b _, s => by
      simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind]
      refine .bind (evalOp_strict_le M md p _ s) fun va => .bind (evalOp_strict_le M md p _ s) fun vb =>
        .bind (.refl _) fun r => ?_
      intro v hv
      obtain ⟨rfl, -⟩ := IntCheck.fitAll_strict_eq _ hv
      cases md
      case exact => rfl
      all_goals exact IntCheck.fitAll_of_strict _ hv _
  | _, _, .expandDim _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .where c a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ite c a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .natRequire c a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .intRequire c a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .natFit c a, s => by
      intro v hv
      simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind] at hv
      obtain ⟨va, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      have ha' := evalOp_strict_le M md p a s va ha
      obtain ⟨rfl, hmod⟩ := c.fitNatAll_strict_eq hv
      cases md
      case exact =>
        simp only [evalOp, Algebra.withInt_int]
        split
        · exact ha'
        · rename_i hs
          have hu : c.ty.signed = Bool.false := by
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hs; exact hs.1
          simp only [ha', Option.bind_eq_bind, Option.bind_some]
          exact congrArg some (funext fun i => hmod hu i)
      all_goals
        simp only [evalOp, Algebra.withInt_int, ha', Option.bind_eq_bind, Option.bind_some,
          c.fitNatAll_of_strict hv]
  | _, _, .intFit c a, s => by
      intro v hv
      simp only [evalOp, Algebra.withInt_int, Option.bind_eq_bind] at hv
      obtain ⟨va, ha, hv⟩ := Option.bind_eq_some_iff.mp hv
      have ha' := evalOp_strict_le M md p a s va ha
      obtain ⟨rfl, hmod⟩ := c.fitAll_strict_eq hv
      cases md
      case exact =>
        simp only [evalOp, Algebra.withInt_int]
        split
        · exact ha'
        · rename_i hs
          have hu : c.ty.signed = Bool.false := by
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hs; exact hs.1
          simp only [ha', Option.bind_eq_bind, Option.bind_some]
          exact congrArg some (funext fun i => hmod hu i)
      all_goals
        simp only [evalOp, Algebra.withInt_int, ha', Option.bind_eq_bind, Option.bind_some,
          c.fitAll_of_strict hv]
  | _, _, .transpose a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .reshape _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .remap _ _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .join a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .gather outSh f a b, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .split _ a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ptrBase _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ptrAdd _ p o, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ptrAddInt _ p o, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .ptrSub _ p o, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .makeBlockPtr _ _ _ _ _ _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .advanceBlockPtr p _, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .advanceBlockPtrDyn p ds, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.region region off) .none padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load dt (.region region off) (.mask m) padding, s => by
      simp only [evalOp, signedLanes_eq, Option.bind_eq_bind, Option.pure_def]
      cases off.signedOffset? with
      | none => strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
      | some z =>
          have := z.small
          strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.region region off) (.maskOther m other) padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.ptr p) .none padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load dt (.ptr p) (.mask m) padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.ptr p) (.maskOther m other) padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.blockPtr p _) .none padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load dt (.blockPtr p _) (.mask m) padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .load _ (.blockPtr p _) (.maskOther m other) padding, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .natToReal a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
  | _, _, .intToReal a, s => by strict_le_arm (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
termination_by _ _ op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> omega)

theorem evalOffsets_strict_le {α : Type} [Inhabited α] (M : Algebra α) (md : IntMode)
    (p : Option ComputeDType) : ∀ (es : List (Op .nat [])) (s : State α),
      OptionLe (evalOffsets (M.withInt .strict) p es s) (evalOffsets (M.withInt md) p es s)
  | [], _ => .refl _
  | e :: rest, s => by
      simp only [evalOffsets, Option.bind_eq_bind, Option.pure_def]
      strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
termination_by es _ => sizeOf es
decreasing_by all_goals (simp_wf <;> omega)

theorem evalDeltas_strict_le {α : Type} [Inhabited α] (M : Algebra α) (md : IntMode)
    (p : Option ComputeDType) : ∀ (es : List (Op .int [])) (s : State α),
      OptionLe (evalDeltas (M.withInt .strict) p es s) (evalDeltas (M.withInt md) p es s)
  | [], _ => .refl _
  | e :: rest, s => by
      simp only [evalDeltas, Option.bind_eq_bind, Option.pure_def]
      strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)
termination_by es _ => sizeOf es
decreasing_by all_goals (simp_wf <;> omega)

end

end VeriTile.Triton.FP.Structural
