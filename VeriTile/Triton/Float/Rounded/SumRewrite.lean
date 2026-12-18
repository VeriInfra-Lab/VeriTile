import VeriTile.Triton.Float.Rounded.Model
import VeriTile.Triton.Float.ReductionSchedule

/-! Rearranging a sum is sound for every rounding that admits the rule table,
provided the operands of each rearrangement step are finite representable
values. This is the rule-table step of an equivalence proof. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open VeriTile.Triton.FP.ScalarReduction VeriTile.Triton.FP.Equational VeriTile.Triton.FP.ReductionSchedule
noncomputable section

variable (r : Rounding) (admits : Admits r) (dots : Plans)

include admits in
theorem add_comm_of_admits (a b : Ext) (ha : guards r .finite a) (hb : guards r .finite b) :
    add (algebraOf r dots) a b = add (algebraOf r dots) b a := by
  simpa [leftValue, rightValue] using admits .addCommute (by decide) a b a ⟨ha, hb⟩ dots

include admits in
theorem add_assoc_of_admits (a b c : Ext) (ha : guards r .finite a) (hb : guards r .finite b)
    (hc : guards r .finite c) :
    add (algebraOf r dots) (add (algebraOf r dots) a b) c =
      add (algebraOf r dots) a (add (algebraOf r dots) b c) := by
  simpa [leftValue, rightValue] using admits .addAssociate (by decide) a b c ⟨ha, hb, hc⟩ dots

include admits in
theorem add_zero_of_admits (a : Ext) (ha : guards r .finite a) :
    add (algebraOf r dots) a (zero (algebraOf r dots)) = a := by
  simpa [leftValue, rightValue] using admits .addZero (by decide) a a a ha dots

include admits in
/-- Each rearrangement step of a sum tree preserves its value. -/
theorem rewrite_sound {n : Nat} (xs : Fin n → Ext) {a b : ReductionTree n} (p : Rewrite a b)
    (hd : p.Domain (algebraOf r dots) (guards r) xs) :
    value (algebraOf r dots) xs (zero (algebraOf r dots)) a =
      value (algebraOf r dots) xs (zero (algebraOf r dots)) b := by
  induction p with
  | refl => rfl
  | commute a b =>
    exact add_comm_of_admits r admits dots _ _ (hd a (by simp [Rewrite.operands]))
      (hd b (by simp [Rewrite.operands]))
  | associate a b c =>
    exact add_assoc_of_admits r admits dots _ _ _ (hd a (by simp [Rewrite.operands]))
      (hd b (by simp [Rewrite.operands])) (hd c (by simp [Rewrite.operands]))
  | zeroRight a => exact add_zero_of_admits r admits dots _ (hd a (by simp [Rewrite.operands]))
  | zeroLeft a =>
    exact (add_comm_of_admits r admits dots _ _ (hd .zero (by simp [Rewrite.operands]))
      (hd a (by simp [Rewrite.operands]))).trans
      (add_zero_of_admits r admits dots _ (hd a (by simp [Rewrite.operands])))
  | congr p q ihp ihq =>
    exact congrArg₂ (add (algebraOf r dots))
      (ihp (fun t ht => hd t (List.mem_append_left _ ht)))
      (ihq (fun t ht => hd t (List.mem_append_right _ ht)))
  | symm p ih => exact (ih hd).symm
  | trans p q ihp ihq =>
    exact (ihp (fun t ht => hd t (List.mem_append_left _ ht))).trans
      (ihq (fun t ht => hd t (List.mem_append_right _ ht)))

#print axioms rewrite_sound
end
end VeriTile.Bench.RoundedExt
