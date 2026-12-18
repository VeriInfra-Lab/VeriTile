import VeriTile.Triton.Float.Rounded.Representable
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.ScalarArithmetic
noncomputable section
set_option maxHeartbeats 5000000
set_option linter.unusedSimpArgs false

/-- The actual fp32 reciprocal identity extends to all denominator constructors
when the numerator is finite representable and any finite denominator is
representable. Exceptional cases do not invoke a guarded atom. -/
theorem reciprocal_all_denominators (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (a b : Ext) (ha : guards r .finite a) (hb : gridOk r b) :
    (RoundedKernelPair.backend r plans).binary (some .fp32) .real .div a b =
    (RoundedKernelPair.backend r plans).binary (some .fp32) .real .mul a
      ((RoundedKernelPair.backend r plans).binary (some .fp32) .real .div
        ((RoundedKernelPair.backend r plans).literal (some .fp32) .real 1) b) := by
  obtain ⟨x,gx,rfl⟩:=ha
  have fg : guards r .finite (.fin x) := ⟨x,gx,rfl⟩
  obtain ⟨one,ho⟩ := r.finite none (some .fp32) .real 1 (by norm_num [safeMax,format])
  have pos : 0 < one := by
    have h:=r.near none (some .fp32) .real 1 one ho
    rw [abs_le] at h
    norm_num [slack,roundoff,tiny,format] at h
    linarith [h.1]
  have zguard : guards r .finite (.fin 0) :=
    ⟨0,r.into none (some .fp32) .real 0 0 (r.round_none_zero _ _),rfl⟩
  have law := ok.1 .divOne (by decide) (.fin 0) (.fin 0) (.fin 0) zguard plans
  have z : r.round (some .divFull) (some .fp32) .real 0 = .fin 0 := by
    simpa [leftValue,rightValue,div,FP.ScalarArithmetic.one,algebraOf,ho,Rounding.apply,
      binaryExact,Ext.div,pos.ne',format] using law
  cases b with
  | fin y =>
    by_cases hn : y=0
    · subst y
      by_cases hx : x=0
      · subst x
        simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
          binaryExact,Rounding.apply,Ext.div,Ext.mul,Ext.isZero,Ext.positive,pos,pos.ne',format]
      · by_cases hp : 0<x
        · simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
            binaryExact,Rounding.apply,Ext.div,Ext.mul,Ext.isZero,Ext.positive,pos,pos.ne',hx,hp,format]
        · simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
            binaryExact,Rounding.apply,Ext.div,Ext.mul,Ext.isZero,Ext.positive,pos,pos.ne',hx,hp,format]
    · exact rewrite_at r plans ok (.fin x) (.fin y) fg ⟨y,hb y rfl,rfl⟩
        (by intro h;exact hn (Ext.fin.inj h))
  | posInf =>
    simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
      binaryExact,Rounding.apply,Ext.div,Ext.mul,format,z,r.round_none_zero]
  | negInf =>
    simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
      binaryExact,Rounding.apply,Ext.div,Ext.mul,format,z,r.round_none_zero]
  | nan =>
    simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,
      binaryExact,Rounding.apply,Ext.div,Ext.mul,format]

#axiomsClean reciprocal_all_denominators
end
end VeriTile.Bench.RoundedExt
