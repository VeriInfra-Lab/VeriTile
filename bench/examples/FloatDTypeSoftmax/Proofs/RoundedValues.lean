import VeriTile.Triton.Float.Rounded.NearestBinade
import Mathlib.Analysis.Complex.ExponentialBounds
namespace VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP.Numbers
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
open VeriTile.Bench.RoundedExt.Single
noncomputable section
set_option exponentiation.threshold 2048
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000

abbrev f53 : Format := ⟨53,1023,-1075⟩
def e64 : ℝ := 828390857088487/(2:ℝ)^51
def den64 : ℝ := 3080190670773735/(2:ℝ)^51
def inv64 : ℝ := 6584790284608189/(2:ℝ)^53
def direct64 : ℝ := 4844817940265606/(2:ℝ)^54
def product64 : ℝ := 4844817940265607/(2:ℝ)^54

private theorem neg_exp_bounds :
    0.36787944117144232158 < Real.exp (-1) ∧ Real.exp (-1) < 0.36787944117144232162 := by
  rw [Real.exp_neg,←one_div]
  have p:=Real.exp_pos 1
  have h:=Real.exp_one_near_20
  rw [abs_le] at h
  norm_num at h
  constructor
  · apply (lt_div_iff₀ p).2; norm_num; linarith [h.1,h.2]
  · apply (div_lt_iff₀ p).2; norm_num; linarith [h.1,h.2]

theorem exp64_nearest : back.unary (some .fp64) .exp (.fin (-1))=.fin e64 := by
  have a:=neg_exp_bounds.1;have b:=neg_exp_bounds.2
  have h:=nearestIn_binade f53 (-2) 6627126856707896 (Real.exp (-1))
    (by norm_num;linarith) (by norm_num;linarith) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,expOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [e64]

theorem near64_integer (z : ℤ) (hz : |z| ≤ 2^53) : nearestIn f53 z=.fin z := by
  have h:=nearestIn_rep f53 (by norm_num) z 0 hz (by norm_num [Format.jmin])
    (by norm_num; exact_mod_cast (lt_of_le_of_lt hz (by norm_num : (2:ℤ)^53<2^1024)))
  simpa using h

theorem cast64_zero : back.cast (some .fp64) .real .real (.fin 0)=.fin 0 := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,nearestIn_zero]
theorem cast64_negone : back.cast (some .fp64) .real .real (.fin (-1))=.fin (-1) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  simpa using near64_integer (-1) (by norm_num)

theorem exp64_zero : back.unary (some .fp64) .exp (.fin 0)=.fin 1 := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,expOf,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  simpa using near64_integer 1 (by norm_num)

theorem sub64 (a b : ℝ) : back.binary (some .fp64) .real .sub (.fin a) (.fin b)=nearestIn f53 (a-b) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,binaryExact,Ext.add,Ext.neg,sub_eq_add_neg]

theorem round64_zero : nearestExactSingle.round none (some .fp64) .real 0=.fin 0 := by
  simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,nearestIn_zero]
theorem round64_one : nearestExactSingle.round none (some .fp64) .real 1=.fin 1 := by
  simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  simpa using near64_integer 1 (by norm_num)

theorem denominator64_nearest : nearestIn f53 (e64+1)=.fin den64 := by
  have h:=nearestIn_rep f53 (by norm_num) 3080190670773735 (-51) (by norm_num) (by norm_num [Format.jmin]) (by norm_num)
  convert h using 2 <;> norm_num [e64,den64]

theorem direct64_nearest : back.binary (some .fp64) .real .div (.fin e64) (.fin den64)=.fin direct64 := by
  have nz : den64 ≠ 0 := by norm_num [den64]
  have h:=nearestIn_binade f53 (-2) 4844817940265606 (e64/den64)
    (by norm_num [e64,den64]) (by norm_num [e64,den64]) (by norm_num [Format.jmin])
    (by norm_num [e64,den64]) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,binaryExact,Ext.div,nz]
  convert h using 2 <;> norm_num [direct64]

theorem inverse64_nearest : back.binary (some .fp64) .real .div (.fin 1) (.fin den64)=.fin inv64 := by
  have nz : den64 ≠ 0 := by norm_num [den64]
  have h:=nearestIn_binade f53 (-1) 6584790284608189 (1/den64)
    (by norm_num [den64]) (by norm_num [den64]) (by norm_num [Format.jmin])
    (by norm_num [den64]) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,binaryExact,Ext.div,nz]
  convert h using 2 <;> norm_num [inv64]

theorem product64_nearest : back.binary (some .fp64) .real .mul (.fin e64) (.fin inv64)=.fin product64 := by
  have h:=nearestIn_binade f53 (-2) 4844817940265607 (e64*inv64)
    (by norm_num [e64,inv64]) (by norm_num [e64,inv64]) (by norm_num [Format.jmin])
    (by norm_num [e64,inv64]) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,binaryExact,Ext.mul]
  convert h using 2 <;> norm_num [product64]

#axiomsClean exp64_nearest
#axiomsClean direct64_nearest
#axiomsClean inverse64_nearest
#axiomsClean product64_nearest
end
end VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP.Numbers
