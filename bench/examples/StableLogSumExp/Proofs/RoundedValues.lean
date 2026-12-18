import VeriTile.Triton.Float.Rounded.NearestBinade
import Mathlib.Analysis.Complex.ExponentialBounds
namespace VeriTile.Bench.Examples.StableLogSumExp.RoundedFP.Numbers
open VeriTile Triton FP.Structural RoundedExt VeriTile.Bench.Nearest
open VeriTile.Bench.RoundedExt.Single
noncomputable section
set_option maxHeartbeats 8000000

def lseA : ℝ := -183/256
def lseB : ℝ := -172/256
def lseEA : ℝ := 16417128/(2:ℝ)^25
def lseEB : ℝ := 8568963/(2:ℝ)^24
def lseShift : ℝ := 16071589/(2:ℝ)^24
def lseDirect : ℝ := lseEA+lseEB
def lseProduct : ℝ := (lseShift+1)*lseEB

private theorem expA_bound : 0.48926855403 < Real.exp lseA ∧ Real.exp lseA < 0.48926855405 := by
  have h := Real.exp_bound (x:=lseA) (n:=18) (by norm_num [lseA]) (by decide)
  rw [abs_le] at h
  norm_num [lseA,Finset.sum_range_succ,Nat.factorial] at h
  norm_num [lseA]
  constructor <;> linarith [h.1,h.2]

private theorem expB_bound : 0.51075002312 < Real.exp lseB ∧ Real.exp lseB < 0.51075002314 := by
  have h := Real.exp_bound (x:=lseB) (n:=18) (by norm_num [lseB]) (by decide)
  rw [abs_le] at h
  norm_num [lseB,Finset.sum_range_succ,Nat.factorial] at h
  norm_num [lseB]
  constructor <;> linarith [h.1,h.2]

private theorem expShift_bound : 0.95794132525 < Real.exp (lseA-lseB) ∧ Real.exp (lseA-lseB) < 0.95794132528 := by
  have h := Real.exp_bound (x:=lseA-lseB) (n:=18) (by norm_num [lseA,lseB]) (by decide)
  rw [abs_le] at h
  norm_num [lseA,lseB,Finset.sum_range_succ,Nat.factorial] at h
  norm_num [lseA,lseB]
  constructor <;> linarith [h.1,h.2]

theorem exp_lseA : back.unary (some .fp32) .libdeviceExp (.fin lseA)=.fin lseEA := by
  have a:=expA_bound.1; have b:=expA_bound.2
  have h:=nearestIn_binade f24 (-2) 16417128 (Real.exp lseA)
    (by norm_num;linarith) (by first | (norm_num; linarith) | norm_num [lseA,lseB]) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [lseEA]

theorem exp_lseB : back.unary (some .fp32) .libdeviceExp (.fin lseB)=.fin lseEB := by
  have a:=expB_bound.1; have b:=expB_bound.2
  have h:=nearestIn_binade f24 (-1) 8568963 (Real.exp lseB)
    (by norm_num;linarith) (by first | (norm_num; linarith) | norm_num [lseA,lseB]) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [lseEB]

theorem exp_lseShift : back.unary (some .fp32) .libdeviceExp (.fin (lseA-lseB))=.fin lseShift := by
  have a:=expShift_bound.1; have b:=expShift_bound.2
  have h:=nearestIn_binade f24 (-1) 16071589 (Real.exp (lseA-lseB))
    (by norm_num;linarith) (by first | (norm_num; linarith) | norm_num [lseA,lseB]) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [lseShift]

private theorem log_direct_bounds : 0.000018536872715 < Real.log lseDirect ∧
    Real.log lseDirect < 0.000018536872718 := by
  have h:=Real.abs_log_sub_add_sum_range_le (x:=1-lseDirect) (by norm_num [lseDirect,lseEA,lseEB]) 3
  rw [show (1:ℝ)-(1-lseDirect)=lseDirect by ring,abs_le] at h
  norm_num [lseDirect,lseEA,lseEB,Finset.sum_range_succ] at h
  norm_num [lseDirect,lseEA,lseEB]
  constructor <;> linarith [h.1,h.2]

private theorem log_product_bounds : 0.000018537634342 < Real.log lseProduct ∧
    Real.log lseProduct < 0.000018537634345 := by
  have h:=Real.abs_log_sub_add_sum_range_le (x:=1-lseProduct) (by norm_num [lseProduct,lseShift,lseEB]) 3
  rw [show (1:ℝ)-(1-lseProduct)=lseProduct by ring,abs_le] at h
  norm_num [lseProduct,lseShift,lseEB,Finset.sum_range_succ] at h
  norm_num [lseProduct,lseShift,lseEB]
  constructor <;> linarith [h.1,h.2]

theorem log_lseDirect : back.unary (some .fp32) .log (.fin lseDirect)=.fin (10190754/(2:ℝ)^39) := by
  have a:=log_direct_bounds.1;have b:=log_direct_bounds.2
  have pos : 0 < lseDirect := by norm_num [lseDirect,lseEA,lseEB]
  have h:=nearestIn_binade f24 (-16) 10190754 (Real.log lseDirect)
    (by norm_num;linarith) (by first | (norm_num; linarith) | norm_num [lseA,lseB]) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,pos.ne',not_lt.mpr pos.le]
  convert h using 2 <;> norm_num

theorem log_lseProduct : back.unary (some .fp32) .log (.fin lseProduct)=.fin (10191172/(2:ℝ)^39) := by
  have a:=log_product_bounds.1;have b:=log_product_bounds.2
  have pos : 0 < lseProduct := by norm_num [lseProduct,lseShift,lseEB]
  have h:=nearestIn_binade f24 (-16) 10191172 (Real.log lseProduct)
    (by norm_num;linarith) (by first | (norm_num; linarith) | norm_num [lseA,lseB]) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,pos.ne',not_lt.mpr pos.le]
  convert h using 2 <;> norm_num

theorem store_lseDirect : back.cast none .real .bf16 (.fin (10190754/(2:ℝ)^39))=.fin (155/(2:ℝ)^23) := by
  rw [back_store]
  have h:=nearestIn_binade f8 (-16) 155 (10190754/(2:ℝ)^39)
    (by norm_num) (by norm_num) (by norm_num [Format.jmin]) (by norm_num) (by norm_num)
  convert h using 2 <;> norm_num

theorem store_lseProduct : back.cast none .real .bf16 (.fin (10191172/(2:ℝ)^39))=.fin (156/(2:ℝ)^23) := by
  rw [back_store]
  have h:=nearestIn_binade f8 (-16) 156 (10191172/(2:ℝ)^39)
    (by norm_num) (by norm_num) (by norm_num [Format.jmin]) (by norm_num) (by norm_num)
  convert h using 2 <;> norm_num

#axiomsClean exp_lseA
#axiomsClean exp_lseB
#axiomsClean exp_lseShift
#axiomsClean log_lseDirect
#axiomsClean log_lseProduct
#axiomsClean store_lseDirect
#axiomsClean store_lseProduct
end
end VeriTile.Bench.Examples.StableLogSumExp.RoundedFP.Numbers
