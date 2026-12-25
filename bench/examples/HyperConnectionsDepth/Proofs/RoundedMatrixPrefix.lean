import bench.examples.HyperConnectionsDepth.Proofs.FPProblem
import bench.examples.HyperConnectionsDepth.Proofs.LegacyFPEquiv
import bench.examples.HyperConnectionsDepth.Proofs.Shapes
import VeriTile.Triton.Float.Rounded.KernelRun
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.ScatterMemory
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model := RoundedKernelPair.backend
def source (cand : Bool) (S T D I : Nat) (tau : ℝ) : ComputeKernel :=
  if cand then matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D I tau
  else matrixOriginal S T D I tau
def beforeCode (S T D I : Nat) (tau : ℝ) := (source Bool.false S T D I tau).surfaceBody.take 14
def loopCode (S T D I : Nat) (tau : ℝ) : List ComputeStmt :=
  match (source Bool.false S T D I tau).surfaceBody[14]? with
  | some (ComputeStmt.forLoop _ _ code) => code
  | _ => []
def suffix (cand : Bool) (S T D I : Nat) (tau : ℝ) :=
  (source cand S T D I tau).surfaceBody.drop 15

theorem source_split (cand : Bool) (S T D I : Nat) (tau : ℝ) :
    (source cand S T D I tau).surfaceBody=
      beforeCode S T D I tau ++ [.forLoop "iter" I (loopCode S T D I tau)] ++ suffix cand S T D I tau := by
  cases cand <;> rfl

structure Ready (S T D : Nat) (initial s : State Ext) : Prop where
  mem : s.mem=initial.mem
  b : s.regs .nat [] "b"=some (fun _=>initial.pids 0)
  os : s.regs .nat [S] "offs_s"=some (fun i=>i.1.val)
  od : s.regs .nat [D] "offs_d"=some (fun i=>i.1.val)
  res : ∃ x,s.regs .real [S,D] "res_mix"=some x
  branch : ∃ x,s.regs .real [T,D] "branch_out"=some x
  z : ∃ x,s.regs .real [T,S] "z"=some x
  u : ∃ x,s.regs .real [T] "u"=some x
  v : ∃ x,s.regs .real [S] "v"=some x

theorem prefix_run (M : Algebra Ext) [M.ExactInt] (S T D I : Nat) (tau : ℝ) (s : State Ext) :
    ∃ t,run M (beforeCode S T D I tau) s=some t ∧ Ready S T D s t := by
  simp [beforeCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,List.take,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,Region.cast,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType]
  constructor <;> simp [State.setReg]

theorem prefix_safe (M : Algebra Ext) [M.ExactInt] (S T D I : Nat) (tau : ℝ) (s : State Ext) (bounds : RegionName→Nat)
    (hr : ∀ i : Fin S,∀ j : Fin D,s.pids 0*(S*D)+i.val*D+j.val<bounds "res_mix")
    (hb : ∀ i : Fin T,∀ j : Fin D,s.pids 0*(T*D)+i.val*D+j.val<bounds "branch_out")
    (hh : ∀ i : Fin T,∀ j : Fin S,i.val*S+j.val<bounds "h_post") :
    Safety.traceSafeList M bounds (beforeCode S T D I tau) s := by
  simp [beforeCode,source,matrixOriginal,matrixKernel,ComputeKernel.surfaceBody,List.take,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    Region.cast,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,
    ComputeDType.eraseDType,hr,hb,hh]

/-- The integers the matrix kernels compute lie in int32: the named sizes and
the offsets of the windows of program `p`. -/
structure Window (p S T D : Nat) : Prop where
  S_lt : S < 2147483648
  D_lt : D < 2147483648
  SD_lt : S * D < 2147483648
  TD_lt : T * D < 2147483648
  res_base : 0 ≤ (p : Int) * ((S : Int) * D) ∧ (p : Int) * ((S : Int) * D) < 2147483648
  branch_base : 0 ≤ (p : Int) * ((T : Int) * D) ∧ (p : Int) * ((T : Int) * D) < 2147483648
  res_row : ∀ i : Fin S, 0 ≤ ((i.val : Nat) : Int) * D ∧
    (p : Int) * ((S : Int) * D) + ((i.val : Nat) : Int) * D < 2147483648
  res : ∀ (i : Fin S) (j : Fin D),
    (p : Int) * ((S : Int) * D) + ((i.val : Nat) : Int) * D + ((j.val : Nat) : Int) < 2147483648
  branch_row : ∀ i : Fin T, 0 ≤ ((i.val : Nat) : Int) * D ∧
    (p : Int) * ((T : Int) * D) + ((i.val : Nat) : Int) * D < 2147483648
  branch : ∀ (i : Fin T) (j : Fin D),
    (p : Int) * ((T : Int) * D) + ((i.val : Nat) : Int) * D + ((j.val : Nat) : Int) < 2147483648
  post_row : ∀ i : Fin T, 0 ≤ ((i.val : Nat) : Int) * S ∧ ((i.val : Nat) : Int) * S < 2147483648
  post : ∀ (i : Fin T) (j : Fin S), ((i.val : Nat) : Int) * S + ((j.val : Nat) : Int) < 2147483648

theorem Window.of_ends {p S T D : Nat} (h : MatrixCorrect.MatrixShapes S T D)
    (hres : p * (S * D) + S * D ≤ 2147483648) (hbranch : p * (T * D) + T * D ≤ 2147483648) :
    Window p S T D := by
  obtain ⟨pS, pT, pD, -, hSD, hTD, hTS, -, -, hS, -, hD⟩ := h.facts
  have pS := Nat.pos_of_isPowerOfTwo pS
  have pT := Nat.pos_of_isPowerOfTwo pT
  have pD := Nat.pos_of_isPowerOfTwo pD
  have cell {a b : Nat} (i : Fin a) (j : Fin b) : i.val * b + j.val < a * b := by
    have h := i.isLt; have h' := j.isLt; nlinarith
  have row {a b : Nat} (hb : 0 < b) (i : Fin a) : i.val * b < a * b :=
    Nat.mul_lt_mul_of_pos_right i.isLt hb
  have sd := Nat.mul_pos pS pD
  have td := Nat.mul_pos pT pD
  refine ⟨by omega, by omega, by omega, by omega, ?_, ?_, fun i => ?_, fun i j => ?_,
    fun i => ?_, fun i j => ?_, fun i => ?_, fun i j => ?_⟩
  · exact_mod_cast And.intro (Nat.zero_le (p * (S * D))) (show p * (S * D) < 2147483648 by omega)
  · exact_mod_cast And.intro (Nat.zero_le (p * (T * D))) (show p * (T * D) < 2147483648 by omega)
  · have := row pD i
    exact_mod_cast And.intro (Nat.zero_le (i.val * D))
      (show p * (S * D) + i.val * D < 2147483648 by omega)
  · have := cell i j
    exact_mod_cast (show p * (S * D) + i.val * D + j.val < 2147483648 by omega)
  · have := row pD i
    exact_mod_cast And.intro (Nat.zero_le (i.val * D))
      (show p * (T * D) + i.val * D < 2147483648 by omega)
  · have := cell i j
    exact_mod_cast (show p * (T * D) + i.val * D + j.val < 2147483648 by omega)
  · have := row pS i
    exact_mod_cast And.intro (Nat.zero_le (i.val * S)) (show i.val * S < 2147483648 by omega)
  · have := cell i j
    exact_mod_cast (show i.val * S + j.val < 2147483648 by omega)

/-- `structural_no_overflow` for these kernels: the offsets are products of two
sizes, so their ranges come from the facts of `Window` at the lane. -/
macro "matrix_no_overflow " "[" ls:Lean.Parser.Tactic.simpLemma,* "]" " using "
    h1:ident h2:ident h3:ident h4:ident h5:ident h6:ident h7:ident h8:ident h9:ident h10:ident
    h11:ident h12:ident : tactic => `(tactic|
  open scoped StrictRun in
  simp (maxSteps := 2000000) (disch := first
      | decide
      | (intro i
         try have := $h7 i.1
         try have := $h8 i.1 i.2.1
         try have := $h9 i.1
         try have := $h10 i.1 i.2.1
         try have := $h11 i.1
         try have := $h12 i.1 i.2.1
         try have := i.1.isLt
         try have := i.2.1.isLt
         have := $h1; have := $h2; have := $h3; have := $h4; have := $h5; have := $h6
         omega))
    [↓Option.bind_eq_bind, run, step, stepAlg, evalExpr, evalComputeOp, evalOp_unfold, Option.bind_some, Option.bind,
      numeric, bop_eq, Broadcast.leftIndex, Broadcast.rightIndex, store, Region.cast,
      ComputeDType.eraseDType, TileShape.dropInsertedIndex, Tile.scalar, fitAll_i32, fitNatAll_i32, $ls,*])

/-- The first fourteen statements compute no integer outside its type. -/
theorem prefix_strict (M : Algebra Ext) (S T D I : Nat) (tau : ℝ) (s : State Ext)
    (w : Window (s.pids 0) S T D) :
    ∃ t, run (M.withInt .strict) (beforeCode S T D I tau) s=some t ∧ Ready S T D s t := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := w
  matrix_no_overflow [beforeCode, source, matrixOriginal, matrixKernel, ComputeKernel.surfaceBody, List.take]
    using h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
  constructor <;> simp

#axiomsClean prefix_strict
#axiomsClean source_split
#axiomsClean prefix_run
#axiomsClean prefix_safe
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
