import VeriTile.Triton.Float.Rounded.SingleRows
import VeriTile.Triton.Float.Control

/-! Proof pattern for the standard Welford recurrence with a constant unit row.
Task proofs must identify their actual source prefix and loop body with
these patterns. Neither the patterns nor the invariant replace public kernels. -/
namespace VeriTile.Bench.RoundedExt.ConstantWelford
open VeriTile Triton FP.Structural RoundedExt
open RoundedExt.Single
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def initialPattern : List ComputeStmt :=
  [.assign .nat [] "pid" (.alg (.programId 0)),
   .assign .real [] "M" (.alg (.const 0)),
   .assign .real [] "S" (.alg (.const 0))]

def bodyPattern (stride : Nat) : List ComputeStmt :=
  [.assign .real [] "xi" (.compute (.load .fp32
    (.region "x" (Op.accessOffset (Op.intFit (IntType.i32 : IntCheck) (.add .int .nil
      (Op.intFit (IntType.i32 : IntCheck) (.mul .int .nil (.castNatToInt (.ref .nat [] "pid"))
        (.castNatToInt (.constNat stride))))
      (.castNatToInt (.ref .nat [] "i")))))) .none)),
   .assign .real [] "delta" (.compute (.alg .fp32
     (.sub .real .nil (.ref .real [] "xi") (.ref .real [] "M")))),
   .assign .real [] "M" (.compute (.alg .fp32
     (.add .real .nil (.ref .real [] "M")
       (.div .real .nil (.ref .real [] "delta")
         (.add .real .nil (.natToReal (.ref .nat [] "i")) (.const 1)))))),
   .assign .real [] "delta2" (.compute (.alg .fp32
     (.sub .real .nil (.ref .real [] "xi") (.ref .real [] "M")))),
   .assign .real [] "S" (.compute (.alg .fp32
     (.add .real .nil (.ref .real [] "S")
       (.mul .real .nil (.ref .real [] "delta") (.ref .real [] "delta2")))))]
theorem load_one : back.fp32Load (.fin 1)=.fin 1 := back_load 1 |>.trans one24
theorem literal_zero : back.literal none .real 0=.fin 0 := nearestExactSingle.round_none_zero none .real
theorem nat_cast (i : Nat) : back.fromNat (some .fp32) i=.fin (i:ℝ) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith]
theorem sum_const (N : Nat) (c : ℝ) : back.reduceSum (some .fp32) (shape:=[N]) (0:Fin 1) Bool.false
    (fun _=>Ext.fin c) PUnit.unit=.fin ((N:ℝ)*c) := by
  show FP.ScalarReduction.value (algebraOf Single.N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [N] 0 Bool.false (fun _=>Ext.fin c) PUnit.unit)
    (fun _=>c) (fun _=>rfl) _).trans ?_
  rw [plan_sum_const]
  rfl

theorem sum_ones (N : Nat) : back.reduceSum (some .fp32) (shape:=[N]) (0:Fin 1) Bool.false
    (fun _=>Ext.fin 1) PUnit.unit=.fin (N:ℝ) := by
  rw [sum_const,mul_one]

theorem bop_const {a b out : TileShape} {A B C : Type} (f : A→B→C)
    (bc : Broadcast a b out) (x : A) (y : B) :
    bop f bc (fun _=>x) (fun _=>y) = (fun _=>f x y) := by
  rfl

structure OneReady (i : Nat) (s : State Ext) : Prop where
  mean : s.regs .real [] "M" = some (fun _=>if i=0 then .fin 0 else .fin 1)
  variance : s.regs .real [] "S"=some (fun _=>.fin 0)
  pid : s.regs .nat [] "pid" = some (fun _=>0)
  mem : ∀ j, s.mem "x" j=Cell.mk .real (.fin 1)

theorem initial_run (s : State Ext) (pid : s.pids 0=0)
    (mem : ∀ j, s.mem "x" j=Cell.mk .real (.fin 1)) :
    ∃ t, run back initialPattern s=some t ∧ OneReady 0 t ∧ t.mem=s.mem := by
  simp [initialPattern,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,State.setReg,literal_zero,pid]
  exact ⟨rfl,rfl,rfl,mem⟩

theorem initial_safe (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList back bounds initialPattern s := by
  simp [initialPattern,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

private theorem bop0 (f : Ext→Ext→Ext) (x y : Ext) :
    bop f (Broadcast.nil : Broadcast [] [] []) (fun _=>x) (fun _=>y) = (fun _=>f x y) := by
  rfl

theorem step_complete (stride i : Nat) (s : State Ext) (h : OneReady i s) :
    ∃ t, run back (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i))=some t ∧ OneReady (i+1) t ∧ t.mem=s.mem := by
  have nonzero : (i:ℝ)+1≠0 := by positivity
  by_cases eq : i=0
  · subst i
    simp [bodyPattern,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,numeric,bop,State.setReg,h.mean,h.variance,h.pid,h.mem,Region.cast,
      load_one,ComputeDType.eraseDType,nat_cast,back_literal,back_sub,back_add,back_mul,
      back_div,one_ne_zero]
    refine ⟨?_,?_,?_,h.mem⟩
    · simp [bop0,back_sub,back_add,back_mul,back_div,one_ne_zero,nonzero]
    · simp [bop0,back_sub,back_add,back_mul,back_div,one_ne_zero,nonzero]
    · exact h.pid
  · simp [bodyPattern,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,numeric,bop,State.setReg,h.mean,h.variance,h.pid,h.mem,Region.cast,
      load_one,ComputeDType.eraseDType,nat_cast,back_literal,back_sub,back_add,back_mul,
      back_div,nonzero,eq]
    refine ⟨?_,?_,?_,h.mem⟩
    · simp [bop0,back_sub,back_add,back_mul,back_div,one_ne_zero,nonzero]
    · simp [bop0,back_sub,back_add,back_mul,back_div,one_ne_zero,nonzero]
    · exact h.pid

theorem step_safe (stride i : Nat) (s : State Ext) (h : OneReady i s)
    (bounds : RegionName→Nat) (hi : i<bounds "x") :
    Safety.traceSafeList back bounds (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i)) := by
  simp [bodyPattern,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    State.setReg,numeric,bop,Region.cast,ComputeDType.eraseDType,h.mean,h.variance,h.pid,hi]

theorem loop_complete (stride idx remaining : Nat) (s : State Ext) (h : OneReady idx s)
    (bounds : RegionName→Nat) (hb : idx+remaining≤bounds "x") :
    ∃ t, loop back "i" idx (idx+remaining) (bodyPattern stride) s=some t ∧
      Safety.loopSafe back bounds "i" idx (idx+remaining) (bodyPattern stride) s ∧ OneReady (idx+remaining) t ∧ t.mem=s.mem := by
  induction remaining generalizing idx s with
  | zero =>
    refine ⟨s,?_,?_,by simpa using h,rfl⟩
    · rw [loop];simp
    · rw [Safety.loopSafe_unfold];simp
  | succ rem ih =>
    obtain ⟨u,ru,ready,mu⟩:=step_complete stride idx s h
    obtain ⟨t,rt,st,ht,mt⟩:=ih (idx+1) u ready (by omega)
    have lt : idx < idx+rem.succ := by omega
    have eq : idx+rem.succ=idx+1+rem := by omega
    have lt' : idx < idx+1+rem := by omega
    refine ⟨t,?_,?_,eq.symm ▸ ht,mt.trans mu⟩
    · rw [loop];simp only [lt,lt',ite_true,ru,bind,Option.bind_some,eq];exact rt
    · rw [Safety.loopSafe_unfold];simp only [lt,lt',ite_true,ru,eq]
      exact ⟨step_safe stride idx s h bounds (by omega),st⟩

#axiomsClean initial_run
#axiomsClean loop_complete
#axiomsClean sum_ones
end
end VeriTile.Bench.RoundedExt.ConstantWelford
