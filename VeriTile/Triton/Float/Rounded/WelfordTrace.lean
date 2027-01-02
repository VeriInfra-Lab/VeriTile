import VeriTile.Triton.Float.Rounded.ConstantWelford
import VeriTile.Triton.Float.Rounded.KernelRun

/-! Safety of the common counted Welford prefix on arbitrary Structural
backends. Arithmetic values are opaque, the access and register invariant
is proved for every actual iteration and uses no numerical rule. -/
namespace VeriTile.Bench.RoundedExt.WelfordTrace
open VeriTile Triton FP.Structural RoundedExt.ConstantWelford RoundedKernelPair
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

/-- The loop's registers hold values, and `pid` holds the program id. -/
def Ready (p : Nat) (s : State Triton.Ext) : Prop :=
  (∃ m : Values Triton.Ext .real [], s.regs .real [] "M" = some m) ∧
  (∃ v : Values Triton.Ext .real [], s.regs .real [] "S" = some v) ∧
  s.regs .nat [] "pid" = some (fun _ => p)

theorem initial_run (M : Algebra Triton.Ext) [M.ExactInt] (s : State Triton.Ext)
    (bounds : RegionName→Nat) :
    ∃ t, run M initialPattern s=some t ∧ Ready (s.pids 0) t ∧ Safety.traceSafeList M bounds initialPattern s := by
  simp [initialPattern, Ready,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    State.setReg,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem step_complete (M : Algebra Triton.Ext) [M.ExactInt] (p stride i : Nat) (s : State Triton.Ext)
    (h : Ready p s) (bounds : RegionName→Nat) (hi : p*stride+i<bounds "x") :
    ∃ t, run M (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i))=some t ∧ Ready p t ∧
      Safety.traceSafeList M bounds (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i)) := by
  rcases h with ⟨⟨m,hm⟩,⟨v,hv⟩,hp⟩
  simp [bodyPattern,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,
    hm,hv,hp,Region.cast,ComputeDType.eraseDType,Ready,Option.bind,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,hi]

theorem loop_complete (M : Algebra Triton.Ext) [M.ExactInt] (p stride idx remaining : Nat)
    (s : State Triton.Ext) (h : Ready p s)
    (bounds : RegionName→Nat) (hb : p*stride+(idx+remaining)≤bounds "x") :
    ∃ t, loop M "i" idx (idx+remaining) (bodyPattern stride) s=some t ∧
      Safety.loopSafe M bounds "i" idx (idx+remaining) (bodyPattern stride) s ∧ Ready p t := by
  induction remaining generalizing idx s with
  | zero =>
    refine ⟨s,?_,?_,h⟩
    · rw [loop];simp
    · rw [Safety.loopSafe_unfold];simp
  | succ rem ih =>
    obtain ⟨u,ru,ready,safe⟩:=step_complete M p stride idx s h bounds (by omega)
    obtain ⟨t,rt,st,ht⟩:=ih (idx+1) u ready (by omega)
    have lt : idx < idx+rem.succ := by omega
    have eq : idx+rem.succ=idx+1+rem := by omega
    have lt' : idx < idx+1+rem := by omega
    refine ⟨t,?_,?_,ht⟩
    · rw [loop];simp only [lt,lt',ite_true,ru,bind,Option.bind_some,eq];exact rt
    · rw [Safety.loopSafe_unfold];simp only [lt,lt',ite_true,ru,eq]
      exact ⟨safe,st⟩

theorem prefix_complete (M : Algebra Triton.Ext) [M.ExactInt] (stride n : Nat) (s : State Triton.Ext)
    (bounds : RegionName→Nat) (hx : s.pids 0*stride+n≤bounds "x") :
    ∃ t, run M (initialPattern ++ [.forLoop "i" n (bodyPattern stride)]) s=some t ∧
      Safety.traceSafeList M bounds (initialPattern ++ [.forLoop "i" n (bodyPattern stride)]) s ∧ Ready (s.pids 0) t := by
  obtain ⟨u,ru,ready,safe⟩ := initial_run M s bounds
  obtain ⟨t,rt,st,ht⟩ := loop_complete M (s.pids 0) stride 0 n u ready bounds (by simpa using hx)
  have rt' : loop M "i" 0 n (bodyPattern stride) u = some t := by simpa using rt
  have st' : Safety.loopSafe M bounds "i" 0 n (bodyPattern stride) u := by simpa using st
  refine ⟨t,?_,?_,ht⟩
  · rw [run_append,ru]; simp [run,step,rt']
  · rw [Safety.traceSafeList_append]
    refine ⟨safe,?_⟩
    intro v rv
    have e : v=u := Option.some.inj (rv.symm.trans ru)
    subst v
    simp [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,step,rt',st']

/-- The prefix computes no integer outside its type when the window of the
program ends by `2^31`. -/
theorem prefix_noOverflow (M : Algebra Triton.Ext) (stride n : Nat) (s : State Triton.Ext)
    (hw : s.pids 0*stride+n ≤ 2147483648) :
    ∃ t, run (M.withInt .strict) (initialPattern ++ [.forLoop "i" n (bodyPattern stride)]) s=some t ∧
      Ready (s.pids 0) t := by
  obtain ⟨w1,w2⟩ := int_window hw
  obtain ⟨u,ru,ready⟩ : ∃ u, run (M.withInt .strict) initialPattern s=some u ∧ Ready (s.pids 0) u := by
    simp [initialPattern,Ready,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg]
  obtain ⟨t,rt,ht⟩ := loop_noOverflow M "i" n (bodyPattern stride) (fun _ => Ready (s.pids 0))
    (fun i v hi h => by
      rcases h with ⟨⟨m,hm⟩,⟨w,hw⟩,hp⟩
      structural_no_overflow [bodyPattern,Ready,hm,hw,hp])
    n 0 u (by simp) ready
  refine ⟨t,?_,ht⟩
  rw [run_append,ru]
  simp [run,step,rt]

#axiomsClean prefix_noOverflow
#axiomsClean initial_run
#axiomsClean step_complete
#axiomsClean loop_complete
#axiomsClean prefix_complete
end
end VeriTile.Bench.RoundedExt.WelfordTrace
