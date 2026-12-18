import VeriTile.Triton.Float.Rounded.ConstantWelford

/-! Safety of the common counted Welford prefix on arbitrary Structural
backends. Arithmetic values are opaque, the access and register invariant
is proved for every actual iteration and uses no numerical rule. -/
namespace VeriTile.Bench.RoundedExt.WelfordTrace
open VeriTile Triton FP.Structural RoundedExt.ConstantWelford
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def Ready (s : State RoundedExt.Ext) : Prop :=
  (∃ m : Values RoundedExt.Ext .real [], s.regs .real [] "M" = some m) ∧
  (∃ v : Values RoundedExt.Ext .real [], s.regs .real [] "S" = some v) ∧
  s.regs .nat [] "pid" = some (fun _ => 0)

theorem initial_run (M : Algebra RoundedExt.Ext) (s : State RoundedExt.Ext) (pid : s.pids 0=0)
    (bounds : RegionName→Nat) :
    ∃ t, run M initialPattern s=some t ∧ Ready t ∧ Safety.traceSafeList M bounds initialPattern s := by
  simp [initialPattern, Ready,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    State.setReg,pid,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem step_complete (M : Algebra RoundedExt.Ext) (stride i : Nat) (s : State RoundedExt.Ext)
    (h : Ready s) (bounds : RegionName→Nat) (hi : i<bounds "x") :
    ∃ t, run M (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i))=some t ∧ Ready t ∧
      Safety.traceSafeList M bounds (bodyPattern stride) (s.setReg "i" .nat [] (fun _=>i)) := by
  rcases h with ⟨⟨m,hm⟩,⟨v,hv⟩,hp⟩
  simp [bodyPattern,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,
    hm,hv,hp,Region.cast,ComputeDType.eraseDType,Ready,Option.bind,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,hi]

theorem loop_complete (M : Algebra RoundedExt.Ext) (stride idx remaining : Nat)
    (s : State RoundedExt.Ext) (h : Ready s)
    (bounds : RegionName→Nat) (hb : idx+remaining≤bounds "x") :
    ∃ t, loop M "i" idx (idx+remaining) (bodyPattern stride) s=some t ∧
      Safety.loopSafe M bounds "i" idx (idx+remaining) (bodyPattern stride) s ∧ Ready t := by
  induction remaining generalizing idx s with
  | zero =>
    refine ⟨s,?_,?_,h⟩
    · rw [loop];simp
    · rw [Safety.loopSafe_unfold];simp
  | succ rem ih =>
    obtain ⟨u,ru,ready,safe⟩:=step_complete M stride idx s h bounds (by omega)
    obtain ⟨t,rt,st,ht⟩:=ih (idx+1) u ready (by omega)
    have lt : idx < idx+rem.succ := by omega
    have eq : idx+rem.succ=idx+1+rem := by omega
    have lt' : idx < idx+1+rem := by omega
    refine ⟨t,?_,?_,ht⟩
    · rw [loop];simp only [lt,lt',if_true,ru,bind,Option.bind_some,eq];exact rt
    · rw [Safety.loopSafe_unfold];simp only [lt,lt',if_true,ru,eq]
      exact ⟨safe,st⟩

theorem prefix_complete (M : Algebra RoundedExt.Ext) (stride n : Nat) (s : State RoundedExt.Ext)
    (pid : s.pids 0=0) (bounds : RegionName→Nat) (hx : n≤bounds "x") :
    ∃ t, run M (initialPattern ++ [.forLoop "i" n (bodyPattern stride)]) s=some t ∧
      Safety.traceSafeList M bounds (initialPattern ++ [.forLoop "i" n (bodyPattern stride)]) s ∧ Ready t := by
  obtain ⟨u,ru,ready,safe⟩ := initial_run M s pid bounds
  obtain ⟨t,rt,st,ht⟩ := loop_complete M stride 0 n u ready bounds (by simpa using hx)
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

#axiomsClean initial_run
#axiomsClean step_complete
#axiomsClean loop_complete
#axiomsClean prefix_complete
end
end VeriTile.Bench.RoundedExt.WelfordTrace
