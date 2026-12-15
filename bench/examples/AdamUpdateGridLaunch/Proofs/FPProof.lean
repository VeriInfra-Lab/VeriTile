import bench.examples.AdamUpdateGridLaunch.Proofs.FPProblem
import bench.examples.AdamUpdateGridLaunch.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.StrictLaunches
import VeriTile.Triton.Float.Rounded.MaskedBinaryAdd
import VeriTile.Triton.Float.Rounded.Roundings

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

private abbrev model := RoundedKernelPair.backend
private theorem cmp_lt (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    (model r plans).compareLt p d=some Ext.lt := rfl
private theorem cmp_eq (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    (model r plans).compareEq p d=some Ext.eq := rfl

private def leftExecution (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec (model r plans) (originalKernel lr wd b1 b2 n B) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp (maxSteps:=1000000) [originalKernel,update_fn_kernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,State.setReg,
    ComputeDType.eraseDType,cmp_lt,cmp_eq,State.scatter_regs,State.masked_scatter_regs,State.masked_scatter_pids,decide_eq_true_eq,hBlock,hBlock']
  rfl

private def rightExecution (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    {t : State Ext // FP.Structural.exec (model r plans) (optimizedKernel lr wd b1 b2 n B) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp (maxSteps:=1000000) [optimizedKernel,commuted_updateKernel,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,State.setReg,
    ComputeDType.eraseDType,cmp_lt,cmp_eq,State.scatter_regs,State.masked_scatter_regs,State.masked_scatter_pids,decide_eq_true_eq,hBlock,hBlock']
  rfl

private theorem sameMemory (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext) :
    (leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val.mem=(rightExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val.mem := by
  simp only [leftExecution,rightExecution,bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,
    State.masked_scatter_memory,State.setReg_mem]
  congr 1
  funext mem i
  by_cases h : s.pids 0*B+i.1.val<n
  · simp only [h,if_true]
    rw [MaskedBinaryAdd.roundedGood r plans]
  · simp [h]

private theorem both_safe (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (s : State Ext)
    (bounds : RegionName→Nat) (pid : s.pids 0=0)
    (hp : ∀ i : Fin B,i.val<n→i.val<bounds "p")
    (hg : ∀ i : Fin B,i.val<n→i.val<bounds "grad")
    (hm : ∀ i : Fin B,i.val<n→i.val<bounds "exp_avg") :
    TraceSafe (model r plans) bounds (originalKernel lr wd b1 b2 n B) s ∧
      TraceSafe (model r plans) bounds (optimizedKernel lr wd b1 b2 n B) s := by
  constructor <;>
    simp (maxSteps:=1000000) [TraceSafe,originalKernel,update_fn_kernel,optimizedKernel,commuted_updateKernel,
      ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
      Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,
      Safety.addressSafe_unfold,Safety.maskActive_unfold,step,evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,State.setReg,ComputeDType.eraseDType,
      cmp_lt,cmp_eq,pid,hp,hg,hm,State.scatter_regs,State.masked_scatter_regs,State.masked_scatter_pids,decide_eq_true_eq]
  all_goals repeat' apply And.intro
  all_goals first | exact hp | exact hg | exact hm | trivial

private theorem frame_left (r : Rounding) (plans : Plans) (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : State Ext)
    (pid : s.pids 0=0) (vals : (IO.FP.io Ext lr wd b1 b2 n B).Inputs) :
    (IO.FP.io Ext lr wd b1 b2 n B).Frame vals s (leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val := by
  intro rg off outside
  have h0 : rg≠"p" ∨ ∀ i : TileIndex [B], i∈TileShape.allIndices [B] → i.1.val<n → off≠i.1.val := by
    by_cases h:rg="p"
    · right
      intro i _ hi
      have act : (IO.FP.io Ext lr wd b1 b2 n B).outputMask (0:Fin 2) vals i := by
        change TileShape.linearIndex [B] i<n
        simpa [TileShape.linearIndex,TileShape.product] using hi
      have he := outside.1 (0:Fin 2) i act
      change rg≠"p" ∨ off≠TileShape.linearIndex [B] i at he
      simpa [TileShape.linearIndex,TileShape.product] using he.resolve_left (not_not_intro h)
    · exact Or.inl h
  have h1 : rg≠"exp_avg" ∨ ∀ i : TileIndex [B], i∈TileShape.allIndices [B] → i.1.val<n → off≠i.1.val := by
    by_cases h:rg="exp_avg"
    · right
      intro i _ hi
      have act : (IO.FP.io Ext lr wd b1 b2 n B).outputMask (1:Fin 2) vals i := by
        change TileShape.linearIndex [B] i<n
        simpa [TileShape.linearIndex,TileShape.product] using hi
      have he := outside.1 (1:Fin 2) i act
      change rg≠"exp_avg" ∨ off≠TileShape.linearIndex [B] i at he
      simpa [TileShape.linearIndex,TileShape.product] using he.resolve_left (not_not_intro h)
    · exact Or.inl h
  simp only [leftExecution,bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,pid,Nat.zero_mul,Nat.zero_add]
  rw [State.masked_scatter_frame _ _ _ _ _ _ _ h1,State.masked_scatter_frame _ _ _ _ _ _ _ h0]

theorem legal_inputs (lr wd b1 b2 : ℝ) (n B : Nat) :
    ∃ r : Rounding,AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext lr wd b1 b2 n B).Inputs,
      IO.FP.admissible lr wd b1 b2 n B vals ∧ StandardInputs (IO.FP.io Ext lr wd b1 b2 n B) vals ∧
      ∃ b s,(IO.FP.io Ext lr wd b1 b2 n B).InBounds b vals ∧ (IO.FP.io Ext lr wd b1 b2 n B).InputCells vals s := by
  classical
  let io:=IO.FP.io Ext lr wd b1 b2 n B
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then B else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        (change TileShape.linearIndex [B] j<B;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
    · intro k j act;change Fin 2 at k;fin_cases k <;>
        (change TileShape.linearIndex [B] j<B;simpa [TileShape.linearIndex,TileShape.product] using j.1.isLt)
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

theorem equivalence_proof (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : Rules) :
    original lr wd b1 b2 n B ≡[R] candidate lr wd b1 b2 n B := by
  apply RoundedKernelPair.of_equivalent R
    (p:=original lr wd b1 b2 n B) (q:=candidate lr wd b1 b2 n B) rfl
  intro r ok plans vals dom std bounds hb initial cells xs hx ys hy
  let a:=originalKernel lr wd b1 b2 n B
  let z:=optimizedKernel lr wd b1 b2 n B
  let g : LaunchProgram := {pids:=fun _=>0}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let s:=(g.on a (model r plans)).initial initial
  have pid : s.pids 0=0 := rfl
  have hinput0 (i : Fin B) (hi:i.val<n) : i.val<bounds "p" := by
    have act : (IO.FP.io Ext lr wd b1 b2 n B).inputMask (0:Fin 3) vals (i,()) := by
      change TileShape.linearIndex [B] (i,())<n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have h:=hb.2.1 (0:Fin 3) (i,()) act
    change TileShape.linearIndex [B] (i,())<_ at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have hinput1 (i : Fin B) (hi:i.val<n) : i.val<bounds "grad" := by
    have act : (IO.FP.io Ext lr wd b1 b2 n B).inputMask (1:Fin 3) vals (i,()) := by
      change TileShape.linearIndex [B] (i,())<n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have h:=hb.2.1 (1:Fin 3) (i,()) act
    change TileShape.linearIndex [B] (i,())<_ at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have hinput2 (i : Fin B) (hi:i.val<n) : i.val<bounds "exp_avg" := by
    have act : (IO.FP.io Ext lr wd b1 b2 n B).inputMask (2:Fin 3) vals (i,()) := by
      change TileShape.linearIndex [B] (i,())<n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have h:=hb.2.1 (2:Fin 3) (i,()) act
    change TileShape.linearIndex [B] (i,())<_ at h
    simpa [TileShape.linearIndex,TileShape.product] using h
  have safe:=both_safe r plans lr wd b1 b2 n B s bounds pid hinput0 hinput1 hinput2
  let u:=(leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val
  let v:=(rightExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).val
  have mem : u.mem=v.mem := sameMemory (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s
  have frame : (IO.FP.io Ext lr wd b1 b2 n B).Frame vals initial u :=
    frame_left (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s pid vals
  refine ⟨⟨safe.1,fun _ _=>trivial⟩,⟨safe.2,fun _ _=>trivial⟩,u,v,?_,?_,?_,frame,?_⟩
  · change (FP.Structural.exec (model r plans) a s).bind some=some u
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (leftExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).property
  · change (FP.Structural.exec (model r plans) z s).bind some=some v
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (rightExecution (hBlock := hBlock) (hBlock' := hBlock') r plans lr wd b1 b2 n B s).property
  · intro o j act;unfold outputCell;rw [mem]
  · intro rg off outside;rw [←mem];exact frame rg off outside

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
