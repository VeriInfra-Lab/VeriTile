import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixLoop
import bench.examples.HyperConnectionsDepth.Proofs.RoundedMatrixTail
import bench.examples.HyperConnectionsDepth.Proofs.Shapes
namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def flatIndex {a b : Nat} (i : Fin a) (j : Fin b) : Fin (a*b) :=
  ⟨i.val*b+j.val,by have h:=i.isLt;have h':=j.isLt;nlinarith⟩

theorem complete_matrix (S T D I : Nat) (tau : ℝ)
    (hShape : MatrixCorrect.MatrixShapes S T D) (R : Rules) :
    original S T D I tau ≡[R] candidate S T D I tau := by
  apply RoundedKernelPair.of_equivalent R (p:=original S T D I tau) (q:=candidate S T D I tau) rfl
  intro r ok plans vals adm std bounds hb initial cells xs hx ys hy
  let a:=source Bool.false S T D I tau
  let z:=source Bool.true S T D I tau
  let g : LaunchProgram:={pids:=fun _=>0}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=model r plans
  let s:=(g.on a M).initial initial
  have pid : s.pids 0=0 := rfl
  have read0 (i : Fin S) (j : Fin D) : i.val*D+j.val<bounds "res_mix" := by
    have h:=hb.2.1 (0:Fin 3) (flatIndex i j,()) trivial
    change TileShape.linearIndex [S*D] (flatIndex i j,()) < bounds "res_mix" at h
    simpa [TileShape.linearIndex,TileShape.product,flatIndex] using h
  have read1 (i : Fin T) (j : Fin D) : i.val*D+j.val<bounds "branch_out" := by
    have h:=hb.2.1 (1:Fin 3) (flatIndex i j,()) trivial
    change TileShape.linearIndex [T*D] (flatIndex i j,()) < bounds "branch_out" at h
    simpa [TileShape.linearIndex,TileShape.product,flatIndex] using h
  have read2 (i : Fin T) (j : Fin S) : i.val*S+j.val<bounds "h_post" := by
    have h:=hb.2.1 (2:Fin 3) (flatIndex i j,()) trivial
    change TileShape.linearIndex [T*S] (flatIndex i j,()) < bounds "h_post" at h
    simpa [TileShape.linearIndex,TileShape.product,flatIndex] using h
  have write (i : TileIndex [S,D]) : s.pids 0*(S*D)+i.1.val*D+i.2.1.val<bounds "out" := by
    have h:=hb.2.2.1 (0:Fin 1) (flatIndex i.1 i.2.1,()) trivial
    rw [pid,Nat.zero_mul,Nat.zero_add]
    change TileShape.linearIndex [S*D] (flatIndex i.1 i.2.1,()) < bounds "out" at h
    simpa [TileShape.linearIndex,TileShape.product,flatIndex] using h
  obtain ⟨pre,ran,ready⟩:=prefix_run M S T D I tau s
  have preSafe:=prefix_safe M S T D I tau s bounds pid read0 read1 read2
  obtain ⟨mid,loopRan,loopSafe,midReady⟩:=loop_complete M S T D I tau s pre ready 0 I bounds
  obtain ⟨u,v,ru,rv,mem,fr⟩:=tail_complete r plans S T D I tau s mid midReady
  have frame : (IO.FP.io Ext S T D I tau).Frame vals initial u := by
    intro rg off outside
    apply fr
    by_cases ne : rg≠"out"
    · exact Or.inl ne
    · right;intro i hit
      have h := outside.1 (0:Fin 1) (flatIndex i.1 i.2.1,()) trivial
      change rg≠"out" ∨ off≠TileShape.linearIndex [S*D] (flatIndex i.1 i.2.1,()) at h
      rw [pid,Nat.zero_mul,Nat.zero_add] at hit
      exact h.elim ne (fun y=>y (by simpa [TileShape.linearIndex,TileShape.product,flatIndex] using hit))
  have safe (cand : Bool) : TraceSafe M bounds (source cand S T D I tau) s := by
    unfold TraceSafe
    rw [source_split,List.append_assoc,Safety.traceSafeList_append]
    refine ⟨preSafe,?_⟩
    intro t ht
    rw [ran] at ht;cases ht
    apply Safety.traceSafeList_cons_of_step
    · simpa [Safety.stepSafe_unfold] using loopSafe
    · simpa [step] using loopRan
    · exact tail_safe r plans cand S T D I tau s mid midReady bounds write
  have exec (cand : Bool) (t : State Ext) (ht:run M (suffix cand S T D I tau) mid=some t) :
      FP.Structural.exec M (source cand S T D I tau) s=some t := by
    have hv : (source cand S T D I tau).ShapesValid := by
      cases cand
      · exact MatrixCorrect.matrixOriginal_computeShapesValid hShape
      · exact MatrixCorrect.matrixOptimized_computeShapesValid hShape
    rw [FP.Structural.exec_of_shapesValid _ hv]
    rw [source_split,List.append_assoc,run_append,ran]
    simp only [List.singleton_append,run,step,Nat.zero_add] at *
    change (loop M "iter" 0 I (loopCode S T D I tau) pre).bind (fun x=>run M (suffix cand S T D I tau) x)=some t
    rw [loopRan]
    exact ht
  refine ⟨⟨safe Bool.false,fun _ _=>trivial⟩,⟨safe Bool.true,fun _ _=>trivial⟩,u,v,?_,?_,?_,frame,?_⟩
  · change (FP.Structural.exec M a s).bind some=some u
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (exec Bool.false u ru)
  · change (FP.Structural.exec M z s).bind some=some v
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (exec Bool.true v rv)
  · intro o j act;unfold outputCell;rw [mem]
  · intro rg off outside;rw [←mem];exact frame rg off outside

theorem legal_inputs_matrix :
    let io:=IO.FP.io Ext 1 1 1 1 1
    ∃ r : Rounding,AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible 1 1 1 1 1 vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let io:=IO.FP.io Ext 1 1 1 1 1
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hn=>if_neg hn,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        (change TileIndex [1] at j;have h : j=(0,()) := Subsingleton.elim _ _;subst j;decide)
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1] at j;have h : j=(0,()) := Subsingleton.elim _ _;subst j;decide
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean complete_matrix
#axiomsClean legal_inputs_matrix
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
