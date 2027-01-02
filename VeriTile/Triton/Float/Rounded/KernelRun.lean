import VeriTile.Triton.Float.Rounded.StrictBridge
import VeriTile.Triton.Float.Rounded.Roundings
import VeriTile.Triton.Float.MaskedScatter
import VeriTile.Triton.Memory.NoOverflow

/-! Tools for `KernelsAgree`: running a kernel without overflow, and showing
that a program has a standard launch, so that its equivalence is not vacuous. -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
noncomputable section

/-- A pointwise operation as a function of the lane. -/
theorem bop_eq {A B C : Type} {a b out : TileShape} (f : A → B → C) (bc : Broadcast a b out)
    (va : TileIndex a → A) (vb : TileIndex b → B) :
    bop f bc va vb = fun i => f (va (bc.leftIndex i)) (vb (bc.rightIndex i)) := rfl

/-- Simplify the first statement of a run before the ones after it: the rest of
the run is not visited until the state it starts from is known. -/
theorem StrictRun.bind_congr_left {A B : Type} {x y : Option A} (f : A → Option B) (h : x = y) :
    x.bind f = y.bind f := by rw [h]

namespace StrictRun
attribute [scoped congr] bind_congr_left
end StrictRun

/-- `NoOverflow` of a straight-line kernel: runs it with integers that must lie
in their types, and proves every int32 range from the bounds in the context.
Register writes stay folded: a lookup skips the other registers by name.
`Tile.scalar_eta` would undo `Tile.scalar`, which the test of an `if` meets.
The list names the kernel, the shape conditions and the facts about the
backend that its floating operations need. -/
macro "structural_no_overflow " "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  open scoped StrictRun in
  simp (maxSteps := 2000000) (disch := first | decide | int32_range) [↓Option.bind_eq_bind, NoOverflow,
    FP.Structural.exec, run, step, stepAlg, evalExpr, evalComputeOp, evalOp_unfold, Option.bind_some,
    numeric, numericLt, numericLe, numericEq, natLt, natLe, bop_eq, Broadcast.leftIndex, Broadcast.rightIndex,
    store, Region.cast, State.scatter_regs, State.masked_scatter_regs, State.masked_scatter_pids,
    ComputeDType.eraseDType, TileShape.axisDim, TileShape.eraseAxis, Tile.scalar, -Tile.scalar_eta,
    fitAll_i32, fitNatAll_i32, $ls,*])

/-- The row-major index of a one-dimensional window is the lane number. -/
theorem linearIndex_flat {n : Nat} (i : TileIndex [n]) : TileShape.linearIndex [n] i = i.1.val := by
  simp [TileShape.linearIndex, TileShape.product]

/-- The window of program 0 on a flat channel of `n` elements lies below `n`. -/
theorem flat_lt {n base : Nat} (i : TileIndex [n]) :
    0 * base + TileShape.linearIndex [n] i < n := by
  rw [linearIndex_flat, Nat.zero_mul, Nat.zero_add]
  exact i.1.isLt

/-- A `range(n)` loop does not overflow when its body does not, from every
state an invariant of the loop allows. -/
theorem loop_noOverflow {α : Type} [Inhabited α] (M : Algebra α) (idx : RegName) (stop : Nat)
    (body : List ComputeStmt) (Inv : Nat → State α → Prop)
    (step : ∀ i s, i < stop → Inv i s →
      ∃ t, run (M.withInt .strict) body (s.setReg idx .nat [] (fun _ => i)) = some t ∧ Inv (i + 1) t) :
    ∀ n start s, start + n = stop → Inv start s →
      ∃ t, loop (M.withInt .strict) idx start stop body s = some t ∧ Inv stop t := by
  intro n
  induction n with
  | zero =>
      intro start s h inv
      obtain rfl : start = stop := h
      exact ⟨s, by rw [loop]; simp, inv⟩
  | succ n ih =>
      intro start s h inv
      obtain ⟨u, hu, inv'⟩ := step start s (by omega) inv
      obtain ⟨t, ht, inv''⟩ := ih (start + 1) u (by omega) inv'
      refine ⟨t, ?_, inv''⟩
      rw [loop]
      simp only [show start < stop by omega, ite_true, hu, bind, Option.bind_some]
      exact ht

/-- `NoOverflow` from a strict run of the statements. -/
theorem noOverflow_of_run {α : Type} [Inhabited α] (M : Algebra α) {k : ComputeKernel}
    {s t : State α} (shapes : k.ShapesValid)
    (h : run (M.withInt .strict) k.surfaceBody s = some t) : NoOverflow M k s := by
  unfold NoOverflow
  rw [FP.Structural.exec_of_shapesValid _ shapes, h]
  rfl

/-- Kernels run in sequence do not overflow when each runs without overflow, and
keeps the program ids, from every state with these program ids. -/
theorem noOverflow_seq {α : Type} [Inhabited α] (M : Algebra α) :
    ∀ (ins outs : List RegionName) (ks : List ComputeKernel) (s : State α),
      (∀ k ∈ ks, ∀ t : State α, t.pids = s.pids →
        (FP.Structural.exec (M.withInt .strict) k t).map State.pids = some s.pids) →
      NoOverflow M (ComputeKernel.seq ins outs ks) s
  | _, _, [], s, _ => by
      unfold NoOverflow
      rw [exec_seq_nil]
      rfl
  | ins, outs, k :: ks, s, h => by
      obtain ⟨t, ht, hp⟩ := Option.map_eq_some_iff.mp (h k (by simp) s rfl)
      unfold NoOverflow
      rw [exec_seq_cons, ht]
      exact noOverflow_seq M ins outs ks t fun k' hk u hu => by
        rw [hp]
        exact h k' (by simp [hk]) u (hu.trans hp)

/-- Two kernels differ from the state `s` on the backend `A`, whose integers are
mathematical: neither overflows, both are memory safe, both run, and some
active output cell differs. -/
structure KernelsDiffer (A : Algebra Ext) (io : ProgramIO Ext Ext) (vals : io.Inputs)
    (bounds : RegionName → Nat) (kp kq : ComputeKernel) (s : State Ext) : Prop where
  noOverflow_left : NoOverflow A kp s
  noOverflow_right : NoOverflow A kq s
  safe_left : TraceSafe A bounds kp s
  safe_right : TraceSafe A bounds kq s
  outputs : ∃ a b, FP.Structural.exec A kp s = some a ∧ FP.Structural.exec A kq s = some b ∧
    ∃ o j, io.outputMask o vals j ∧ outputCell io vals o j a ≠ outputCell io vals o j b

/-- A counterexample for two kernels, each launched as the program with id
`pid` on axis 0, holds in every configuration of Triton 3.7.1. -/
theorem inequivalent_of_kernels (M : TritonConfig) {io : Nat → ProgramIO Ext Ext}
    {admissible : (pid : Nat) → (io pid).Inputs → Prop} {p q : Program io admissible}
    {kp kq : ComputeKernel} (pid : Nat)
    (hp : p.launches = fun pid _ => [KernelLaunch.at kp pid])
    (hq : q.launches = fun pid _ => [KernelLaunch.at kq pid])
    (r : Rounding) (ok : AdmitsTable r) (plans : Plans) (vals : (io pid).Inputs)
    (adm : admissible pid vals) (std : StandardInputs (io pid) vals)
    (launch : StandardLaunch (io pid) vals [KernelLaunch.at kp pid])
    (bounds : RegionName → Nat) (s : State Ext) (inb : (io pid).InBounds bounds vals)
    (cells : (io pid).InputCells vals s) (pids : s.pids = axis0 pid)
    (differ : KernelsDiffer (backend r plans) (io pid) vals bounds kp kq s) :
    (p.pair q pid).Inequivalent M := by
  obtain ⟨np, nq, sp, sq, a, b, ha, hb, o, j, mask, ne⟩ := differ
  have start : { s with pids := axis0 pid } = s := by rw [← pids]
  have run (k : ComputeKernel) (t : State Ext) (no : NoOverflow (backend r plans) k s)
      (h : FP.Structural.exec (backend r plans) k s = some t) :
      runSchedule (runs [(k, { pids := axis0 pid })] M r plans) s = some t := by
    refine (runSchedule_singleton _ _).trans ?_
    change FP.Structural.exec (machineBackend M r plans) k { s with pids := axis0 pid } = some t
    rw [start]
    exact (no.exec_eq M.model.int .exact).trans h
  have safe (k : ComputeKernel) (no : NoOverflow (backend r plans) k s)
      (h : TraceSafe (backend r plans) bounds k s) :
      ScheduleSafe bounds (runs [(k, { pids := axis0 pid })] M r plans) s := by
    refine (scheduleSafe_singleton _ _ _).mpr ?_
    change TraceSafe (machineBackend M r plans) bounds k { s with pids := axis0 pid }
    rw [start]
    exact no.traceSafe .exact M.model.int h
  refine ⟨r, ok, plans, vals, adm, std, ?_, bounds, s, inb, cells,
    [(kp, { pids := axis0 pid })], ?_, safe kp np sp, a, run kp a np ha, fun ys hys => ?_⟩
  · change StandardLaunch (io pid) vals (p.launches pid vals)
    rw [congrFun (congrFun hp pid) vals]
    exact launch
  · change Serialization (p.launches pid vals) _
    rw [congrFun (congrFun hp pid) vals]
    exact (serialization_one_program _ _ _).mpr rfl
  · change Serialization (q.launches pid vals) ys at hys
    rw [congrFun (congrFun hq pid) vals] at hys
    obtain rfl := (serialization_one_program _ _ _).mp hys
    exact ⟨safe kq nq sq, b, run kq b nq hb, o, j, mask, ne⟩

/-- `p` has a standard launch on legal inputs: some index, some rounding that
admits the rule table, admissible inputs within the standard bound, and a
memory that holds them. The premises of `p ≡[M, R] q` can then be met. -/
def Program.HasStandardLaunch {ι : Type} {io : ι → ProgramIO Ext Ext}
    {admissible : (i : ι) → (io i).Inputs → Prop} (p : Program io admissible) : Prop :=
  ∃ i, ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (io i).Inputs,
    admissible i vals ∧ StandardInputs (io i) vals ∧
    StandardLaunch (io i) vals (p.launches i vals) ∧
    ∃ bounds s, (io i).InBounds bounds vals ∧ (io i).InputCells vals s

/-- Zero inputs give a standard launch when Triton compiles the kernels and the
windows lie below `size ≤ 2^31`. -/
theorem Program.hasStandardLaunch_of_zero {ι : Type} {io : ι → ProgramIO Ext Ext}
    {admissible : (i : ι) → (io i).Inputs → Prop} (p : Program io admissible) (i : ι) (size : Nat)
    (hsize : size ≤ 2147483648)
    (real : ∀ k : Fin (io i).inputs.length, (io i).inputs[k].dtype = .real)
    (adm : ∀ vals, admissible i vals)
    (sizes : ∀ vals, ∀ l ∈ p.launches i vals, l.kernel.StandardSizes)
    (read : ∀ k vals j, (io i).read k vals j < size)
    (write : ∀ k vals j, (io i).write k vals j < size)
    (scratch : ∀ k vals j, (io i).scratchWrite k vals j < size)
    (buffers : (∀ k : Fin (io i).inputs.length, (io i).inputs[k].buf ∈ (io i).buffers) ∧
      (∀ k : Fin (io i).outputs.length, (io i).outputs[k].buf ∈ (io i).buffers) ∧
      ∀ k : Fin (io i).scratch.length, (io i).scratch[k].buf ∈ (io i).buffers) :
    p.HasStandardLaunch := by
  classical
  have zero : ∀ d : TileDType, d = .real →
      BoundedValue d (defaultValue d) ∧
        Cell.mk .real ((io i).encode (.fin 0)) = Cell.mk d (mapValue (io i).encode d (defaultValue d : Value Ext d)) := by
    rintro _ rfl
    exact ⟨⟨0, rfl, by norm_num [standardBound]⟩, rfl⟩
  refine ⟨i, nearestExactSingle, nearestExactSingle_admitsTable,
    fun k _ => defaultValue (io i).inputs[k].dtype, adm _, fun k _ _ => (zero _ (real k)).1,
    ⟨sizes _, fun k j => lt_of_lt_of_le (read k _ j) hsize,
      fun k j => lt_of_lt_of_le (write k _ j) hsize,
      fun k j => lt_of_lt_of_le (scratch k _ j) hsize⟩,
    fun rg => if rg ∈ (io i).buffers then size else 0,
    { mem := fun _ _ => .mk .real ((io i).encode (.fin 0)), regs := fun _ _ _ => none, pids := fun _ => 0,
      numPids := fun _ => 1, undef := fun d _ _ => defaultValue d },
    ⟨fun rg hn => ite_eq_right hn, fun k j _ => ?_, fun k j _ => ?_, fun k j _ => ?_⟩,
    fun k _ _ => (zero _ (real k)).2⟩
  · exact lt_of_lt_of_eq (read k _ j) (ite_eq_left (buffers.1 k)).symm
  · exact lt_of_lt_of_eq (write k _ j) (ite_eq_left (buffers.2.1 k)).symm
  · exact lt_of_lt_of_eq (scratch k _ j) (ite_eq_left (buffers.2.2 k)).symm

#axiomsClean noOverflow_seq
#axiomsClean loop_noOverflow
#axiomsClean inequivalent_of_kernels
#axiomsClean Program.hasStandardLaunch_of_zero
end
end VeriTile.Bench.RoundedKernelPair
