import bench.examples.Welford.Kernels
import VeriTile.Triton
import VeriTile.Examples.Common
import VeriTile.Meta.StatementAudit

/-! Real execution, arithmetic and memory lemmas for Welford.
The public IO contracts and mathematical formulas are in ../TritonCorrect.lean. -/

set_option maxRecDepth 24000
set_option maxHeartbeats 5000000

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)
open scoped VeriTile.Triton.KernelIO₁ₓ₂

/- Only the current shared source is executable. Mathematical views below are
its dtype erasure; these local reductions expose that view to execution proofs. -/
attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType FloatDType.toTileDType
attribute [local simp] twopassWelfordKernel onlineWelfordKernel

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Mathematical views of the current raw sources. -/
def twopassMathKernel (xReg meanReg varReg : RegionName)
    (blockSize rowStride : Nat) : ComputeKernel :=
  (twopassWelfordKernel xReg meanReg varReg blockSize rowStride).eraseDType

def onlineMathKernel (xReg meanReg varReg : RegionName)
    (blockSize rowStride : Nat) : ComputeKernel :=
  (onlineWelfordKernel xReg meanReg varReg blockSize rowStride).eraseDType

/-- Statement decomposition of the complete erased source, including the
uint64 count conversion. The algorithm equalities below connect these proof
steps to the authoritative raw Python programs. -/
def twoPassStatements (x mean variance : RegionName) (N stride : Nat) : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
   .assign .int [N] "offs" (Op.intFit (IntType.i32 : IntCheck) (.add .int .scalarL
     (Op.intFit (IntType.i32 : IntCheck) (.mul .int .nil (.castNatToInt (.ref .nat [] "pid"))
       (.castNatToInt (.constNat stride)))) (.castNatToInt (.arange N)))),
   .assign .real [N] "x" (.load .real (.region x (Op.accessOffset (.ref .int [N] "offs"))) .none),
   .assign .real [] "count" (.natToReal (.full []
     (.mod .nat (IntegerExpr.sameShape []) (.constNat N) (.full [] (.constNat (2^64)))))),
   .assign .real [] "s_x" (.reduceSum ⟨0,by simp⟩ Bool.false (.ref .real [N] "x")),
   .assign .real [] "μ" (.div .real .nil (.ref .real [] "s_x") (.ref .real [] "count")),
   .assign .real [N] "d" (.sub .real .scalarR (.ref .real [N] "x") (.ref .real [] "μ")),
   .assign .real [] "s_d2" (.reduceSum ⟨0,by simp⟩ Bool.false
     (.mul .real (Broadcast.consSame Broadcast.nil) (.ref .real [N] "d") (.ref .real [N] "d"))),
   .assign .real [] "v" (.div .real .nil (.ref .real [] "s_d2") (.ref .real [] "count")),
   .store .real [] (.region mean (.constNat 0)) (.ref .real [] "μ") .none,
   .store .real [] (.region variance (.constNat 0)) (.ref .real [] "v") .none]

def onlineStatements (x mean variance : RegionName) (N stride : Nat) : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
   .assign .real [] "M" (.const 0.0), .assign .real [] "S" (.const 0.0),
   .forLoop "i" N (onlineWelfordLoopBody x stride),
   .assign .real [] "count" (.natToReal (.full []
     (.mod .nat (IntegerExpr.sameShape []) (.constNat N) (.full [] (.constNat (2^64)))))),
   .store .real [] (.region mean (.constNat 0)) (.ref .real [] "M") .none,
   .store .real [] (.region variance (.constNat 0))
     (.div .real .nil (.ref .real [] "S") (.ref .real [] "count")) .none]

private theorem erased_algorithm (source : ComputeKernel) (alg : Kernel)
    (h : source.toAlgorithm? = .ok alg) : source.eraseDType.toAlgKernel = alg.eraseDType := by
  simp only [ComputeKernel.eraseDType,h,ComputeKernel.toAlgKernel_fromKernelBody]

@[simp] theorem twopass_algorithm (x mean variance : RegionName) (N stride : Nat) :
    (twopassMathKernel x mean variance N stride).toAlgKernel =
      { inputs := [x], outputs := [mean,variance], body := twoPassStatements x mean variance N stride } := by
  have h : (twopassWelfordKernel x mean variance N stride).toAlgorithm? =
      .ok (twopassWelfordKernel x mean variance N stride).toAlgKernel := rfl
  rw [show (twopassMathKernel x mean variance N stride).toAlgKernel =
      (twopassWelfordKernel x mean variance N stride).toAlgKernel.eraseDType from
    erased_algorithm _ _ h]
  simp [twoPassStatements]

@[simp] theorem online_algorithm (x mean variance : RegionName) (N stride : Nat) :
    (onlineMathKernel x mean variance N stride).toAlgKernel =
      { inputs := [x], outputs := [mean,variance], body := onlineStatements x mean variance N stride } := by
  have h : (onlineWelfordKernel x mean variance N stride).toAlgorithm? =
      .ok (onlineWelfordKernel x mean variance N stride).toAlgKernel := rfl
  rw [show (onlineMathKernel x mean variance N stride).toAlgKernel =
      (onlineWelfordKernel x mean variance N stride).toAlgKernel.eraseDType from
    erased_algorithm _ _ h]
  simp [onlineStatements, onlineWelfordLoopBody]

variable (rowStride : Nat)

private def P_welford {N : Nat} (rowStride : Nat) (xs : Fin N → ℝ)
    (xReg : RegionName)
    (origPid : Nat) (k : Nat) (s : BlockState) : Prop :=
  s.regs .real [] "M" = some (Tile.scalar (welfordMean xs k))
  ∧ s.regs .real [] "S" = some (Tile.scalar (welfordS xs k))
  ∧ s.regs .nat [] "pid" = some (Tile.scalar origPid)
  ∧ s.pid = origPid
  ∧ InputRowLoadedAt s xReg rowStride N xs

private theorem online_welford_step
    {N : Nat} (xs : Fin N → ℝ) (xReg : RegionName) (origPid i : Nat)
    (s : BlockState) (hi : i < N)
    (hP : P_welford rowStride xs xReg origPid i s) :
    ∃ s',
      stepStmts (onlineWelfordLoopBody xReg rowStride)
        (s.setReg "i" .nat [] (Tile.scalar i)) = some s' ∧
      P_welford rowStride xs xReg origPid (i + 1) s' := by
  rcases hP with ⟨hM, hS, hpidReg, hpid, hX⟩
  let xi : ℝ := xs ⟨i, hi⟩
  have hxi : xi = xs ⟨i, hi⟩ := rfl
  have hxmem : s.readMem xReg (origPid * rowStride + i) = Ext.fin xi := by
    have hx := hX ⟨i, hi⟩
    rw [hpid] at hx
    exact hx
  have hxmem' := hxmem
  simp only [BlockState.readMem] at hxmem'
  let m : ℝ := welfordMean xs i
  let ssum : ℝ := welfordS xs i
  let delta : ℝ := xi - m
  let m' : ℝ := m + delta / ((i : ℝ) + 1)
  let delta2 : ℝ := xi - m'
  let ssum' : ℝ := ssum + delta * delta2
  let s' :=
    (((((s.setReg "i" .nat [] (Tile.scalar i)).setReg
      "xi" .real [] (Tile.scalar xi)).setReg
      "delta" .real [] (Tile.scalar delta)).setReg
      "M" .real [] (Tile.scalar m')).setReg
      "delta2" .real [] (Tile.scalar delta2)).setReg
      "S" .real [] (Tile.scalar ssum')
  refine ⟨s', ?_, ?_⟩
  · -- Reduce loop body via simp; remaining goal is structural equality of
    -- Ext arithmetic terms (↑a + ↑b vs ↑(a + b) etc.) which matches via
    -- Ext.coe_add / coe_mul in reverse, plus rfl on the outer setReg shell.
    simp [onlineWelfordLoopBody, stepStmts, stepStmt, Tile.bop,
      Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
      NumericDType.div, BlockState.readMem, hxmem', hM, hS, hpidReg,
      xi, m, ssum, delta, m', delta2, ssum', s',
      Ext.realAdd, Ext.realSub, Ext.realMul, Ext.realDiv,
      BlockState.setReg, (by positivity : ((i : ℝ) + 1) ≠ 0)]
    first | rfl | (simp only [sub_eq_add_neg, neg_add, add_comm, add_left_comm]) | ring_nf
  · simp [P_welford, s', InputRowLoadedAt, welfordMean, welfordS, hi, xi, m,
      ssum, delta, m', delta2, ssum', hpidReg, hpid, hxi]
    intro j
    have hx := hX j
    rw [hpid] at hx
    exact hx

/-- A successful `assign` step only touches registers, never memory. -/
private theorem stepStmt_assign_mem {dtype : TileDType} {shape : TileShape}
    {name : RegName} {e : Op dtype shape} {t t' : BlockState}
    (h : stepStmt (Stmt.assign dtype shape name e) t = some t')
    (r : RegionName) (o : Nat) : t'.mem r o = t.mem r o := by
  simp only [stepStmt] at h
  cases hv : evalOp e t with
  | none => rw [hv] at h; exact absurd h (by simp)
  | some v =>
      rw [hv] at h
      injection h with h
      subst h
      rfl

/-- A successful run of a list of `assign` statements leaves memory unchanged. -/
private theorem stepStmts_assigns_mem :
    ∀ (l : List Stmt),
      (∀ st ∈ l, ∃ (dtype : TileDType) (shape : TileShape) (name : RegName)
        (e : Op dtype shape), st = Stmt.assign dtype shape name e) →
      ∀ t t' : BlockState, stepStmts l t = some t' →
        ∀ (r : RegionName) (o : Nat), t'.mem r o = t.mem r o := by
  intro l
  induction l with
  | nil =>
      intro _ t t' h r o
      simp only [stepStmts.nil, Option.some.injEq] at h
      subst h
      rfl
  | cons hd tl ih =>
      intro hall t t' h r o
      unfold stepStmts at h
      cases hhd : stepStmt hd t with
      | none => simp [hhd] at h
      | some tmid =>
          simp only [hhd] at h
          obtain ⟨dt, sh, nm, e, heq⟩ := hall hd (by simp)
          subst heq
          rw [ih (fun st hst => hall st (List.mem_cons_of_mem _ hst)) tmid t' h r o,
            stepStmt_assign_mem hhd r o]

/-- Every statement of the online Welford loop body is an `assign`. -/
private theorem onlineWelfordLoopBody_assigns (xReg : RegionName)
    (stride : Nat) :
    ∀ st ∈ onlineWelfordLoopBody xReg stride,
      ∃ (dtype : TileDType) (shape : TileShape) (name : RegName)
        (e : Op dtype shape), st = Stmt.assign dtype shape name e := by
  intro st hst
  simp only [onlineWelfordLoopBody, List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, _, _, _, rfl⟩

theorem welford_eq_two_pass_total {n : Nat} (x : Fin n → ℝ) :
    welfordMean x n = twoPassMean x ∧ welfordS x n = twoPassS x := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact ⟨by simp [welfordMean, twoPassMean], by simp [welfordS, twoPassS]⟩
  · exact welford_eq_two_pass hn x

/-- The three register initializations preceding the shared online loop. -/
def loopInitial (s : BlockState) : BlockState :=
  ((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg
    "M" .real [] (Tile.scalar (Ext.fin 0))).setReg "S" .real [] (Tile.scalar (Ext.fin 0))

/-- The online loop computes the two-pass statistics and leaves all memory
unchanged. This also supplies the loop proof for real LayerNorm correctness. -/
theorem welford_loop_run (N rowStride : Nat) (xReg : RegionName) (s : BlockState)
    (xs : Fin N → ℝ) (hx : InputRowLoadedAt s xReg rowStride N xs) :
    ∃ t, stepForLoopAux "i" 0 N (onlineWelfordLoopBody xReg rowStride) (loopInitial s) = some t ∧
      t.regs .real [] "M" = some (Tile.scalar (twoPassMean xs)) ∧
      t.regs .real [] "S" = some (Tile.scalar (twoPassS xs)) ∧
      t.regs .nat [] "pid" = some (Tile.scalar s.pid) ∧
      t.pid = s.pid ∧ ∀ (r : RegionName) o, t.mem r o = s.mem r o := by
  have hinit : P_welford rowStride xs xReg s.pid 0 (loopInitial s) ∧
      ∀ (r : RegionName) o, (loopInitial s).mem r o = s.mem r o := by
    refine ⟨?_, fun r o => rfl⟩
    simp [P_welford, loopInitial, welfordMean, welfordS]
    exact hx
  obtain ⟨t, he, hp, hm⟩ := forLoop_inv
    (idx := "i") (n := N) (body := onlineWelfordLoopBody xReg rowStride)
    (P := fun k t => P_welford rowStride xs xReg s.pid k t ∧
      ∀ (r : RegionName) o, t.mem r o = s.mem r o)
    (s_init := loopInitial s) hinit (fun i t hi hp => by
      obtain ⟨hp, hm⟩ := hp
      obtain ⟨t', he, hp'⟩ := online_welford_step rowStride xs xReg s.pid i t hi hp
      refine ⟨t', he, hp', fun r o => ?_⟩
      rw [stepStmts_assigns_mem _ (onlineWelfordLoopBody_assigns xReg rowStride) _ _ he r o]
      exact hm r o)
  rcases hp with ⟨hM, hS, hpid, hpids, _⟩
  have hstats := welford_eq_two_pass_total xs
  refine ⟨t, ?_, ?_, ?_, hpid, hpids, hm⟩
  · simpa [stepForLoopAux.forLoop_unfold] using he
  · simpa only [hstats.1] using hM
  · simpa only [hstats.2] using hS

/-- The online loop terminates from every launch state, whatever the row
holds, and leaves its two accumulators and the program id in registers. -/
theorem welford_loop_total (N rowStride : Nat) (xReg : RegionName) (s : BlockState) :
    ∃ t m v, stepForLoopAux "i" 0 N (onlineWelfordLoopBody xReg rowStride) (loopInitial s) = some t ∧
      t.regs .real [] "M" = some (Tile.scalar m) ∧
      t.regs .real [] "S" = some (Tile.scalar v) ∧
      t.regs .nat [] "pid" = some (Tile.scalar s.pid) := by
  obtain ⟨t, he, ⟨m, hM⟩, ⟨v, hS⟩, hpid⟩ := forLoop_inv
    (idx := "i") (n := N) (body := onlineWelfordLoopBody xReg rowStride)
    (P := fun _ t => (∃ m, t.regs .real [] "M" = some (Tile.scalar m)) ∧
      (∃ v, t.regs .real [] "S" = some (Tile.scalar v)) ∧
      t.regs .nat [] "pid" = some (Tile.scalar s.pid))
    (s_init := loopInitial s)
    ⟨⟨Ext.fin 0, by simp [loopInitial, BlockState.setReg]⟩,
      ⟨Ext.fin 0, by simp [loopInitial, BlockState.setReg]⟩,
      by simp [loopInitial, BlockState.setReg]⟩
    (fun i t _ hp => by
      obtain ⟨⟨m, hM⟩, ⟨v, hS⟩, hpid⟩ := hp
      simp [onlineWelfordLoopBody, stepStmts, stepStmt, Tile.bop, Tile.natToReal,
        NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
        hM, hS, hpid, BlockState.setReg])
  exact ⟨t, m, v, by simpa [stepForLoopAux.forLoop_unfold] using he, hM, hS, hpid⟩

private theorem projected_erasure (ck : ComputeKernel) (alg : Kernel)
    (h : ck.toAlgorithm? = .ok alg) :
    ck.eraseDType.toAlgorithm? = .ok ck.eraseDType.toAlgKernel := by
  simp only [ComputeKernel.eraseDType, h, ComputeKernel.toAlgorithm?_fromKernelBody,
    ComputeKernel.toAlgKernel_fromKernelBody]

theorem twopass_projection (xReg meanReg varReg : RegionName) (N stride : Nat) :
    (twopassWelfordKernel xReg meanReg varReg N stride).eraseDType.toAlgorithm? =
      Except.ok (twopassMathKernel xReg meanReg varReg N stride).toAlgKernel := by
  exact projected_erasure (twopassWelfordKernel xReg meanReg varReg N stride) _ rfl

theorem online_projection (xReg meanReg varReg : RegionName) (N stride : Nat) :
    (onlineWelfordKernel xReg meanReg varReg N stride).eraseDType.toAlgorithm? =
      Except.ok (onlineMathKernel xReg meanReg varReg N stride).toAlgKernel := by
  exact projected_erasure (onlineWelfordKernel xReg meanReg varReg N stride) _ rfl

/-- Direct mean/variance computation. A power-of-two row is nonempty. -/
theorem twopass_region_run (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (s : BlockState) (xs : Fin N → ℝ)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, exec (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = twoPassMean xs ∧
      t.readMem "var" 0 = Ext.fin (twoPassS xs / N) ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  simp only [twopass_algorithm, online_algorithm]
  have hmod : N % 18446744073709551616 = N :=
    Nat.mod_eq_of_lt (by simpa using hWord)
  have hN0 : (N : ℝ) ≠ 0 := by
    have : 0 < N := Nat.pos_of_ne_zero (fun h => by subst h; exact absurd hBlock (by decide))
    exact_mod_cast this.ne'
  unfold InputRowLoadedAt at hx
  simp only [BlockState.pid_eq] at hx ⊢
  simp [twoPassStatements, twopassMathKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hmod, hBlock, hBlock']
  refine ⟨?_, ?_, ?_⟩
  · simp [hx, twoPassMean, hN0]
    try rfl
  · simp [hx, twoPassS, twoPassMean, pow_two, hN0]
    try rfl
  · intro r o hm hv
    have hm' : ¬ (r = "mean" ∧ o = 0) := by tauto
    have hv' : ¬ (r = "var" ∧ o = 0) := by tauto
    simp [BlockState.writeMem_mem, hm', hv']

/-- What the online program stores for every row length, the empty row
included. The variance cell holds the quotient the kernel computes, the sum
of squares over the count: a real number for a nonempty row, and `0 / 0`,
NaN, for the empty one. The full cell frame is retained. -/
theorem online_region_cells (N stride : Nat) (hWord : N < 2^64) (s : BlockState) (xs : Fin N → ℝ)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, exec (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = Ext.fin (twoPassMean xs) ∧
      t.readMem "var" 0 = Ext.realDiv (Ext.fin (twoPassS xs)) (Ext.fin (N : ℝ)) ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  simp only [online_algorithm]
  have hmod : N % 18446744073709551616 = N :=
    Nat.mod_eq_of_lt (by simpa using hWord)
  obtain ⟨t, he, hM, hS, _, _, hmem⟩ := welford_loop_run N stride "x" s xs hx
  let counted := t.setReg "count" .real [] (Tile.scalar (Ext.fin (N:ℝ)))
  let result := (counted.writeMem "mean" 0 (twoPassMean xs)).writeMem "var" 0
    (Ext.realDiv (Ext.fin (twoPassS xs)) (Ext.fin (N : ℝ)))
  refine ⟨result, ?_, ?_, ?_, ?_⟩
  · simp [onlineStatements, onlineMathKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, Tile.natToReal, hmod, onlineWelfordLoopBody]
    simp only [loopInitial, onlineWelfordLoopBody] at he
    have hz : (0.0 : ℝ) = 0 := by norm_num
    simp only [hz]
    rw [he]
    try simp [NumericDType.div, hM, hS, result, counted, hmod]
  · simp [result, counted, BlockState.writeMem_readMem]
  · simp [result, counted, BlockState.writeMem_readMem]
  · intro r o hm hv
    have hm' : ¬ (r = "mean" ∧ o = 0) := by tauto
    have hv' : ¬ (r = "var" ∧ o = 0) := by tauto
    simp [result, counted, BlockState.writeMem_mem, hm', hv', hmem]

/-- On the empty row the online program stores NaN in the variance cell. -/
theorem online_region_empty_row (stride : Nat) (s : BlockState) (xs : Fin 0 → ℝ) :
    ∃ t, exec (onlineMathKernel "x" "mean" "var" 0 stride).toAlgKernel s = some t ∧
      t.readMem "var" 0 = Ext.nan := by
  obtain ⟨t, he, _, hv, _⟩ := online_region_cells 0 stride (by norm_num) s xs (fun i => i.elim0)
  exact ⟨t, he, by simpa [twoPassS, Ext.realDiv] using hv⟩

/-- The online program's two stores expose the statistics established by the
loop invariant. The full cell frame is retained, not only output readback. -/
theorem online_region_run (N stride : Nat) (hWord : N < 2^64) (hN : 0 < N) (s : BlockState) (xs : Fin N → ℝ)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, exec (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = twoPassMean xs ∧
      t.readMem "var" 0 = Ext.fin (twoPassS xs / N) ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  obtain ⟨t, he, hm, hv, hf⟩ := online_region_cells N stride hWord s xs hx
  refine ⟨t, he, hm, ?_, hf⟩
  rw [hv, Ext.realDiv_fin_fin _ _ (by exact_mod_cast hN.ne')]

section Safety

variable (xReg meanReg varReg : RegionName) (blockSize rowStride : Nat) (s : BlockState)

theorem stepStmt_assign_inv {d : TileDType}
    {sh : TileShape} {nm : RegName} {e : Op d sh} {t t' : BlockState}
    (h : stepStmt  (.assign d sh nm e) t = some t') :
    ∃ v, evalOp  e t = some v ∧ t' = t.setReg nm d sh v := by
  simp only [stepStmt] at h
  cases hv : evalOp  e t with
  | none => rw [hv] at h; exact absurd h (by simp)
  | some v =>
      rw [hv] at h
      replace h : some (t.setReg nm d sh v) = some t' := h
      exact ⟨v, rfl, (Option.some_inj.mp h).symm⟩

theorem stepStmts_cons_inv {st : Stmt}
    {rest : List Stmt} {t t' : BlockState}
    (h : stepStmts  (st :: rest) t = some t') :
    ∃ t1, stepStmt  st t = some t1 ∧ stepStmts  rest t1 = some t' := by
  rw [stepStmts] at h
  cases h1 : stepStmt  st t with
  | none => rw [h1] at h; exact absurd h (by simp)
  | some t1 => rw [h1] at h; exact ⟨t1, rfl, h⟩

theorem stepStmts_nil_inv {t t' : BlockState}
    (h : stepStmts  [] t = some t') : t' = t := by
  rw [stepStmts] at h
  exact (Option.some_inj.mp h).symm

private theorem offs_activeAddressSafe (bounds : RegionBounds) (pid₀ : Nat) (t : BlockState)
    (active : TileIndex [blockSize] → Prop)
    (hread : t.regs .int [blockSize] "offs"
      = some ⟨fun i => ((pid₀ * rowStride + i.1.val : Nat) : Int)⟩)
    (reg : RegionName) (hreg : pid₀ * rowStride + blockSize ≤ bounds reg) :
    memAccessActiveAddressSafe  bounds
      (MemAccess.region reg (Op.accessOffset (Op.ref .int [blockSize] "offs"))) t active := by
  simp only [memAccessActiveAddressSafe]
  intro offsets hoffs i _
  rw [show evalOp  (Op.accessOffset (Op.ref .int [blockSize] "offs")) t
      = some ⟨fun i => pid₀ * rowStride + i.1.val⟩ from by
    simp [evalOp.eq_def, hread]] at hoffs
  obtain rfl := Option.some_inj.mp hoffs
  simp only [Region.cast_self]
  exact lt_of_lt_of_le (Nat.add_lt_add_left i.1.isLt _) hreg

private theorem const0_activeAddressSafe (bounds : RegionBounds) (t : BlockState)
    (active : TileIndex [] → Prop)
    (reg : RegionName) (hreg : 0 < bounds reg) :
    memAccessActiveAddressSafe  bounds
      (MemAccess.region reg (Op.constNat 0)) t active := by
  simp only [memAccessActiveAddressSafe]
  intro offsets hoffs i _
  rw [show evalOp  (Op.constNat 0) t = some (Tile.scalar 0) from by
    simp [evalOp.eq_def]] at hoffs
  obtain rfl := Option.some_inj.mp hoffs
  simp only [Region.cast_self]
  exact hreg

theorem twopass_flattenOk :
    ((twopassMathKernel xReg meanReg varReg blockSize rowStride
      ).toAlgKernel).FlattenOk := by
  simp only [twopass_algorithm, online_algorithm]
  unfold Kernel.FlattenOk
  simp [twoPassStatements, twopassMathKernel, ComputeKernel.toAlgKernel,
    ComputeExpr.toAlgorithm?, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

theorem online_flattenOk :
    ((onlineMathKernel xReg meanReg varReg blockSize rowStride
      ).toAlgKernel).FlattenOk := by
  simp only [twopass_algorithm, online_algorithm]
  unfold Kernel.FlattenOk
  simp [onlineStatements, onlineWelfordLoopBody, onlineMathKernel, ComputeKernel.toAlgKernel,
    ComputeExpr.toAlgorithm?, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
theorem twopass_traceSafe (bounds : RegionBounds)
    (hxb : s.pids 0 * rowStride + blockSize ≤ bounds xReg)
    (hmb : 0 < bounds meanReg) (hvb : 0 < bounds varReg) :
    Kernel.TraceSafe  bounds
      ((twopassMathKernel xReg meanReg varReg blockSize rowStride
        ).toAlgKernel) s := by
  simp only [twopass_algorithm, online_algorithm]
  unfold Kernel.TraceSafe
  simp only [twoPassStatements, onlineStatements]
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s1 hs1
  obtain ⟨v1, hv1, rfl⟩ := stepStmt_assign_inv hs1
  rw [show evalOp  (Op.programId 0) s = some (Tile.scalar (s.pids 0)) from by
    simp [evalOp.eq_def]] at hv1
  obtain rfl := Option.some_inj.mp hv1
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s2 hs2
  obtain ⟨v2, hv2, rfl⟩ := stepStmt_assign_inv hs2
  rw [show evalOp  (Op.intFit (IntType.i32 : IntCheck) (Op.add .int .scalarL
      (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int .nil (Op.castNatToInt (Op.ref .nat [] "pid"))
        (Op.castNatToInt (Op.constNat rowStride))))
      (Op.castNatToInt (Op.arange blockSize)))) (s.setReg "pid" .nat [] (Tile.scalar (s.pids 0)))
      = some ⟨fun i => ((s.pids 0 * rowStride + i.1.val : Nat) : Int)⟩ from by
    simp [evalOp.eq_def, Tile.bop, NumericDType.add, NumericDType.mul,
      Tile.vec, BlockState.setReg]] at hv2
  obtain rfl := Option.some_inj.mp hv2
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, Op.SafeAt]
    exact ⟨by simp, trivial,
      offs_activeAddressSafe blockSize rowStride  bounds (s.pids 0) _ _
        (by simp [BlockState.setReg]) xReg hxb⟩
  intro s3 hs3
  obtain ⟨v3, hv3, rfl⟩ := stepStmt_assign_inv hs3
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro countedState hcount
  obtain ⟨countValue, hcountValue, rfl⟩ := stepStmt_assign_inv hcount
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro s4 hs4
  obtain ⟨v4, hv4, rfl⟩ := stepStmt_assign_inv hs4
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s5 hs5
  obtain ⟨v5, hv5, rfl⟩ := stepStmt_assign_inv hs5
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s6 hs6
  obtain ⟨v6, hv6, rfl⟩ := stepStmt_assign_inv hs6
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro s7 hs7
  obtain ⟨v7, hv7, rfl⟩ := stepStmt_assign_inv hs7
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s8 hs8
  obtain ⟨v8, hv8, rfl⟩ := stepStmt_assign_inv hs8
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, Op.SafeAt]
    exact ⟨trivial, by simp [Op.SafeAt.eq_def], trivial,
      const0_activeAddressSafe  bounds _ _ (Region.cast meanReg)
        (by simpa [Region.cast_self] using hmb)⟩
  intro s9 hs9
  refine Stmt.TraceSafeList.cons_intro ?_ (fun _ _ => .nil_intro)
  simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, Op.SafeAt]
  exact ⟨trivial, by simp [Op.SafeAt.eq_def], trivial,
    const0_activeAddressSafe  bounds _ _ (Region.cast varReg)
      (by simpa [Region.cast_self] using hvb)⟩

private theorem welfordBody_traceSafe (xReg : RegionName)
    (blockSize rowStride : Nat)
    (bounds : RegionBounds) (pid₀ k : Nat)
    (hk : k < blockSize)
    (hxb : pid₀ * rowStride + blockSize ≤ bounds xReg)
    (t : BlockState) (hpid : t.regs .nat [] "pid" = some (Tile.scalar pid₀)) :
    Stmt.TraceSafeList  bounds (onlineWelfordLoopBody xReg rowStride)
      (t.setReg "i" .nat [] (Tile.scalar k)) := by
  unfold onlineWelfordLoopBody
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, Op.SafeAt]
    refine ⟨by simp, trivial, ?_⟩
    simp only [memAccessActiveAddressSafe]
    intro offsets hoffs i _
    rw [show evalOp  (Op.accessOffset (Op.intFit (IntType.i32 : IntCheck) (Op.add .int .nil
        (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int .nil (Op.castNatToInt (Op.ref .nat [] "pid"))
          (Op.castNatToInt (Op.constNat rowStride))))
        (Op.castNatToInt (Op.ref .nat [] "i"))))) (t.setReg "i" .nat [] (Tile.scalar k))
        = some (Tile.scalar (pid₀ * rowStride + k)) from by
      simp [evalOp.eq_def, Tile.bop, NumericDType.add,
        NumericDType.mul, BlockState.setReg, hpid]] at hoffs
    obtain rfl := Option.some_inj.mp hoffs
    simp only [Region.cast_self]
    exact lt_of_lt_of_le (Nat.add_lt_add_left hk _) hxb
  intro t1 ht1
  obtain ⟨w1, hw1, rfl⟩ := stepStmt_assign_inv ht1
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro t2 ht2
  obtain ⟨w2, hw2, rfl⟩ := stepStmt_assign_inv ht2
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro t3 ht3
  obtain ⟨w3, hw3, rfl⟩ := stepStmt_assign_inv ht3
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro t4 ht4
  obtain ⟨w4, hw4, rfl⟩ := stepStmt_assign_inv ht4
  refine Stmt.TraceSafeList.cons_intro
    (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) (fun _ _ => .nil_intro)

theorem welfordBody_pid_preserved (xReg : RegionName) (rowStride : Nat)
    {t t' : BlockState}
    (h : stepStmts  (onlineWelfordLoopBody xReg rowStride) t = some t') :
    t'.regs .nat [] "pid" = t.regs .nat [] "pid" := by
  unfold onlineWelfordLoopBody at h
  obtain ⟨t1, h1, h⟩ := stepStmts_cons_inv h
  obtain ⟨w1, _, rfl⟩ := stepStmt_assign_inv h1
  obtain ⟨t2, h2, h⟩ := stepStmts_cons_inv h
  obtain ⟨w2, _, rfl⟩ := stepStmt_assign_inv h2
  obtain ⟨t3, h3, h⟩ := stepStmts_cons_inv h
  obtain ⟨w3, _, rfl⟩ := stepStmt_assign_inv h3
  obtain ⟨t4, h4, h⟩ := stepStmts_cons_inv h
  obtain ⟨w4, _, rfl⟩ := stepStmt_assign_inv h4
  obtain ⟨t5, h5, h⟩ := stepStmts_cons_inv h
  obtain ⟨w5, _, rfl⟩ := stepStmt_assign_inv h5
  obtain rfl := stepStmts_nil_inv h
  simp [BlockState.setReg]

theorem welfordLoop_traceSafe (xReg : RegionName)
    (blockSize rowStride : Nat)
    (bounds : RegionBounds) (pid₀ : Nat)
    (hxb : pid₀ * rowStride + blockSize ≤ bounds xReg) :
    ∀ (fuel k : Nat) (t : BlockState), blockSize - k ≤ fuel →
      t.regs .nat [] "pid" = some (Tile.scalar pid₀) →
      Stmt.forLoopTraceSafe  bounds "i" k blockSize
        (onlineWelfordLoopBody xReg rowStride) t
  | 0, k, t, hf, hpid => by
      rw [Stmt.forLoopTraceSafe]
      rw [ite_eq_right (by omega)]
      trivial
  | fuel + 1, k, t, hf, hpid => by
      rw [Stmt.forLoopTraceSafe]
      split
      next hlt =>
        refine ⟨welfordBody_traceSafe xReg blockSize rowStride  bounds pid₀ k
          hlt hxb t hpid, ?_⟩
        split
        next s' hs' =>
          refine welfordLoop_traceSafe xReg blockSize rowStride  bounds pid₀
            hxb fuel (k + 1) s' (by omega) ?_
          rw [welfordBody_pid_preserved xReg rowStride hs']
          simp [BlockState.setReg, hpid]
        next => trivial
      next => trivial

set_option maxHeartbeats 1600000 in
theorem online_traceSafe (bounds : RegionBounds)
    (hxb : s.pids 0 * rowStride + blockSize ≤ bounds xReg)
    (hmb : 0 < bounds meanReg) (hvb : 0 < bounds varReg) :
    Kernel.TraceSafe  bounds
      ((onlineMathKernel xReg meanReg varReg blockSize rowStride
        ).toAlgKernel) s := by
  simp only [twopass_algorithm, online_algorithm]
  unfold Kernel.TraceSafe
  simp only [twoPassStatements, onlineStatements]
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s1 hs1
  obtain ⟨v1, hv1, rfl⟩ := stepStmt_assign_inv hs1
  rw [show evalOp  (Op.programId 0) s = some (Tile.scalar (s.pids 0)) from by
    simp [evalOp.eq_def]] at hv1
  obtain rfl := Option.some_inj.mp hv1
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s2 hs2
  obtain ⟨v2, hv2, rfl⟩ := stepStmt_assign_inv hs2
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt]) ?_
  intro s3 hs3
  obtain ⟨v3, hv3, rfl⟩ := stepStmt_assign_inv hs3
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe]
    exact welfordLoop_traceSafe xReg blockSize rowStride  bounds (s.pids 0)
      hxb blockSize 0 _ (by omega) (by simp [BlockState.setReg])
  intro s4 hs4
  refine Stmt.TraceSafeList.cons_intro (by simp [Stmt.TraceSafe, Op.SafeAt.eq_def]) ?_
  intro countedState hcount
  obtain ⟨countValue, hcountValue, rfl⟩ := stepStmt_assign_inv hcount
  refine Stmt.TraceSafeList.cons_intro ?_ ?_
  · simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, Op.SafeAt]
    exact ⟨trivial, by simp [Op.SafeAt.eq_def], trivial,
      const0_activeAddressSafe  bounds _ _ (Region.cast meanReg)
        (by simpa [Region.cast_self] using hmb)⟩
  intro s5 hs5
  refine Stmt.TraceSafeList.cons_intro ?_ (fun _ _ => .nil_intro)
  simp only [Stmt.TraceSafe, MemAccess.SafeAt, MaskOpt.SafeAt, Op.SafeAt]
  exact ⟨trivial, by simp [Op.SafeAt.eq_def], trivial,
    const0_activeAddressSafe  bounds _ _ (Region.cast varReg)
      (by simpa [Region.cast_self] using hvb)⟩

end Safety

end VeriTile.Bench.Examples.WelfordCorrect
