/-
VeriTile.Triton.Float.StructuralIntSteps

The simulation theorem of the integer modes for statements, loops and whole
kernels in the structural execution (`exec_of_strict`), and the transfer of
memory safety between modes (`NoOverflow.traceSafe`).

`NoOverflow M k s` says that kernel `k` runs from `s` with every integer
result in its Triton type. Together with a proof about exact integers it gives
the same run, with the same safe accesses, in every mode.
-/

import VeriTile.Triton.Float.StructuralIntSafety
import VeriTile.Triton.Float.IntSimulation

namespace VeriTile.Triton.FP.Structural
open Safety

variable {α : Type} [Inhabited α]

theorem evalComputeOp_strict_le (M : Algebra α) (md : IntMode) :
    ∀ {dtype : ComputeDType} {shape : TileShape} (e : ComputeOp dtype shape) (s : State α),
      OptionLe (evalComputeOp (M.withInt .strict) e s) (evalComputeOp (M.withInt md) e s)
  | _, _, .alg _ e, s => evalOp_strict_le M md _ e s
  | .fp64, _, .const _, _ => .refl _
  | .fp32, _, .const _, _ => .refl _
  | .int32, _, .const _, _ => .refl _
  | .uint32, _, .const _, _ => .refl _
  | _, _, .full _ e, s => .bind (evalComputeOp_strict_le M md e s) fun _ => .refl _
  | _, _, .load .fp64 .., _ => .refl _
  | _, _, .load .fp32 .., s => .bind (evalOp_strict_le M md _ _ s) fun _ => .refl _
  | _, _, .load .int32 .., s => evalOp_strict_le M md _ _ s
  | _, _, .load .uint32 .., s => evalOp_strict_le M md _ _ s
  | _, _, .bitcast src dst h e, s => by
      have ih := evalComputeOp_strict_le M md e s
      cases src <;> cases dst <;> first
        | exact .refl _
        | exact .bind ih fun _ => .refl _
termination_by _ _ e _ => sizeOf e

theorem evalExpr_strict_le (M : Algebra α) (md : IntMode) :
    ∀ {dtype : TileDType} {shape : TileShape} (e : ComputeExpr dtype shape) (s : State α),
      OptionLe (evalExpr (M.withInt .strict) e s) (evalExpr (M.withInt md) e s)
  | _, _, .alg e, s => evalOp_strict_le M md _ e s
  | _, _, .compute e, s => evalComputeOp_strict_le M md e s
  | _, _, .isFinite _ e, s => .bind (evalExpr_strict_le M md e s) fun _ => .refl _
  | _, _, .fma _ _ _ a b c, s => .bind (.refl _) fun _ => .bind (evalExpr_strict_le M md a s) fun _ =>
      .bind (evalExpr_strict_le M md b s) fun _ => .bind (evalExpr_strict_le M md c s) fun _ => .refl _
  | _, _, .fmaTyped _ _ _ a b c, s => .bind (.refl _) fun _ =>
      .bind (evalExpr_strict_le M md a s) fun _ => .bind (evalExpr_strict_le M md b s) fun _ =>
      .bind (evalExpr_strict_le M md c s) fun _ => .refl _
  | _, _, .opaque _, _ => .refl _
  | _, _, .llrint _, _ => .refl _

theorem store_strict_le (M : Algebra α) (md : IntMode) {dtype : TileDType} {shape : TileShape}
    (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape) (v : Values α dtype shape)
    (s : State α) :
    OptionLe (store (M.withInt .strict) mem mask v s) (store (M.withInt md) mem mask v s) := by
  cases mem <;> cases mask <;> simp only [store, Option.bind_eq_bind, Option.pure_def] <;>
    strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)

theorem atomicLanes_strict_le (M : Algebra α) (md : IntMode) {dtype : TileDType}
    {shape : TileShape} (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape) (s : State α) :
    OptionLe (atomicLanes (M.withInt .strict) mem mask s) (atomicLanes (M.withInt md) mem mask s) := by
  cases mem <;> cases mask <;> simp only [atomicLanes, Option.bind_eq_bind, Option.pure_def] <;>
    strict_le_loop (evalOp_strict_le M md) (evalOffsets_strict_le M md) (evalDeltas_strict_le M md)

private theorem atomicSum_fitNat_strict_eq (c : IntCheck) {n r : Nat}
    (h : c.fitNat .strict n = some r) : r = n := by
  unfold IntCheck.fitNat at h
  cases hs : c.fit .strict (n : Int) with
  | none => rw [hs] at h; cases h
  | some x =>
      rw [hs] at h
      obtain rfl := (c.fit_strict_eq hs).1
      simp at h
      exact h.symm

/-- A sum with a strict value is read as that value in every mode: exactly, or
by a fit that gives it back. -/
theorem atomicFit?_of_strict {w : Option IntCheck} {dtype : TileDType}
    {f : Value α dtype → Option (Value α dtype)}
    (h : atomicFit? (α := α) .strict w dtype = some f) (md : IntMode) :
    (atomicFit? (α := α) md w dtype = none ∧ ∀ v r, f v = some r → r = v) ∨
      ∃ g, atomicFit? (α := α) md w dtype = some g ∧ ∀ v r, f v = some r → g v = some r := by
  cases w with
  | none => cases dtype <;> simp [atomicFit?] at h
  | some c =>
      cases dtype <;> simp only [atomicFit?, Option.some.injEq, reduceCtorEq] at h
      · subst h
        cases md
        · exact Or.inl ⟨rfl, fun v r hv => (IntCheck.fit_strict_eq _ hv).1⟩
        all_goals exact Or.inr ⟨_, rfl, fun v r hv => IntCheck.fit_of_strict _ hv _⟩
      · subst h
        cases md
        · exact Or.inl ⟨rfl, fun v r hv => atomicSum_fitNat_strict_eq _ hv⟩
        all_goals exact Or.inr ⟨_, rfl, fun v r hv => IntCheck.fitNat_of_strict _ hv _⟩

theorem atomicFit?_of_strict_none {w : Option IntCheck} {dtype : TileDType}
    (h : atomicFit? (α := α) .strict w dtype = none) (md : IntMode) :
    atomicFit? (α := α) md w dtype = none := by
  cases md <;> cases w <;> cases dtype <;> first | rfl | (simp [atomicFit?] at h)

theorem atomicAdd_strict_le (M : Algebra α) (md : IntMode) {dtype : TileDType}
    {shape : TileShape} (nd : NumericDType dtype) (mem : MemAccess dtype shape)
    (mask : MaskOpt dtype shape) (v : Values α dtype shape) (s : State α) (w : Option IntCheck) :
    OptionLe (atomicAdd (M.withInt .strict) nd mem mask v s w)
      (atomicAdd (M.withInt md) nd mem mask v s w) := by
  simp only [atomicAdd, Algebra.withInt_int, Option.bind_eq_bind, Option.pure_def]
  refine .bind (.refl _) fun combine => .bind (atomicLanes_strict_le M md mem mask s) fun lanes => ?_
  cases hs : atomicFit? (α := α) .strict w dtype with
  | none => rw [atomicFit?_of_strict_none hs md]; exact .refl _
  | some f =>
      rcases atomicFit?_of_strict hs md with ⟨hm, hf⟩ | ⟨g, hm, hf⟩
      · rw [hm]
        intro r hr
        refine congrArg some (List.foldl_of_foldlM_option _ ?_ _ _ hr)
        intro t i u hu
        cases hl : lanes i with
        | none => simp only [hl] at hu ⊢; exact Option.some.inj hu
        | some p =>
            simp only [hl] at hu ⊢
            obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp hu
            rw [hf _ _ hx]
      · rw [hm]
        refine .foldlM _ (fun t i => ?_) s
        cases lanes i with
        | none => exact .refl _
        | some p => exact .map fun x hx => hf _ _ hx

theorem stepAlg_strict_le (M : Algebra α) (md : IntMode) (st : Stmt) (s : State α) :
    OptionLe (stepAlg (M.withInt .strict) st s) (stepAlg (M.withInt md) st s) := by
  cases st <;> first
    | exact .refl _
    | exact .bind (evalOp_strict_le M md _ _ s) fun _ => .refl _
    | exact .bind (evalOp_strict_le M md _ _ s) fun _ => store_strict_le M md _ _ _ s
    | exact .bind (evalOp_strict_le M md _ _ s) fun _ => atomicAdd_strict_le M md _ _ _ _ s _

/-- A loop guard and its body, both from the strict mode. -/
theorem loopEnds_strict_le (md : IntMode) {β : Type*} {a b : Int} {d : Nat} {x y : Option β}
    (h : OptionLe x y) :
    OptionLe (if IntMode.strict.LoopEnds a b d then x else none)
      (if md.LoopEnds a b d then y else none) := by
  intro v hv
  split at hv
  · rename_i hl
    rw [ite_eq_left (hl.of_strict md)]
    exact h v hv
  · cases hv

mutual

/-- A statement that steps in the strict mode steps to the same state in every
integer mode. -/
theorem step_strict_le (M : Algebra α) (md : IntMode) : ∀ (st : ComputeStmt) (s : State α),
    OptionLe (step (M.withInt .strict) st s) (step (M.withInt md) st s)
  | .alg st, s => by simp only [step]; exact stepAlg_strict_le M md st s
  | .assign _ _ _ e, s => by
      simp only [step]; exact .bind (evalExpr_strict_le M md e s) fun _ => .refl _
  | .store _ _ mem e mask, s => by
      simp only [step]
      exact .bind (evalExpr_strict_le M md e s) fun _ => store_strict_le M md _ _ _ s
  | .atomicAdd _ _ mem e mask _, s => by
      simp only [step]
      exact .bind (evalExpr_strict_le M md e s) fun _ => atomicAdd_strict_le M md _ _ _ _ s _
  | .forLoop idx n body, s => by simp only [step]; exact loop_strict_le M md idx 0 n body s
  | .forRange idx start stop stride body, s => by
      simp only [step, Algebra.withInt_int]
      exact loopEnds_strict_le md (range_strict_le M md idx start stop stride body s)
  | .forRangeDyn idx start stop stride body, s => by
      simp only [step, Algebra.withInt_int, Option.bind_eq_bind]
      exact .bind (evalOp_strict_le M md _ _ s) fun _ => .bind (evalOp_strict_le M md _ _ s) fun _ =>
        .bind (evalOp_strict_le M md _ _ s) fun _ =>
          loopEnds_strict_le md (range_strict_le M md idx _ _ _ body s)
  | .forRangeInt idx start stop stride body, s => by
      simp only [step, Algebra.withInt_int, Option.bind_eq_bind]
      exact .bind (evalOp_strict_le M md _ _ s) fun _ => .bind (evalOp_strict_le M md _ _ s) fun _ =>
        .bind (evalOp_strict_le M md _ _ s) fun _ =>
          loopEnds_strict_le md (rangeInt_strict_le M md idx _ _ _ body s)
  | .whileLoop cond body, s => fun t h => by
      rw [step_whileLoop] at h ⊢
      exact h.imp fun n h => whileAux_strict_le M md cond body n s t h
  | .ifThen cond body, s => by
      simp only [step, Option.bind_eq_bind]
      exact .bind (evalOp_strict_le M md _ _ s) fun _ => .ite (run_strict_le M md body s) (.refl _)
  | .ifThenElse cond yes no, s => by
      simp only [step, Option.bind_eq_bind]
      exact .bind (evalOp_strict_le M md _ _ s) fun _ =>
        .ite (run_strict_le M md yes s) (run_strict_le M md no s)
  | .atomicRMW .., _ => by simp only [step]; exact .refl _
  | .effectMarker name, s => by
      by_cases h : name = "tl.debug_barrier"
      · subst h; simp only [step]; exact .refl _
      · intro v hv; simp [step, h] at hv
termination_by st _ => (sizeOf st, 0)
decreasing_by
  all_goals simp_wf
  all_goals (try omega)
  all_goals (have : 0 < sizeOf idx := by cases idx; simp)
  all_goals omega

theorem run_strict_le (M : Algebra α) (md : IntMode) : ∀ (code : List ComputeStmt) (s : State α),
    OptionLe (run (M.withInt .strict) code s) (run (M.withInt md) code s)
  | [], _ => by simp only [run]; exact .refl _
  | st :: rest, s => by
      simp only [run, Option.bind_eq_bind]
      exact .bind (step_strict_le M md st s) fun t => run_strict_le M md rest t
termination_by code _ => (sizeOf code, 0)
decreasing_by all_goals (simp_wf; omega)

theorem loop_strict_le (M : Algebra α) (md : IntMode) (idx : RegName) (start stop : Nat)
    (body : List ComputeStmt) (s : State α) :
    OptionLe (loop (M.withInt .strict) idx start stop body s)
      (loop (M.withInt md) idx start stop body s) := by
  rw [loop, loop]
  split
  · exact .bind (run_strict_le M md body _) fun t => loop_strict_le M md idx (start + 1) stop body t
  · exact .refl _
termination_by (sizeOf body + 1, stop - start)
decreasing_by all_goals omega

theorem range_strict_le (M : Algebra α) (md : IntMode) (idx : RegName) (cur stop stride : Nat)
    (body : List ComputeStmt) (s : State α) :
    OptionLe (range (M.withInt .strict) idx cur stop stride body s)
      (range (M.withInt md) idx cur stop stride body s) := by
  rw [range, range]
  split
  · exact .refl _
  split
  · exact .bind (run_strict_le M md body _) fun t =>
      range_strict_le M md idx (cur + stride) stop stride body t
  · exact .refl _
termination_by (sizeOf body + 1, stop - cur)
decreasing_by all_goals omega

theorem rangeInt_strict_le (M : Algebra α) (md : IntMode) (idx : RegName) (cur stop : Int)
    (stride : Nat) (body : List ComputeStmt) (s : State α) :
    OptionLe (rangeInt (M.withInt .strict) idx cur stop stride body s)
      (rangeInt (M.withInt md) idx cur stop stride body s) := by
  rw [rangeInt, rangeInt]
  split
  · exact .refl _
  split
  · exact .bind (run_strict_le M md body _) fun t =>
      rangeInt_strict_le M md idx (cur + stride) stop stride body t
  · exact .refl _
termination_by (sizeOf body + 1, (stop - cur).toNat)
decreasing_by all_goals omega

theorem whileAux_strict_le (M : Algebra α) (md : IntMode) (cond : Op .bool [])
    (body : List ComputeStmt) (n : Nat) (s : State α) :
    OptionLe (whileAux (M.withInt .strict) cond body n s) (whileAux (M.withInt md) cond body n s) := by
  match n with
  | 0 => rw [whileAux]; exact .none _
  | n + 1 =>
      rw [whileAux, whileAux]
      refine .bind (evalOp_strict_le M md _ _ s) fun c => ?_
      split
      · exact .bind (run_strict_le M md body _) fun t => whileAux_strict_le M md cond body n t
      · exact .refl _
termination_by (sizeOf body, n)
decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-- **The simulation theorem.** A kernel that runs in the strict mode runs to
the same final state in every integer mode. -/
theorem exec_of_strict (M : Algebra α) (md : IntMode) {k : ComputeKernel} {s t : State α}
    (h : exec (M.withInt .strict) k s = some t) : exec (M.withInt md) k s = some t := by
  unfold exec shapeGuard at h ⊢
  split_ifs at h ⊢
  exact run_strict_le M md k.surfaceBody s t h

/-- The kernel runs from `s` with every integer result in its Triton type. -/
def NoOverflow (M : Algebra α) (k : ComputeKernel) (s : State α) : Prop :=
  (exec (M.withInt .strict) k s).isSome

/-- Without overflow, a run in one mode is the run in every mode. -/
theorem NoOverflow.exec_eq {M : Algebra α} {k : ComputeKernel} {s : State α}
    (h : NoOverflow M k s) (a b : IntMode) :
    exec (M.withInt a) k s = exec (M.withInt b) k s := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  rw [exec_of_strict M a ht, exec_of_strict M b ht]

/-! ### Memory safety in every mode -/

theorem safeCompute_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) :
    ∀ {dtype : ComputeDType} {shape : TileShape} (e : ComputeOp dtype shape) (s : State α)
      (v : Values α dtype.eraseDType shape), evalComputeOp (M.withInt .strict) e s = some v →
      safeCompute (M.withInt m) bounds s e → safeCompute (M.withInt n) bounds s e
  | _, _, .alg _ e, s, v, hv, hs => safeOp_mode M m n _ bounds e s v hv hs
  | .fp64, _, .const _, _, _, hv, _ => nomatch hv
  | .fp32, _, .const _, _, _, _, _ => trivial
  | .int32, _, .const _, _, _, _, _ => trivial
  | .uint32, _, .const _, _, _, _, _ => trivial
  | _, _, .full _ e, s, _, hv, hs => by
      obtain ⟨w, hw, -⟩ := Option.bind_eq_some_iff.mp hv
      exact safeCompute_mode M m n bounds e s w hw hs
  | _, _, .load .fp64 .., _, _, hv, _ => nomatch hv
  | _, _, .load .fp32 .., s, _, hv, hs => by
      obtain ⟨w, hw, -⟩ := Option.bind_eq_some_iff.mp hv
      exact safeOp_mode M m n _ bounds _ s w hw hs
  | _, _, .load .int32 .., s, v, hv, hs => safeOp_mode M m n _ bounds _ s v hv hs
  | _, _, .load .uint32 .., s, v, hv, hs => safeOp_mode M m n _ bounds _ s v hv hs
  | _, _, .bitcast src dst h e, s, v, hv, hs => by
      have ih := safeCompute_mode M m n bounds e s
      cases src <;> cases dst <;> first
        | (obtain ⟨w, hw, -⟩ := Option.bind_eq_some_iff.mp hv
           exact ih w hw hs)
        | (simp [evalComputeOp] at hv; done)
termination_by _ _ e _ _ _ _ => sizeOf e

theorem safeExpr_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) :
    ∀ {dtype : TileDType} {shape : TileShape} (e : ComputeExpr dtype shape) (s : State α)
      (v : Values α dtype shape), evalExpr (M.withInt .strict) e s = some v →
      safeExpr (M.withInt m) bounds s e → safeExpr (M.withInt n) bounds s e
  | _, _, .alg e, s, v, hv, hs => safeOp_mode M m n _ bounds e s v hv hs
  | _, _, .compute e, s, v, hv, hs => safeCompute_mode M m n bounds e s v hv hs
  | _, _, .isFinite _ e, s, _, hv, hs => by
      obtain ⟨w, hw, -⟩ := Option.bind_eq_some_iff.mp hv
      exact safeExpr_mode M m n bounds e s w hw hs
  | _, _, .fma _ _ _ a b c, s, _, hv, hs => by
      obtain ⟨_, -, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨x, hx, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨y, hy, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨z, hz, -⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨safeExpr_mode M m n bounds a s x hx hs.1, safeExpr_mode M m n bounds b s y hy hs.2.1,
        safeExpr_mode M m n bounds c s z hz hs.2.2⟩
  | _, _, .fmaTyped _ _ _ a b c, s, _, hv, hs => by
      obtain ⟨_, -, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨x, hx, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨y, hy, hv⟩ := Option.bind_eq_some_iff.mp hv
      obtain ⟨z, hz, -⟩ := Option.bind_eq_some_iff.mp hv
      exact ⟨safeExpr_mode M m n bounds a s x hx hs.1, safeExpr_mode M m n bounds b s y hy hs.2.1,
        safeExpr_mode M m n bounds c s z hz hs.2.2⟩
  | _, _, .opaque _, _, _, hv, _ => nomatch hv
  | _, _, .llrint _, _, _, hv, _ => nomatch hv

/-- The address and mask of a write have strict values. -/
def AccessDefined (M : Algebra α) {dtype : TileDType} {shape : TileShape}
    (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape) (s : State α) : Prop :=
  (match mem with
    | .region _ off => ∃ v, evalOp (M.withInt .strict) none off s = some v
    | .ptr e => ∃ v, evalOp (M.withInt .strict) none e s = some v
    | .blockPtr e _ => ∃ v, evalOp (M.withInt .strict) none e s = some v) ∧
  match mask with
    | .none => True
    | .mask c | .maskOther c _ => ∃ v, evalOp (M.withInt .strict) none c s = some v

theorem store_accessDefined (M : Algebra α) {dtype : TileDType} {shape : TileShape}
    (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape) (v : Values α dtype shape)
    (s t : State α) (h : store (M.withInt .strict) mem mask v s = some t) :
    AccessDefined M mem mask s := by
  cases mem <;> cases mask <;>
    simp only [store, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h <;>
    casesm* _ ∧ _, ∃ _, _ <;>
    exact ⟨⟨_, by assumption⟩, by first | trivial | exact ⟨_, by assumption⟩⟩

theorem atomicAdd_accessDefined (M : Algebra α) {dtype : TileDType} {shape : TileShape}
    (nd : NumericDType dtype) (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape)
    (v : Values α dtype shape) (s t : State α) (w : Option IntCheck)
    (h : atomicAdd (M.withInt .strict) nd mem mask v s w = some t) : AccessDefined M mem mask s := by
  simp only [atomicAdd, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, -, lanes, h, -⟩ := h
  cases mem <;> cases mask <;>
    simp only [atomicLanes, Option.bind_eq_bind, Option.bind_eq_some_iff,
      Option.map_eq_some_iff] at h <;>
    casesm* _ ∧ _, ∃ _, _ <;>
    exact ⟨⟨_, by assumption⟩, by first | trivial | exact ⟨_, by assumption⟩⟩

theorem addressSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (mask : MaskOpt dtype shape) (s : State α) (h : AccessDefined M mem mask s)
    (hs : addressSafe (M.withInt m) none bounds s mem (maskActive (M.withInt m) none s mask)) :
    addressSafe (M.withInt n) none bounds s mem (maskActive (M.withInt n) none s mask) := by
  obtain ⟨ha, hm⟩ := h
  cases mem <;> cases mask <;> simp only at ha hm <;> obtain ⟨_, ha⟩ := ha <;>
    simp only [addressSafe, maskActive, evalOp_agree M m n _ _ _ _ ha] at hs ⊢ <;>
    first
      | exact hs
      | (obtain ⟨_, hm⟩ := hm
         simp only [evalOp_agree M m n _ _ _ _ hm] at hs ⊢
         exact hs)

theorem safeAddress_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (mask : MaskOpt dtype shape) (s : State α) (h : AccessDefined M mem mask s)
    (hs : safeAddress (M.withInt m) none bounds s mem) : safeAddress (M.withInt n) none bounds s mem := by
  obtain ⟨ha, -⟩ := h
  cases mem <;> obtain ⟨v, ha⟩ := ha <;> exact safeOp_mode M m n _ bounds _ s v ha hs

theorem safeMask_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (mask : MaskOpt dtype shape) (s : State α) (h : AccessDefined M mem mask s)
    (hs : safeMask (M.withInt m) none bounds s mask) : safeMask (M.withInt n) none bounds s mask := by
  obtain ⟨-, hm⟩ := h
  cases mask with
  | none => trivial
  | mask c => obtain ⟨v, hm⟩ := hm; exact safeOp_mode M m n _ bounds _ s v hm hs
  | maskOther c o => obtain ⟨v, hm⟩ := hm; exact safeOp_mode M m n _ bounds _ s v hm hs

theorem safeAlg_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) (st : Stmt)
    (s t : State α) (h : stepAlg (M.withInt .strict) st s = some t)
    (hs : safeAlg (M.withInt m) bounds st s) : safeAlg (M.withInt n) bounds st s := by
  cases st <;> try exact absurd hs id
  case assign =>
    obtain ⟨v, hv, -⟩ := Option.bind_eq_some_iff.mp h
    exact safeOp_mode M m n _ bounds _ s v hv hs
  case store =>
    obtain ⟨v, hv, h⟩ := Option.bind_eq_some_iff.mp h
    have d := store_accessDefined M _ _ _ s t h
    exact ⟨safeAddress_mode M m n bounds _ _ s d hs.1, safeOp_mode M m n _ bounds _ s v hv hs.2.1,
      safeMask_mode M m n bounds _ _ s d hs.2.2.1, addressSafe_mode M m n bounds _ _ s d hs.2.2.2⟩
  case atomicAdd =>
    obtain ⟨v, hv, h⟩ := Option.bind_eq_some_iff.mp h
    have d := atomicAdd_accessDefined M _ _ _ _ s t _ h
    exact ⟨safeAddress_mode M m n bounds _ _ s d hs.1, safeOp_mode M m n _ bounds _ s v hv hs.2.1,
      safeMask_mode M m n bounds _ _ s d hs.2.2.1, addressSafe_mode M m n bounds _ _ s d hs.2.2.2⟩

private theorem of_loopEnds {β : Type*} {c : Prop} [Decidable c] {x : Option β} {t : β}
    (h : (if c then x else none) = some t) : x = some t := by
  split at h
  · exact h
  · cases h

mutual

/-- A statement with a strict step has the same safe accesses in every integer
mode. -/
theorem stepSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) :
    ∀ (st : ComputeStmt) (s t : State α), step (M.withInt .strict) st s = some t →
      stepSafe (M.withInt m) bounds st s → stepSafe (M.withInt n) bounds st s
  | .alg st, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      exact safeAlg_mode M m n bounds st s t h hs
  | .assign _ _ _ e, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨v, hv, -⟩ := Option.bind_eq_some_iff.mp h
      exact safeExpr_mode M m n bounds e s v hv hs
  | .store _ _ mem e mask, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨v, hv, h⟩ := Option.bind_eq_some_iff.mp h
      have d := store_accessDefined M _ _ _ s t h
      exact ⟨safeAddress_mode M m n bounds _ _ s d hs.1, safeExpr_mode M m n bounds _ s v hv hs.2.1,
        safeMask_mode M m n bounds _ _ s d hs.2.2.1, addressSafe_mode M m n bounds _ _ s d hs.2.2.2⟩
  | .atomicAdd _ _ mem e mask _, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨v, hv, h⟩ := Option.bind_eq_some_iff.mp h
      have d := atomicAdd_accessDefined M _ _ _ _ s t _ h
      exact ⟨safeAddress_mode M m n bounds _ _ s d hs.1, safeExpr_mode M m n bounds _ s v hv hs.2.1,
        safeMask_mode M m n bounds _ _ s d hs.2.2.1, addressSafe_mode M m n bounds _ _ s d hs.2.2.2⟩
  | .forLoop idx k body, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      exact loopSafe_mode M m n bounds idx 0 k body s t h hs
  | .forRange idx start stop stride body, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      exact rangeSafe_mode M m n bounds idx start stop stride body s t (of_loopEnds h) hs
  | .forRangeDyn idx start stop stride body, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨sa, sb, sd, hs⟩ := hs
      refine ⟨safeOp_mode M m n _ bounds _ s a ha sa, safeOp_mode M m n _ bounds _ s b hb sb,
        safeOp_mode M m n _ bounds _ s d hd sd, ?_⟩
      rw [evalOp_strict_le M m _ _ s a ha, evalOp_strict_le M m _ _ s b hb,
        evalOp_strict_le M m _ _ s d hd] at hs
      rw [evalOp_strict_le M n _ _ s a ha, evalOp_strict_le M n _ _ s b hb,
        evalOp_strict_le M n _ _ s d hd]
      exact rangeSafe_mode M m n bounds idx _ _ _ body s t (of_loopEnds h) hs
  | .forRangeInt idx start stop stride body, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨sa, sb, sd, hs⟩ := hs
      refine ⟨safeOp_mode M m n _ bounds _ s a ha sa, safeOp_mode M m n _ bounds _ s b hb sb,
        safeOp_mode M m n _ bounds _ s d hd sd, ?_⟩
      rw [evalOp_strict_le M m _ _ s a ha, evalOp_strict_le M m _ _ s b hb,
        evalOp_strict_le M m _ _ s d hd] at hs
      rw [evalOp_strict_le M n _ _ s a ha, evalOp_strict_le M n _ _ s b hb,
        evalOp_strict_le M n _ _ s d hd]
      exact rangeIntSafe_mode M m n bounds idx _ _ _ body s t (of_loopEnds h) hs
  | .whileLoop cond body, s, t, h, hs => by
      rw [step_whileLoop] at h
      obtain ⟨k, h⟩ := h
      simp only [stepSafe] at hs ⊢
      exact fun j => whileSafe_mode M m n bounds cond body k j s t h (hs j)
  | .ifThen cond body, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨sc, hs⟩ := hs
      refine ⟨safeOp_mode M m n _ bounds _ s c hc sc, ?_⟩
      rw [evalOp_strict_le M m _ _ s c hc] at hs
      rw [evalOp_strict_le M n _ _ s c hc]
      by_cases hb : c PUnit.unit = Bool.true
      · simp only [hb, ite_true] at h hs ⊢
        exact traceSafeList_mode M m n bounds body s t h hs
      · simp [hb]
  | .ifThenElse cond yes no, s, t, h, hs => by
      simp only [step] at h; simp only [stepSafe] at hs ⊢
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨sc, hs⟩ := hs
      refine ⟨safeOp_mode M m n _ bounds _ s c hc sc, ?_⟩
      rw [evalOp_strict_le M m _ _ s c hc] at hs
      rw [evalOp_strict_le M n _ _ s c hc]
      by_cases hb : c PUnit.unit = Bool.true
      · simp only [hb, ite_true] at h hs ⊢
        exact traceSafeList_mode M m n bounds yes s t h hs
      · simp only [hb] at h hs ⊢
        exact traceSafeList_mode M m n bounds no s t h hs
  | .atomicRMW .., _, _, h, _ => by simp [step] at h
  | .effectMarker name, s, t, h, _ => by
      by_cases hn : name = "tl.debug_barrier"
      · subst hn; simp only [stepSafe]
      · simp [step, hn] at h
termination_by st _ _ _ _ => (sizeOf st, 0)
decreasing_by
  all_goals simp_wf
  all_goals (try omega)
  all_goals (have : 0 < sizeOf idx := by cases idx; simp)
  all_goals omega

theorem traceSafeList_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) :
    ∀ (code : List ComputeStmt) (s t : State α), run (M.withInt .strict) code s = some t →
      traceSafeList (M.withInt m) bounds code s → traceSafeList (M.withInt n) bounds code s
  | [], _, _, _, _ => by simp only [traceSafeList]
  | st :: rest, s, t, h, hs => by
      simp only [run] at h
      obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
      simp only [traceSafeList, step_strict_le M m st s u hu] at hs
      simp only [traceSafeList, step_strict_le M n st s u hu]
      exact ⟨stepSafe_mode M m n bounds st s u hu hs.1,
        traceSafeList_mode M m n bounds rest u t h hs.2⟩
termination_by code _ _ _ _ => (sizeOf code, 0)
decreasing_by all_goals (simp_wf; omega)

theorem loopSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) (idx : RegName)
    (start stop : Nat) (body : List ComputeStmt) (s t : State α)
    (h : loop (M.withInt .strict) idx start stop body s = some t)
    (hs : loopSafe (M.withInt m) bounds idx start stop body s) :
    loopSafe (M.withInt n) bounds idx start stop body s := by
  rw [loop] at h; rw [loopSafe] at hs ⊢
  by_cases hc : start < stop
  · rw [ite_eq_left hc] at h hs ⊢
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    rw [run_strict_le M m body _ u hu] at hs
    rw [run_strict_le M n body _ u hu]
    exact ⟨traceSafeList_mode M m n bounds body _ u hu hs.1,
      loopSafe_mode M m n bounds idx (start + 1) stop body u t h hs.2⟩
  · rw [ite_eq_right hc]; trivial
termination_by (sizeOf body + 1, stop - start)
decreasing_by all_goals omega

theorem rangeSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat) (idx : RegName)
    (cur stop stride : Nat) (body : List ComputeStmt) (s t : State α)
    (h : range (M.withInt .strict) idx cur stop stride body s = some t)
    (hs : rangeSafe (M.withInt m) bounds idx cur stop stride body s) :
    rangeSafe (M.withInt n) bounds idx cur stop stride body s := by
  rw [range] at h; rw [rangeSafe] at hs ⊢
  by_cases h0 : cur < stop ∧ stride = 0
  · rw [ite_eq_left h0]; trivial
  rw [ite_eq_right h0] at h hs ⊢
  by_cases hc : cur < stop
  · rw [ite_eq_left hc] at h hs ⊢
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    rw [run_strict_le M m body _ u hu] at hs
    rw [run_strict_le M n body _ u hu]
    exact ⟨traceSafeList_mode M m n bounds body _ u hu hs.1,
      rangeSafe_mode M m n bounds idx (cur + stride) stop stride body u t h hs.2⟩
  · rw [ite_eq_right hc]; trivial
termination_by (sizeOf body + 1, stop - cur)
decreasing_by all_goals omega

theorem rangeIntSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat)
    (idx : RegName) (cur stop : Int) (stride : Nat) (body : List ComputeStmt) (s t : State α)
    (h : rangeInt (M.withInt .strict) idx cur stop stride body s = some t)
    (hs : rangeIntSafe (M.withInt m) bounds idx cur stop stride body s) :
    rangeIntSafe (M.withInt n) bounds idx cur stop stride body s := by
  rw [rangeInt] at h; rw [rangeIntSafe] at hs ⊢
  by_cases h0 : cur < stop ∧ stride = 0
  · rw [ite_eq_left h0]; trivial
  rw [ite_eq_right h0] at h hs ⊢
  by_cases hc : cur < stop
  · rw [ite_eq_left hc] at h hs ⊢
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    rw [run_strict_le M m body _ u hu] at hs
    rw [run_strict_le M n body _ u hu]
    exact ⟨traceSafeList_mode M m n bounds body _ u hu hs.1,
      rangeIntSafe_mode M m n bounds idx (cur + stride) stop stride body u t h hs.2⟩
  · rw [ite_eq_right hc]; trivial
termination_by (sizeOf body + 1, (stop - cur).toNat)
decreasing_by all_goals omega

theorem whileSafe_mode (M : Algebra α) (m n : IntMode) (bounds : RegionName → Nat)
    (cond : Op .bool []) (body : List ComputeStmt) (k j : Nat) (s t : State α)
    (h : whileAux (M.withInt .strict) cond body k s = some t)
    (hs : whileSafe (M.withInt m) bounds cond body j s) :
    whileSafe (M.withInt n) bounds cond body j s := by
  match k, j with
  | 0, _ => simp [whileAux] at h
  | k + 1, 0 => rw [whileSafe]; trivial
  | k + 1, j + 1 =>
      rw [whileAux] at h; rw [whileSafe] at hs ⊢
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨sc, hs⟩ := hs
      refine ⟨safeOp_mode M m n _ bounds _ s c hc sc, ?_⟩
      rw [evalOp_strict_le M m _ _ s c hc] at hs
      rw [evalOp_strict_le M n _ _ s c hc]
      by_cases hb : c PUnit.unit = Bool.true
      · simp only [hb, ite_true] at h hs ⊢
        obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
        rw [run_strict_le M m body _ u hu] at hs
        rw [run_strict_le M n body _ u hu]
        exact ⟨traceSafeList_mode M m n bounds body _ u hu hs.1,
          whileSafe_mode M m n bounds cond body k j u t h hs.2⟩
      · simp [hb]
termination_by (sizeOf body, k)
decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-- Without overflow, a kernel that is safe in one mode is safe in every
mode. -/
theorem NoOverflow.traceSafe {M : Algebra α} {k : ComputeKernel} {s : State α}
    (h : NoOverflow M k s) (m n : IntMode) {bounds : RegionName → Nat}
    (hs : TraceSafe (M.withInt m) bounds k s) : TraceSafe (M.withInt n) bounds k s := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  unfold exec shapeGuard at ht
  split_ifs at ht
  exact traceSafeList_mode M m n bounds k.surfaceBody s t ht hs

end VeriTile.Triton.FP.Structural
