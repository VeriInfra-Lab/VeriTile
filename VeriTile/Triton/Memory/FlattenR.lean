/-
VeriTile.Triton.Memory.FlattenR

Rounding-model (`execR`) version of the flat-memory bridge in
`VeriTile.Triton.Memory.Flatten`.

The bridge theorems there are stated for the exact stepper `exec`. This file
proves the isomorphic statements for the rounding-model-parametric stepper
`execR R` (#447): running the *translated* kernel under `execR R` on the
*flattened* state is the flattening of the source `execR R` run.

Everything syntactic is reused verbatim from `Flatten` (`FlatAlloc`,
`trCarrier`/`trTile`, `flattenState`, `flattenOp`/`flattenStmt`/
`flattenKernel`, `FlattenOk`, the decode/read/write lemmas). The rounding
model only ever acts on the four float channels (`R.cast` at `Op.castFloat`,
`R.storeValue` inside `writeMemTypedR`), and the value translation
`trCarrier` is the identity on every float channel — so `R` commutes with the
translation by congruence: both sides apply the *same* `R.cast`/`R.storeValue`
to equal real values.

Safety contracts mirror bridge v1.2's per-execution (trace-level) story with
`evalOpR R`/`stepStmtR R` in place of `evalOp`/`stepStmt`:

- `Op.SafeAtR R` mirrors `Op.SafeAt` (single-state active-address bounds).
  Its `ptrSub` clause additionally carries the per-state no-underflow side
  condition on the `R`-evaluated pointers/offsets — under `R`, offset
  expressions can round differently than under the exact evaluator, so the
  `∀`-state `evalOp`-based clause inside `Op.FlattenOk` does not cover the
  `R`-run; the per-execution home for it is the safety predicate.
- `MaskOpt.ActiveR R` / `MemAccess.ActiveAddressSafeR R` mirror
  `MaskOpt.Active` / `MemAccess.ActiveAddressSafe` (the redundant embedded
  `Op.MemorySafe` conjunct of the exact `.ptr`/`.blockPtr` forms is dropped —
  the bridge proofs never used it).
- `Stmt.TraceSafeR R` / `Stmt.TraceSafeListR R` / `Kernel.TraceSafeR R`
  thread safety along the actual `stepStmtR R` execution.

The syntactic fragment is `FlattenOkR`: `FlattenOk` with the `∀`-state
no-underflow `ptrSub` conjunct dropped — the `R` bridge discharges underflow
from the per-trace `Op.SafeAtR` clause instead, which is what admits
reverse-pointer-decrement loop kernels. `FlattenOk` still implies it
(`Kernel.FlattenOk.toR`), and `execR_flatten` keeps the exact-fragment
statement as a corollary of `execR_flattenR`. Pointer-dtype element
loads/reshape stay excluded; `atomicRMW`'s clause is the exact-side one
verbatim (it delegates to the exact semantics).
-/

import VeriTile.Triton.Memory.Flatten
import VeriTile.Triton.Float.StepR

namespace VeriTile.Triton

/-! ## Address-shift evaluation under `R` -/

/-- `R`-version of `evalOp_shiftAdd`: evaluating the translated offset
(`base + off`, as built by `flattenAccess`) under `evalOpR R` shifts every
lane of the source offsets by `b` (the shift is pure `Nat` arithmetic; `R`
never fires). -/
theorem evalOpR_shiftAdd (R : MachineModel) {sh : TileShape} (b : Nat)
    (off : Op .nat sh) (s : BlockState) :
    evalOpR R (.add .nat (FlatAlloc.shiftBroadcast sh) (.constNat b) off) s
      = (evalOpR R off s).map fun t => ⟨fun i => b + t.data i⟩ := by
  cases hoff : evalOpR R off s with
  | none => cases sh <;> simp [evalOpR, hoff, FlatAlloc.shiftBroadcast]
  | some t =>
      cases sh with
      | nil =>
          simp [evalOpR, hoff, FlatAlloc.shiftBroadcast, Tile.bop,
            NumericDType.nat_add]
          rfl
      | cons n r =>
          simp [evalOpR, hoff, FlatAlloc.shiftBroadcast, Tile.bop,
            NumericDType.nat_add]

/-! ## Per-execution safety under `R` (mirrors bridge v1.2)

The `evalOpR R`-side mirrors of `MaskOpt.Active`,
`MemAccess.ActiveAddressSafe` and `Op.SafeAt` from
`VeriTile.Triton.Memory.Bounds` / `Flatten`. -/

namespace MaskOpt

/-- Lanes active for a memory operation under a mask in state `s`, with the
mask evaluated by `evalOpR R` (mirror of `MaskOpt.Active`). -/
def ActiveR (R : MachineModel) (s : BlockState) :
    (mask : MaskOpt dtype shape) → TileIndex shape → Prop
  | .none => fun _ => True
  | .mask m => fun i =>
      ∃ masks, evalOpR R m s = some masks ∧ masks.data i = true
  | .maskOther m _ => fun i =>
      ∃ masks, evalOpR R m s = some masks ∧ masks.data i = true

end MaskOpt

/-- Active `R`-evaluated addresses of a memory access form are in bounds
(mirror of `memAccessActiveAddressSafe`; the redundant `Op.MemorySafe`
conjunct of the `.ptr`/`.blockPtr` forms is dropped — the bridge never
uses it). -/
def memAccessActiveAddressSafeR {dtype : TileDType} (R : MachineModel)
    (bounds : RegionBounds) (mem : MemAccess dtype shape) (s : BlockState)
    (active : TileIndex shape → Prop) : Prop :=
  match mem with
  | .region region off =>
      ∀ offsets, evalOpR R off s = some offsets →
        ∀ i : TileIndex shape, active i →
          offsets.data i < bounds (Region.cast region)
  | .ptr ptr =>
      ∀ ptrs, evalOpR R ptr s = some ptrs →
        ∀ i : TileIndex shape,
          active i → 0 ≤ (ptrs.data i).2 ∧ (ptrs.data i).2.toNat < bounds (ptrs.data i).1
  | .blockPtr ptr boundaryCheck =>
      ∀ ptrs, evalOpR R ptr s = some ptrs →
        ∀ i : TileIndex shape,
          active i →
          let bp := ptrs.data i
          let idx := TileShape.indexToList shape i
          bp.inBounds idx boundaryCheck = true →
            0 ≤ bp.address idx ∧ (bp.address idx).toNat < bounds bp.region

/-- Namespace-facing wrapper for `R`-active address bounds. -/
abbrev MemAccess.ActiveAddressSafeR {dtype : TileDType} (R : MachineModel)
    (bounds : RegionBounds) (mem : MemAccess dtype shape) (s : BlockState)
    (active : TileIndex shape → Prop) : Prop :=
  memAccessActiveAddressSafeR R bounds mem s active

set_option maxHeartbeats 1600000 in
/-- `evalOpR R` mirror of `Op.SafeAt`: every load's active lanes are in
bounds **in the given state**, with masks/addresses evaluated under `R`, and
no conversion or shift has a poison lane.
The `ptrSub` clause additionally carries the per-state no-underflow side
condition (see the module docstring). -/
def Op.SafeAtR (R : MachineModel) (bounds : RegionBounds) (s : BlockState) : Op dtype shape → Prop
  | .const _ => True
  | .constFloat _ _ => True
  | .constNat _ => True
  | .constInt _ => True
  | .constBool _ => True
  | .negInf => True
  | .programId _ => True
  | .numPrograms _ => True
  | .ref _ _ _ => True
  | .arange _ => True
  | .philox4x32 _ _ _ seed c0 c1 c2 c3 =>
      seed.SafeAtR R bounds s ∧ c0.SafeAtR R bounds s ∧ c1.SafeAtR R bounds s ∧ c2.SafeAtR R bounds s ∧ c3.SafeAtR R bounds s
  | .uniform32 word => word.SafeAtR R bounds s
  | .rand _ seed offsets => seed.SafeAtR R bounds s ∧ offsets.SafeAtR R bounds s
  | .randTensor _ seed offsets => seed.SafeAtR R bounds s ∧ offsets.SafeAtR R bounds s
  | .broadcast e _ => e.SafeAtR R bounds s
  | .full _ e => e.SafeAtR R bounds s
  | .withPrecision _ _ e => e.SafeAtR R bounds s
  | .castFloat _ _ e => e.SafeAtR R bounds s
  | .castFloatTowardZero _ _ e => e.SafeAtR R bounds s
  | .castNatToInt e => e.SafeAtR R bounds s
  | .negFloat _ e => e.SafeAtR R bounds s
  | .absFloat _ e => e.SafeAtR R bounds s
  | .floatToInt _ src width e => e.SafeAtR R bounds s ∧
      ∀ v, evalOpR R e s = some v → ∀ i, ((src.toExt (v.data i)).truncSigned width).isSome
  | .floatToNat _ src width e => e.SafeAtR R bounds s ∧
      ∀ v, evalOpR R e s = some v → ∀ i, ((src.toExt (v.data i)).truncUnsigned width).isSome
  | .castIntToNat e => e.SafeAtR R bounds s
  | .castRealToInt8 e => e.SafeAtR R bounds s ∧
      ∀ v, evalOpR R e s = some v → ∀ i, ((v.data i : Ext).truncSigned 8).isSome
  | .decodeFloat8E5 _ e => e.SafeAtR R bounds s
  | .add _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .sub _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .mul _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .div _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .divRN _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .floorDiv _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .mod _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .bitAnd _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .bitOr _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .bitXor _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .shiftLeft _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .shiftIn t _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s ∧
      ∀ v, evalOpR R b s = some v → ∀ i, (0 : Int) ≤ v.data i ∧ (v.data i : Int) < t.width
  | .shiftRight _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .exp a => a.SafeAtR R bounds s
  | .libdeviceExp a => a.SafeAtR R bounds s
  | .libdeviceLog a => a.SafeAtR R bounds s
  | .libdeviceExpm1 a => a.SafeAtR R bounds s
  | .libdeviceTanh a => a.SafeAtR R bounds s
  | .libdeviceLog1p a => a.SafeAtR R bounds s
  | .exp2 a => a.SafeAtR R bounds s
  | .log a => a.SafeAtR R bounds s
  | .log2 a => a.SafeAtR R bounds s
  | .sigmoid a => a.SafeAtR R bounds s
  | .sqrt a => a.SafeAtR R bounds s
  | .sqrtRN a => a.SafeAtR R bounds s
  | .rsqrt a => a.SafeAtR R bounds s
  | .libdeviceRsqrt a => a.SafeAtR R bounds s
  | .tanh a => a.SafeAtR R bounds s
  | .sin a => a.SafeAtR R bounds s
  | .cos a => a.SafeAtR R bounds s
  | .tan a => a.SafeAtR R bounds s
  | .atan a => a.SafeAtR R bounds s
  | .cosh a => a.SafeAtR R bounds s
  | .sinh a => a.SafeAtR R bounds s
  | .erf a => a.SafeAtR R bounds s
  | .minPosInf a => a.SafeAtR R bounds s
  | .lt _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .le _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .eq _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .gt _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .ge _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .ne _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .boolAnd _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .boolOr _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .boolNot a => a.SafeAtR R bounds s
  | .max2 _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .maximumFloat _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .minimumFloat _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .pow _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .libdevicePowi _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .where c a b => c.SafeAtR R bounds s ∧ a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .ite c a b =>
      -- Only the branch taken is evaluated, so only its accesses happen.
      c.SafeAtR R bounds s ∧ ∀ vc, evalOpR R c s = some vc →
        if vc.data PUnit.unit then a.SafeAtR R bounds s else b.SafeAtR R bounds s
  | .natRequire c a => c.SafeAtR R bounds s ∧ a.SafeAtR R bounds s
  | .intRequire c a => c.SafeAtR R bounds s ∧ a.SafeAtR R bounds s
  | .natFit _ a | .intFit _ a => a.SafeAtR R bounds s
  | .reduceMin _ _ a => a.SafeAtR R bounds s
  | .reduceMax _ _ a => a.SafeAtR R bounds s
  | .reduceMaxNat _ _ a => a.SafeAtR R bounds s
  | .reduceMaxInt _ _ a => a.SafeAtR R bounds s
  | .reduceSumInt _ _ a => a.SafeAtR R bounds s
  | .reduceSum _ _ a => a.SafeAtR R bounds s
  | .reduceSumBool _ _ a => a.SafeAtR R bounds s
  | .reduceBitNat _ _ _ a => a.SafeAtR R bounds s
  | .reduceSumTyped _ _ _ a => a.SafeAtR R bounds s
  | .reduceMaxTyped _ _ _ a => a.SafeAtR R bounds s
  | .scan _ _ _ a => a.SafeAtR R bounds s
  | .scanInt _ _ _ a => a.SafeAtR R bounds s
  | .argMax _ a => a.SafeAtR R bounds s
  | .argMaxInt _ a => a.SafeAtR R bounds s
  | .argMaxTyped _ _ a _ => a.SafeAtR R bounds s
  | .indexedMaxValue _ _ a => a.SafeAtR R bounds s
  | .argMin _ a => a.SafeAtR R bounds s
  | .sort _ a => a.SafeAtR R bounds s
  | .bitonicMerge _ _ a => a.SafeAtR R bounds s
  | .sortInt _ a => a.SafeAtR R bounds s
  | .bitonicMergeInt _ _ a => a.SafeAtR R bounds s
  | .dot a b _ => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .dotAcc _ _ _ a b acc _ => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s ∧ acc.SafeAtR R bounds s
  | .dotTyped _ _ _ a b _ => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .dotInt a b _ => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .transpose a => a.SafeAtR R bounds s
  | .reshape _ a => a.SafeAtR R bounds s
  | .remap _ _ a => a.SafeAtR R bounds s
  | .join a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .gather _ _ a b => a.SafeAtR R bounds s ∧ b.SafeAtR R bounds s
  | .split _ a => a.SafeAtR R bounds s
  | .expandDim _ a => a.SafeAtR R bounds s
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.SafeAtR R bounds s ∧ off.SafeAtR R bounds s
  | .ptrAddInt _ ptr off => ptr.SafeAtR R bounds s ∧ off.SafeAtR R bounds s
  | .ptrSub bc ptr off => ptr.SafeAtR R bounds s ∧ off.SafeAtR R bounds s ∧
      -- Per-state no-underflow on the *R-evaluated* pointers/offsets: the
      -- `evalOp`-based `∀`-state clause of `Op.FlattenOk` does not cover the
      -- `R`-run (offset expressions may round differently under `R`).
      ∀ ptrs offs, evalOpR R ptr s = some ptrs → evalOpR R off s = some offs →
        ∀ i, offs.data (bc.rightIndex i) ≤ (ptrs.data (bc.leftIndex i)).2
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.SafeAtR R bounds s
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.SafeAtR R bounds s ∧ ∀ off ∈ offsets, off.SafeAtR R bounds s
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.SafeAtR R bounds s ∧ (∀ stride ∈ strides,stride.SafeAtR R bounds s) ∧
        ∀ off ∈ offsets,off.SafeAtR R bounds s
  | .makeBlockPtrDynShape _ base shape _ strides offsets =>
      base.SafeAtR R bounds s ∧ (∀ extent ∈ shape,extent.SafeAtR R bounds s) ∧
        (∀ stride ∈ strides,stride.SafeAtR R bounds s) ∧
        ∀ off ∈ offsets,off.SafeAtR R bounds s
  | .advanceBlockPtr ptr _ => ptr.SafeAtR R bounds s
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.SafeAtR R bounds s ∧ ∀ delta ∈ deltas, delta.SafeAtR R bounds s
  | .load _ mem mask padding =>
      (match mem with
        | .region _ off => off.SafeAtR R bounds s
        | .ptr ptr => ptr.SafeAtR R bounds s
        | .blockPtr ptr _ => ptr.SafeAtR R bounds s) ∧
      (match mask with
        | .none => True
        | .mask m => m.SafeAtR R bounds s
        | .maskOther m other => m.SafeAtR R bounds s ∧ other.SafeAtR R bounds s) ∧
      mem.ActiveAddressSafeR R bounds s (mask.ActiveR R s)
  | .natToReal a => a.SafeAtR R bounds s
  | .intToReal a => a.SafeAtR R bounds s

/-- `mapM`-level commutation for dynamic block-pointer offset lists: if every
member op evaluates identically after translation, so does the scalar-offset
`mapM`. -/
private theorem mapM_data_flattenR {dtype : TileDType} (R : MachineModel) (A : FlatAlloc) (s' s : BlockState) :
    ∀ (l : List (Op dtype [])),
      (∀ off ∈ l, evalOpR R (A.flattenOp off) s' = evalOpR R off s) →
      (l.map A.flattenOp).mapM (fun off => do
          let v ← evalOpR R off s'
          some (v.data PUnit.unit))
        = l.mapM (fun off => do
            let v ← evalOpR R off s
            some (v.data PUnit.unit))
  | [], _ => rfl
  | o :: rest, h => by
      simp only [List.map_cons, List.mapM_cons]
      rw [h o (List.mem_cons_self ..)]
      cases evalOpR R o s with
      | none => rfl
      | some v =>
          rw [mapM_data_flattenR R A s' s rest
            (fun off hoff => h off (List.mem_cons_of_mem _ hoff))]

/-- The signed lanes of the translated offset are those of the source offset,
shifted by `b`. -/
theorem FlatAlloc.signedLanesR_shiftAdd (A : FlatAlloc) (R : MachineModel) {sh : TileShape} (b : Nat)
    (off : Op .nat sh) (s : BlockState) (offsets : Tile .nat sh)
    (h : ∀ z, off.signedOffset? = some z →
      evalOpR R (A.flattenOp z.op) (A.flattenState s) = evalOpR R z.op s) :
    (Op.add .nat (FlatAlloc.shiftBroadcast sh) (.constNat b) (A.flattenOp off) :
        Op .nat sh).signedLanesR R (A.flattenState s) ⟨fun i => b + offsets.data i⟩
      = (off.signedLanesR R s offsets).map fun lanes i => (b : Int) + lanes i := by
  have hz := A.signedOffset?_flattenOp off
  cases hs : off.signedOffset? with
  | none =>
      simp only [hs] at hz
      simp [Op.signedLanesR, Op.signedOffset?, hs, hz]
  | some z =>
      simp only [hs] at hz
      obtain ⟨small, hz⟩ := hz
      have he := h z hs
      cases hv : evalOpR R z.op s with
      | none => simp [Op.signedLanesR, Op.signedOffset?, hs, hz, he, hv]
      | some v =>
          simp [Op.signedLanesR, Op.signedOffset?, hs, hz, he, hv,
            FlatAlloc.shiftBroadcast_rightIndex, add_assoc]

/-- Safety of an offset holds of the integer inside it. -/
theorem Op.signedOffset?_safeAtR {d : TileDType} {sh : TileShape} {off : Op d sh}
    {z : SignedOffset sh (sizeOf off)} {R : MachineModel} {bounds : RegionBounds} {s : BlockState} (hz : off.signedOffset? = some z)
    (h : off.SafeAtR R bounds s) : z.op.SafeAtR R bounds s :=
  Op.signedOffset?_induct (P := fun e => e.SafeAtR R bounds s)
    (fun _ _ h => by simp only [Op.SafeAtR] at h; exact h.2)
    (fun _ h => by simpa only [Op.SafeAtR] using h)
    (fun _ _ _ h => by simp only [Op.SafeAtR] at h; exact h.2) off z hz h

set_option maxHeartbeats 3200000 in
/-- **Op-level bridge under `R`**: on the `FlattenOkR` fragment, evaluating
the translated op with `evalOpR R` in the flattened state returns the
translated value. The in-bounds obligations come from the per-execution
`Op.SafeAtR R` contract at the allocation's extents; `hcov` turns "active
address below extent" into membership in the allocation's region list
(regions outside it have extent `0`, so no active access can touch them). -/
theorem FlatAlloc.evalOpR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState),
      e.SafeAtR R A.extent s → e.FlattenOkR → A.UndefShared s →
      evalOpR R (A.flattenOp e) (A.flattenState s)
        = (evalOpR R e s).map A.trTile
  | _, _, .const c, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .constFloat fd c, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]
      rw [A.trTileFun_data fd.toTileDType_ne_ptr fd.toTileDType_ne_blockPtr]; rfl
  | _, _, .constNat n, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .constInt n, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .constBool b, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .negInf, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .programId ax, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .numPrograms ax, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .ref d sh n, s, _, _, _ => by
      simp only [flattenOp, evalOpR]; rfl
  | _, _, .arange n, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R seed s hms.1 hok.1 hu,
        evalOpR_flatten A hd hcov R c0 s hms.2.1 hok.2.1 hu,
        evalOpR_flatten A hd hcov R c1 s hms.2.2.1 hok.2.2.1 hu,
        evalOpR_flatten A hd hcov R c2 s hms.2.2.2.1 hok.2.2.2.1 hu,
        evalOpR_flatten A hd hcov R c3 s hms.2.2.2.2 hok.2.2.2.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .uniform32 word, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R word s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .rand cfg seed offsets, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R seed s hms.1 hok.1 hu,
        evalOpR_flatten A hd hcov R offsets s hms.2 hok.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .randTensor cfg seed offsets, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R seed s hms.1 hok.1 hu,
        evalOpR_flatten A hd hcov R offsets s hms.2 hok.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .broadcast e sh, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R e s hms hok hu]
      cases evalOpR R e s <;> rfl
  | _, _, .full sh e, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R e s hms hok hu]
      cases evalOpR R e s <;> rfl
  | _, _, .withPrecision _ _ a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simpa only [flattenOp, evalOpR] using evalOpR_flatten A hd hcov R a s hms hok hu
  | _, _, .negFloat dtype a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr, Option.map_id, id_eq]
  | _, _, .absFloat dtype a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr, Option.map_id, id_eq]
  | _, _, .floatToInt _ src _ a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, A.flattenState_toSignedInt, evalOpR_flatten A hd hcov R a s hms.1 hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .floatToNat _ src _ a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, A.flattenState_toUnsignedInt, evalOpR_flatten A hd hcov R a s hms.1 hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .castFloat src dst a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .castFloatTowardZero src dst a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .add nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .sub nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .mul nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .div nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .floorDiv nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .mod nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .lt nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .le nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .eq nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .gt nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .ge nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .ne nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitAnd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitOr bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitXor bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftLeft bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftIn t left bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb, _⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR, A.flattenState_shiftLane,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftRight bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolAnd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolOr bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .max2 bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .maximumFloat dtype bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .minimumFloat dtype bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .pow bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .divRN bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdevicePowi bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .dot a b _, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .dotTyped left right out a b _, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data left.toTileDType_ne_ptr left.toTileDType_ne_blockPtr,
        A.trTileFun_data right.toTileDType_ne_ptr right.toTileDType_ne_blockPtr,
        A.trTileFun_data out.toTileDType_ne_ptr out.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .dotAcc left right out a b acc _, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb, hmc⟩ := hms
      obtain ⟨hka, hkb, hkc⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        evalOpR_flatten A hd hcov R acc s hmc hkc hu,
        A.trTileFun_data left.toTileDType_ne_ptr left.toTileDType_ne_blockPtr,
        A.trTileFun_data right.toTileDType_ne_ptr right.toTileDType_ne_blockPtr,
        A.trTileFun_data out.toTileDType_ne_ptr out.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .dotInt a b _, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .exp a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceExp a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceLog a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceExpm1 a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceTanh a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceLog1p a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .exp2 a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .log a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .log2 a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sigmoid a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sqrtRN a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .rsqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceRsqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .tanh a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sin a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .cos a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .tan a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .atan a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .cosh a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sinh a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .erf a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .minPosInf a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolNot a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .natToReal a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .intToReal a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castNatToInt a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castIntToNat a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castRealToInt8 a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms.1 hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .decodeFloat8E5 dst a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .sort ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitonicMerge descending ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sortInt ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitonicMergeInt descending ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .scan op ax dir a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .scanInt op ax dir a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMax ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMaxInt ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMaxTyped dtype ax a _, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMin ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMin ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMax ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMaxNat ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMaxInt ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumInt ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSum ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumBool ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceBitNat bitOp ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumTyped dtype ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .reduceMaxTyped dtype ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .indexedMaxValue dtype ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .where c a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmc, hma, hmb⟩ := hms
      obtain ⟨hkc, hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R c s hmc hkc hu,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOpR R c s <;> cases evalOpR R a s <;> cases evalOpR R b s <;>
        simp [A.trTile_select]
  | _, _, .ite c a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmc, hmt⟩ := hms
      obtain ⟨hkc, hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R c s hmc hkc hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide), Option.map_id, id_eq]
      cases hvc : evalOpR R c s with
      | none => rfl
      | some vc =>
          have ht := hmt vc hvc
          simp only [Option.bind_eq_bind, Option.bind_some]
          split_ifs at ht ⊢
          · exact evalOpR_flatten A hd hcov R a s ht hka hu
          · exact evalOpR_flatten A hd hcov R b s ht hkb hu
  | _, _, .natRequire c a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmc, hma⟩ := hms
      obtain ⟨hkc, hka⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R c s hmc hkc hu,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .intRequire c a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmc, hma⟩ := hms
      obtain ⟨hkc, hka⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R c s hmc hkc hu,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .intFit t a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .natFit t a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .transpose a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu]
      cases evalOpR R a s <;> simp [A.trTile_transpose]
  | _, _, .reshape outSh a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨⟨h1, h2⟩, hka⟩ := hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hka hu,
        A.trTileFun_data h1 h2, Option.map_id, id_eq]
  | _, _, .remap outSh f a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu]
      cases evalOpR R a s <;> rfl
  | _, _, .join a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu]
      cases evalOpR R a s <;> cases evalOpR R b s <;> simp [A.trTile_join]
  | _, _, .gather outSh f a b, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨⟨h1, h2⟩, hka, hkb⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R a s hma hka hu,
        evalOpR_flatten A hd hcov R b s hmb hkb hu,
        A.trTileFun_data h1 h2, A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .split side a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu]
      cases evalOpR R a s <;> rfl
  | _, _, .expandDim ax a, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R a s hms hok hu]
      cases evalOpR R a s <;> rfl
  | _, _, .ptrBase r, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]
      exact congrArg some (Tile.ext fun i => by
        show ((Region.cast A.flat : RegionName), (0 : Int) + ((A.base (Region.cast r) : Nat) : Int))
            = (A.flat, ((A.base (Region.cast r) : Nat) : Int) + 0)
        simp)
  | _, _, .ptrAdd bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmp, hmo⟩ := hms
      obtain ⟨hkp, hko⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R p s hmp hkp hu,
        evalOpR_flatten A hd hcov R o s hmo hko hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOpR R p s <;> cases evalOpR R o s <;> simp [A.trTile_ptrAdd]
  | _, _, .ptrAddInt bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmp, hmo⟩ := hms
      obtain ⟨hkp, hko⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R p s hmp hkp hu,
        evalOpR_flatten A hd hcov R o s hmo hko hu,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOpR R p s <;> cases evalOpR R o s <;> simp [A.trTile_ptrAddInt]
  | _, _, .ptrSub bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hkp, hko⟩ := hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R p s hms.1 hkp hu,
        evalOpR_flatten A hd hcov R o s hms.2.1 hko hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
      cases evalOpR R p s <;> cases evalOpR R o s <;> simp [A.trTile_ptrSub]
  | _, _, .makeBlockPtr r bo ps bs strides offs, s, _, _, _ => by
      simp only [flattenOp, evalOpR, Option.map_some]; rfl
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R bo s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
      cases hbo : evalOpR R bo s with
      | none => rfl
      | some b =>
          simp [Tile.bop, NumericDType.nat_add, FlatAlloc.trTile,
            FlatAlloc.trCarrier, FlatAlloc.addr]
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hkb, hkoffs⟩ := hok
      obtain ⟨hmb, hmoffs⟩ := hms
      have hmem : ∀ off ∈ offs,
          evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s :=
        fun off hoff => by
          rw [evalOpR_flatten A hd hcov R off s (hmoffs off hoff)
              (hkoffs off hoff) hu,
            A.trTileFun_data (d := .nat) (by decide) (by decide),
            Option.map_id, id_eq]
      have hattach : (offs.attach.map fun o => A.flattenOp o.1)
          = offs.map A.flattenOp := by
        simp
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R bo s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
      cases hbo : evalOpR R bo s with
      | none => rfl
      | some b =>
          rw [show (offs.attach.map fun o => A.flattenOp o.1)
              = offs.map A.flattenOp from hattach,
            mapM_data_flattenR R A (A.flattenState s) s offs hmem]
          cases hoffl : offs.mapM (fun off => do
              let v ← evalOpR R off s
              some (v.data PUnit.unit)) with
          | none => rfl
          | some offlist =>
              simp [Tile.bop, NumericDType.nat_add, FlatAlloc.trTile,
                FlatAlloc.trCarrier, FlatAlloc.addr]
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs,s,hms,hok,hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hkb,hkstrides,hkoffs⟩ := hok
      obtain ⟨hmb,hmstrides,hmoffs⟩ := hms
      have hstrides : ∀ stride ∈ strides,
          evalOpR R (A.flattenOp stride) (A.flattenState s)=evalOpR R stride s :=
        fun stride member => by
          rw [evalOpR_flatten A hd hcov R stride s (hmstrides stride member) (hkstrides stride member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hoffsets : ∀ off ∈ offs,
          evalOpR R (A.flattenOp off) (A.flattenState s)=evalOpR R off s :=
        fun off member => by
          rw [evalOpR_flatten A hd hcov R off s (hmoffs off member) (hkoffs off member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hattachS : (strides.attach.map fun value => A.flattenOp value.1)=strides.map A.flattenOp := by simp
      have hattachO : (offs.attach.map fun value => A.flattenOp value.1)=offs.map A.flattenOp := by simp
      simp only [flattenOp,evalOpR,
        evalOpR_flatten A hd hcov R bo s hmb hkb hu,
        A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      cases hbase : evalOpR R bo s with
      | none => rfl
      | some base =>
          rw [hattachS,mapM_data_flattenR R A (A.flattenState s) s strides hstrides]
          cases hstride : strides.mapM (fun stride => do
              let value ← evalOpR R stride s
              some (value.data PUnit.unit)) with
          | none => rfl
          | some strideValues =>
              rw [hattachO,mapM_data_flattenR R A (A.flattenState s) s offs hoffsets]
              cases hoffset : offs.mapM (fun off => do
                  let value ← evalOpR R off s
                  some (value.data PUnit.unit)) with
              | none => rfl
              | some offsetValues =>
                  simp [Tile.bop,NumericDType.add,FlatAlloc.trTile,FlatAlloc.trCarrier,FlatAlloc.addr]
  | _, _, .makeBlockPtrDynShape r bo ps bs strides offs,s,hms,hok,hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hkb,hkshape,hkstrides,hkoffs⟩ := hok
      obtain ⟨hmb,hmshape,hmstrides,hmoffs⟩ := hms
      have hshape : ∀ extent ∈ ps,
          evalOpR R (A.flattenOp extent) (A.flattenState s)=evalOpR R extent s :=
        fun extent member => by
          rw [evalOpR_flatten A hd hcov R extent s (hmshape extent member) (hkshape extent member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hstrides : ∀ stride ∈ strides,
          evalOpR R (A.flattenOp stride) (A.flattenState s)=evalOpR R stride s :=
        fun stride member => by
          rw [evalOpR_flatten A hd hcov R stride s (hmstrides stride member) (hkstrides stride member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hoffsets : ∀ off ∈ offs,
          evalOpR R (A.flattenOp off) (A.flattenState s)=evalOpR R off s :=
        fun off member => by
          rw [evalOpR_flatten A hd hcov R off s (hmoffs off member) (hkoffs off member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hattachE : (ps.attach.map fun value => A.flattenOp value.1)=ps.map A.flattenOp := by simp
      have hattachS : (strides.attach.map fun value => A.flattenOp value.1)=strides.map A.flattenOp := by simp
      have hattachO : (offs.attach.map fun value => A.flattenOp value.1)=offs.map A.flattenOp := by simp
      simp only [flattenOp,evalOpR,
        evalOpR_flatten A hd hcov R bo s hmb hkb hu,
        A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      cases hbase : evalOpR R bo s with
      | none => rfl
      | some base =>
          rw [hattachE,mapM_data_flattenR R A (A.flattenState s) s ps hshape]
          cases hextent : ps.mapM (fun extent => do
              let value ← evalOpR R extent s
              some (value.data PUnit.unit)) with
          | none => rfl
          | some extentValues =>
              rw [hattachS,mapM_data_flattenR R A (A.flattenState s) s strides hstrides]
              cases hstride : strides.mapM (fun stride => do
                  let value ← evalOpR R stride s
                  some (value.data PUnit.unit)) with
              | none => rfl
              | some strideValues =>
                  rw [hattachO,mapM_data_flattenR R A (A.flattenState s) s offs hoffsets]
                  cases hoffset : offs.mapM (fun off => do
                      let value ← evalOpR R off s
                      some (value.data PUnit.unit)) with
                  | none => rfl
                  | some offsetValues =>
                      simp [Tile.bop,NumericDType.add,FlatAlloc.trTile,FlatAlloc.trCarrier,FlatAlloc.addr]
  | _, _, .advanceBlockPtr p ds, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      simp only [flattenOp, evalOpR, evalOpR_flatten A hd hcov R p s hms hok hu]
      cases evalOpR R p s <;>
        simp [FlatAlloc.trTile, FlatAlloc.trCarrier_advance]
  | _, _, .advanceBlockPtrDyn p ds, s, hms, hok, hu => by
      simp only [Op.SafeAtR] at hms
      simp only [Op.FlattenOkR] at hok
      obtain ⟨hmp, hmd⟩ := hms
      obtain ⟨hkp, hkd⟩ := hok
      have hmem : ∀ d ∈ ds,
          evalOpR R (A.flattenOp d) (A.flattenState s) = evalOpR R d s :=
        fun d hd' => by
          rw [evalOpR_flatten A hd hcov R d s (hmd d hd') (hkd d hd') hu,
            A.trTileFun_data (d := .int) (by decide) (by decide),
            Option.map_id, id_eq]
      simp only [flattenOp, evalOpR,
        evalOpR_flatten A hd hcov R p s hmp hkp hu]
      cases hp : evalOpR R p s with
      | none => rfl
      | some ptrs =>
          rw [mapM_data_flattenR R A (A.flattenState s) s ds hmem]
          cases ds.mapM (fun d => do
              let v ← evalOpR R d s
              some (v.data PUnit.unit)) <;>
            simp [FlatAlloc.trTile, FlatAlloc.trCarrier_advance]
  | _, _, .load d mem mask padding, s, hms, hok, hu => by
      rw [FlatAlloc.flattenOp_load (padding := padding)]
      cases mem with
      | region r off =>
          cases mask with
          | none =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHoff : evalOpR R (A.flattenOp off) (A.flattenState s)
                  = evalOpR R off s := by
                rw [evalOpR_flatten A hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hoffs : evalOpR R off s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    evalOpR_shiftAdd, IHoff, hoffs]
              | some offs =>
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOpR, evalOpR_shiftAdd, IHoff, hoffs, Option.map_some]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                  have hbound : offs.data i < A.extent (Region.cast r) :=
                    haddr offs hoffs i trivial
                  have hreg : (Region.cast r : RegionName) ∈ A.regions := by
                    by_contra hnr
                    rw [hcov _ hnr] at hbound
                    exact absurd hbound (Nat.not_lt_zero _)
                  rw [show A.base (Region.cast r) + offs.data i
                      = A.addr (Region.cast r) (offs.data i) from rfl]
                  rw [A.flattenState_readMemValue hd s hreg hbound d hdt,
                    A.trCarrier_data hdt.1 hdt.2]
          | mask m =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHoff : evalOpR R (A.flattenOp off) (A.flattenState s)
                  = evalOpR R off s := by
                rw [evalOpR_flatten A hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHz : ∀ z, off.signedOffset? = some z →
                  evalOpR R (A.flattenOp z.op) (A.flattenState s) = evalOpR R z.op s := by
                intro z hz
                have := z.small
                rw [evalOpR_flatten A hd hcov R z.op s
                    (Op.signedOffset?_safeAtR hz hmsmem) (Op.signedOffset?_flattenOkR hz hokmem) hu,
                  A.trTileFun_data (d := .int) (by decide) (by decide),
                  Option.map_id, id_eq]
              simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
              rw [evalOpR_load_region_mask, evalOpR_load_region_mask, evalOpR_shiftAdd, IHoff, IHm]
              cases hoffs : evalOpR R off s with
              | none => rfl
              | some offs =>
                  simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some]
                  rw [A.signedLanesR_shiftAdd R _ off s offs IHz]
                  cases hlanes : off.signedLanesR R s offs with
                  | none => rfl
                  | some lanes =>
                  cases hm : evalOpR R m s with
                  | none => rfl
                  | some ms =>
                      simp only [Option.map_some, Option.bind_some]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                      by_cases hact : ms.data i = true
                      · have hbound : offs.data i < A.extent (Region.cast r) :=
                          haddr offs hoffs i ⟨ms, hm, hact⟩
                        have hreg : (Region.cast r : RegionName) ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hbound
                          exact absurd hbound (Nat.not_lt_zero _)
                        simp only [hact, ite_true]
                        rw [show A.base (Region.cast r) + offs.data i
                            = A.addr (Region.cast r) (offs.data i) from rfl]
                        rw [A.flattenState_readMemValue hd s hreg hbound d hdt,
                          A.trCarrier_data hdt.1 hdt.2]
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, ite_false]
                        exact A.flattenState_unspecifiedValue hu hdt (Region.cast r) rfl
          | maskOther m other =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHoff : evalOpR R (A.flattenOp off) (A.flattenState s)
                  = evalOpR R off s := by
                rw [evalOpR_flatten A hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOpR R (A.flattenOp other) (A.flattenState s)
                  = evalOpR R other s := by
                rw [evalOpR_flatten A hd hcov R other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hoffs : evalOpR R off s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    evalOpR_shiftAdd, IHoff, hoffs]
              | some offs =>
                  cases hm : evalOpR R m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, evalOpR_shiftAdd, IHoff, hoffs, IHm, hm]
                  | some ms =>
                      cases ho : evalOpR R other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOpR, evalOpR_shiftAdd, IHoff, hoffs, IHm, hm,
                            IHo, ho]
                      | some os =>
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOpR, evalOpR_shiftAdd,
                            IHoff, hoffs, IHm, hm, IHo, ho, Option.map_some]
                          refine congrArg some (Tile.ext fun i => ?_)
                          simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                          by_cases hact : ms.data i = true
                          · have hbound : offs.data i
                                < A.extent (Region.cast r) :=
                              haddr offs hoffs i ⟨ms, hm, hact⟩
                            have hreg : (Region.cast r : RegionName)
                                ∈ A.regions := by
                              by_contra hnr
                              rw [hcov _ hnr] at hbound
                              exact absurd hbound (Nat.not_lt_zero _)
                            simp only [hact, ite_true]
                            rw [show A.base (Region.cast r) + offs.data i
                                = A.addr (Region.cast r) (offs.data i) from rfl]
                            rw [A.flattenState_readMemValue hd s hreg hbound
                                d hdt,
                              A.trCarrier_data hdt.1 hdt.2]
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, ite_false]
                            rw [A.trCarrier_data hdt.1 hdt.2]
      | ptr p =>
          cases mask with
          | none =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOpR, IHp, hps, Option.map_some]
                  have hv : ps.ptrLanesValid (fun _ => true) = true :=
                    (Tile.ptrLanesValid_iff _ _).2 fun i _ => (haddr ps hps i trivial).1
                  simp only [Option.bind_eq_bind, Option.bind_some, hv,
                    A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                  have hbound : (ps.data i).2.toNat < A.extent (ps.data i).1 :=
                    (haddr ps hps i trivial).2
                  have hreg : (ps.data i).1 ∈ A.regions := by
                    by_contra hnr
                    rw [hcov _ hnr] at hbound
                    exact absurd hbound (Nat.not_lt_zero _)
                  show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                      ((A.trTile ps).data i).2.toNat
                    = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                  rw [A.trTile_ptr_region,
                    A.trTile_ptr_toNat ps i (haddr ps hps i trivial).1,
                    A.flattenState_readMemValue hd s hreg hbound d hdt,
                    A.trCarrier_data hdt.1 hdt.2]
          | mask m =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOpR R m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm]
                  | some ms =>
                      simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm, Option.map_some]
                      have hv : ps.ptrLanesValid (fun i => ms.data i) = true :=
                        (Tile.ptrLanesValid_iff _ _).2 fun i hi =>
                          (haddr ps hps i ⟨ms, hm, hi⟩).1
                      simp only [Option.bind_eq_bind, Option.bind_some, hv,
                        A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                      by_cases hact : ms.data i = true
                      · have hbound : (ps.data i).2.toNat < A.extent (ps.data i).1 :=
                          (haddr ps hps i ⟨ms, hm, hact⟩).2
                        have hreg : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hbound
                          exact absurd hbound (Nat.not_lt_zero _)
                        simp only [hact, ite_true]
                        show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                            ((A.trTile ps).data i).2.toNat
                          = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                        rw [A.trTile_ptr_region,
                          A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hact⟩).1,
                          A.flattenState_readMemValue hd s hreg hbound d hdt,
                          A.trCarrier_data hdt.1 hdt.2]
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, ite_false]
                        exact A.flattenState_unspecifiedValue hu hdt (ps.data i).1 rfl
          | maskOther m other =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOpR R (A.flattenOp other) (A.flattenState s)
                  = evalOpR R other s := by
                rw [evalOpR_flatten A hd hcov R other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOpR R m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOpR R other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOpR, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOpR, IHp, hps, IHm, hm,
                            IHo, ho, Option.map_some]
                          have hv : ps.ptrLanesValid (fun i => ms.data i) = true :=
                            (Tile.ptrLanesValid_iff _ _).2 fun i hi =>
                              (haddr ps hps i ⟨ms, hm, hi⟩).1
                          simp only [Option.bind_eq_bind, Option.bind_some, hv,
                            A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                          refine congrArg some (Tile.ext fun i => ?_)
                          simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                          by_cases hact : ms.data i = true
                          · have hbound : (ps.data i).2.toNat
                                < A.extent (ps.data i).1 :=
                              (haddr ps hps i ⟨ms, hm, hact⟩).2
                            have hreg : (ps.data i).1 ∈ A.regions := by
                              by_contra hnr
                              rw [hcov _ hnr] at hbound
                              exact absurd hbound (Nat.not_lt_zero _)
                            simp only [hact, ite_true]
                            show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                                ((A.trTile ps).data i).2.toNat
                              = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                            rw [A.trTile_ptr_region,
                              A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hact⟩).1,
                              A.flattenState_readMemValue hd s hreg hbound
                                d hdt,
                              A.trCarrier_data hdt.1 hdt.2]
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, ite_false]
                            rw [A.trCarrier_data hdt.1 hdt.2]
      | blockPtr p bc =>
          cases mask with
          | none =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  have hv : ps.blockLanesValid bc (fun _ => true) = true :=
                    (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i trivial hb).1
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOpR, IHp, hps, Option.map_some, hv,
                    A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                  simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                  by_cases hib : (ps.data i).inBounds
                      (TileShape.indexToList _ i) bc = true
                  · have hbound := haddr ps hps i trivial hib
                    have hreg : (ps.data i).region ∈ A.regions := by
                      by_contra hnr
                      have hb2 := hbound.2
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    simp only [hib, ite_true]
                    rw [A.trCarrier_blockPtr_address_toNat _ _ hbound.1]
                    rw [A.flattenState_readMemValue hd s hreg hbound.2 d hdt,
                      A.trCarrier_data hdt.1 hdt.2]
                  · simp only [Bool.not_eq_true] at hib
                    simp only [hib, Bool.false_eq_true, ite_false]
                    exact A.flattenState_paddingValue hu hdt padding _
                      (A.trCarrier_blockPtr_address _ _)
          | mask m =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOpR R m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm]
                  | some ms =>
                      have hv : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                        (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                      simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm, Option.map_some, hv,
                        A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                      simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                      by_cases hact : ms.data i = true
                      · simp only [hact, ite_true]
                        by_cases hib : (ps.data i).inBounds
                            (TileShape.indexToList _ i) bc = true
                        · have hbound := haddr ps hps i ⟨ms, hm, hact⟩ hib
                          have hreg : (ps.data i).region ∈ A.regions := by
                            by_contra hnr
                            have hb2 := hbound.2
                            rw [hcov _ hnr] at hb2
                            exact absurd hb2 (Nat.not_lt_zero _)
                          simp only [hib, ite_true]
                          rw [A.trCarrier_blockPtr_address_toNat _ _ hbound.1]
                          rw [A.flattenState_readMemValue hd s hreg hbound.2 d hdt,
                            A.trCarrier_data hdt.1 hdt.2]
                        · simp only [Bool.not_eq_true] at hib
                          simp only [hib, Bool.false_eq_true, ite_false]
                          exact A.flattenState_paddingValue hu hdt padding _
                            (A.trCarrier_blockPtr_address _ _)
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, ite_false]
                        split_ifs with hb
                        · erw [ite_eq_left hb]
                          exact A.flattenState_unspecifiedValue hu hdt _
                            (A.trCarrier_blockPtr_address _ _)
                        · erw [ite_eq_right hb]
                          exact A.flattenState_paddingValue hu hdt padding _
                            (A.trCarrier_blockPtr_address _ _)
          | maskOther m other =>
              simp only [Op.SafeAtR] at hms
              simp only [Op.FlattenOkR] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafeR,
                memAccessActiveAddressSafeR] at haddr
              have IHp := evalOpR_flatten A hd hcov R p s hmsmem hokmem hu
              have IHm : evalOpR R (A.flattenOp m) (A.flattenState s)
                  = evalOpR R m s := by
                rw [evalOpR_flatten A hd hcov R m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOpR R (A.flattenOp other) (A.flattenState s)
                  = evalOpR R other s := by
                rw [evalOpR_flatten A hd hcov R other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hps : evalOpR R p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOpR,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOpR R m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOpR, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOpR R other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOpR, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          have hv : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                            (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOpR, IHp, hps, IHm, hm,
                            IHo, ho, Option.map_some, hv,
                            A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                          refine congrArg some (Tile.ext fun i => ?_)
                          simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                          simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                          by_cases hact : ms.data i = true
                          · simp only [hact, ite_true]
                            by_cases hib : (ps.data i).inBounds
                                (TileShape.indexToList _ i) bc = true
                            · have hbound := haddr ps hps i ⟨ms, hm, hact⟩ hib
                              have hreg : (ps.data i).region ∈ A.regions := by
                                by_contra hnr
                                have hb2 := hbound.2
                                rw [hcov _ hnr] at hb2
                                exact absurd hb2 (Nat.not_lt_zero _)
                              simp only [hib, ite_true]
                              rw [A.trCarrier_blockPtr_address_toNat _ _ hbound.1]
                              rw [A.flattenState_readMemValue hd s hreg hbound.2
                                  d hdt,
                                A.trCarrier_data hdt.1 hdt.2]
                            · simp only [Bool.not_eq_true] at hib
                              simp only [hib, Bool.false_eq_true, ite_false]
                              exact A.flattenState_paddingValue hu hdt padding _
                                (A.trCarrier_blockPtr_address _ _)
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, ite_false]
                            rw [A.trCarrier_data hdt.1 hdt.2]
termination_by _ _ op => sizeOf op
decreasing_by all_goals first | decreasing_tactic | (subst_eqs; simp; omega)

/-- Address-form children are safe at `s`. -/
def MemAccess.SafeAtR (R : MachineModel) (bounds : RegionBounds) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MemAccess d sh → Prop
  | _, _, .region _ off => off.SafeAtR R bounds s
  | _, _, .ptr p => p.SafeAtR R bounds s
  | _, _, .blockPtr p _ => p.SafeAtR R bounds s

/-- The mask of a store or an atomic is safe at `s`. Neither evaluates the
`other` of a mask, so it makes no access. -/
def MaskOpt.SafeAtR (R : MachineModel) (bounds : RegionBounds) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MaskOpt d sh → Prop
  | _, _, .none => True
  | _, _, .mask m => m.SafeAtR R bounds s
  | _, _, .maskOther m _ => m.SafeAtR R bounds s

/-! ## Per-execution statement safety under `R` -/

mutual

/-- Per-execution safety: the statement's own accesses are in bounds in the
state it runs in, and every successor state reached by the actual execution
is recursively safe. A failing step has no successors to constrain. -/
def Stmt.TraceSafeR (R : MachineModel) (bounds : RegionBounds) : Stmt → BlockState → Prop
  | .assign _ _ _ e, s => e.SafeAtR R bounds s
  | .store _ _ mem val mask, s =>
      mem.SafeAtR R bounds s ∧ val.SafeAtR R bounds s ∧ mask.SafeAtR R bounds s ∧
      mem.ActiveAddressSafeR R bounds s (mask.ActiveR R s)
  | .atomicAdd _ _ mem val mask _, s =>
      mem.SafeAtR R bounds s ∧ val.SafeAtR R bounds s ∧ mask.SafeAtR R bounds s ∧
      mem.ActiveAddressSafeR R bounds s (mask.ActiveR R s)
  | .atomicRMW _ _ _ mem input extra mask _ _, s =>
      -- RMW delegates to the exact semantics, so its per-execution contract
      -- is the exact-side one (see `stepStmtR`'s deliberate delegation).
      mem.SafeAt bounds s ∧ input.SafeAt bounds s ∧
      extra.elim True (·.SafeAt bounds s) ∧ mask.SafeAt bounds s ∧
      mem.ActiveAddressSafe bounds s (mask.Active s)
  | .forLoop idx n body, s => Stmt.forLoopTraceSafeR R bounds idx 0 n body s
  | .forRange idx start stop step body, s =>
      Stmt.forRangeTraceSafeR R bounds idx start stop step body s
  | .forRangeDyn idx start stop step body, s =>
      start.SafeAtR R bounds s ∧ stop.SafeAtR R bounds s ∧ step.SafeAtR R bounds s ∧
      (match evalOpR R start s, evalOpR R stop s, evalOpR R step s with
        | some a, some b, some c =>
            Stmt.forRangeTraceSafeR R bounds idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .forRangeInt idx start stop step body, s =>
      start.SafeAtR R bounds s ∧ stop.SafeAtR R bounds s ∧ step.SafeAtR R bounds s ∧
      (match evalOpR R start s, evalOpR R stop s, evalOpR R step s with
        | some a, some b, some c =>
            Stmt.forRangeIntTraceSafeR R bounds idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .whileLoop c body, s => ∀ n, Stmt.whileTraceSafeR R bounds c body n s
  | .ifThen c body, s =>
      c.SafeAtR R bounds s ∧
      (match evalOpR R c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceSafeListR R bounds body s
                     else True
        | none => True)
  | .ifThenElse c tb eb, s =>
      c.SafeAtR R bounds s ∧
      (match evalOpR R c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceSafeListR R bounds tb s
                     else Stmt.TraceSafeListR R bounds eb s
        | none => True)
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- Per-execution safety for a statement list. -/
def Stmt.TraceSafeListR (R : MachineModel) (bounds : RegionBounds) : List Stmt → BlockState → Prop
  | [], _ => True
  | st :: rest, s =>
      st.TraceSafeR R bounds s ∧
      (match stepStmtR R st s with
        | some s' => Stmt.TraceSafeListR R bounds rest s'
        | none => True)
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forLoop` unrolling. -/
def Stmt.forLoopTraceSafeR (R : MachineModel) (bounds : RegionBounds) (idx : RegName)
    (start n : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if start < n then
    Stmt.TraceSafeListR R bounds body (s.setReg idx .nat [] (Tile.scalar start)) ∧
    (match stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar start)) with
      | some s' => Stmt.forLoopTraceSafeR R bounds idx (start + 1) n body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forRange` unrolling. -/
def Stmt.forRangeTraceSafeR (R : MachineModel) (bounds : RegionBounds) (idx : RegName)
    (cur stop step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if cur < stop ∧ step = 0 then True
  else if cur < stop then
    Stmt.TraceSafeListR R bounds body (s.setReg idx .nat [] (Tile.scalar cur)) ∧
    (match stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeTraceSafeR R bounds idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

def Stmt.forRangeIntTraceSafeR (R : MachineModel) (bounds : RegionBounds) (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if cur < stop ∧ step = 0 then True
  else if cur < stop then
    Stmt.TraceSafeListR R bounds body (s.setReg idx .int [] (Tile.scalar cur)) ∧
    (match stepStmtsR R body (s.setReg idx .int [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeIntTraceSafeR R bounds idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety of the first `fuel` tests of a `while` loop and of
the iterations between them. A loop is safe when this holds for every
`fuel`. -/
def Stmt.whileTraceSafeR (R : MachineModel) (bounds : RegionBounds) (c : Op .bool [])
    (body : List Stmt) (fuel : Nat) (s : BlockState) : Prop :=
  match fuel with
  | 0 => True
  | fuel + 1 =>
      c.SafeAtR R bounds s ∧
      (match evalOpR R c s with
        | some vc =>
            if vc.data PUnit.unit then
              Stmt.TraceSafeListR R bounds body s ∧
              (match stepStmtsR R body s with
                | some s' => Stmt.whileTraceSafeR R bounds c body fuel s'
                | none => True)
            else True
        | none => True)
  termination_by (sizeOf body, fuel)
  decreasing_by all_goals (first | omega | (simp_wf; omega))

end


/-- Introduction form for `TraceSafeList` at a cons: prove the head safe and
the tail safe for whatever successor the step actually produces. -/
theorem Stmt.TraceSafeListR.cons_intro {R : MachineModel}
    {bounds : RegionBounds} {st : Stmt}
    {rest : List Stmt} {s : BlockState}
    (h1 : st.TraceSafeR R bounds s)
    (h2 : ∀ s', stepStmtR R st s = some s' →
      Stmt.TraceSafeListR R bounds rest s') :
    Stmt.TraceSafeListR R bounds (st :: rest) s := by
  rw [Stmt.TraceSafeListR]
  refine ⟨h1, ?_⟩
  cases h : stepStmtR R st s with
  | none => trivial
  | some s' => exact h2 s' h

/-- `TraceSafeList` of `[]` is trivial (registered for terminal steps). -/
theorem Stmt.TraceSafeListR.nil_intro {R : MachineModel}
    {bounds : RegionBounds}
    {s : BlockState} : Stmt.TraceSafeListR R bounds [] s := by
  rw [Stmt.TraceSafeListR]
  trivial

/-- `TraceSafeListR` append principle: a concatenation is trace-safe when the
first part is and every successor it actually reaches makes the second part
trace-safe. Pairs with `stepStmtsR_cons_some` to walk a decomposed kernel body
(prefix ++ loop ++ tail) one segment at a time. -/
theorem Stmt.TraceSafeListR.append_intro {R : MachineModel} {bounds : RegionBounds} :
    ∀ (l1 : List Stmt) {l2 : List Stmt} (s : BlockState),
      Stmt.TraceSafeListR R bounds l1 s →
      (∀ s', stepStmtsR R l1 s = some s' → Stmt.TraceSafeListR R bounds l2 s') →
      Stmt.TraceSafeListR R bounds (l1 ++ l2) s
  | [], _, s, _, h2 => h2 s (by simp only [stepStmtsR])
  | st :: rest, l2, s, h1, h2 => by
      rw [Stmt.TraceSafeListR] at h1
      refine Stmt.TraceSafeListR.cons_intro h1.1 (fun s' hs' => ?_)
      have htl := h1.2
      rw [hs'] at htl
      exact Stmt.TraceSafeListR.append_intro rest s' htl
        (fun s'' hs'' => h2 s'' ((stepStmtsR_cons_some hs').trans hs''))

/-- Statements safe at *every* state are trace-safe as a list from any state
(covers register-only assign runs, where no successor computation is
needed). -/
theorem Stmt.TraceSafeListR.of_forall {R : MachineModel} {bounds : RegionBounds} :
    ∀ (l : List Stmt) (s : BlockState),
      (∀ st ∈ l, ∀ s', Stmt.TraceSafeR R bounds st s') →
      Stmt.TraceSafeListR R bounds l s
  | [], _, _ => Stmt.TraceSafeListR.nil_intro
  | st :: rest, s, h => by
      refine Stmt.TraceSafeListR.cons_intro (h st List.mem_cons_self s) (fun s' _ => ?_)
      exact Stmt.TraceSafeListR.of_forall rest s'
        (fun st' hst' => h st' (List.mem_cons_of_mem st hst'))

/-- **Invariant principle for `forRangeTraceSafeR`.** To discharge trace
safety of a whole strided loop, supply an invariant `P` (indexed by the loop
counter) such that every in-range iteration started from a `P`-state (with
the counter register set) has a trace-safe body, steps successfully, and
re-establishes `P` at the advanced counter. Consumers (e.g. the streaming
matmul family) pin the loop-carried pointer registers' in-bounds addresses
with `P` and prove the per-iteration obligation once. The `step = 0` and
`stop ≤ cur` cases are vacuously safe, so no positivity hypothesis on `step`
is needed. -/
theorem Stmt.forRangeTraceSafeR_inv (R : MachineModel) (bounds : RegionBounds)
    (idx : RegName) (stop step : Nat) (body : List Stmt)
    (P : Nat → BlockState → Prop)
    (hstep : ∀ c s, c < stop → P c s →
      Stmt.TraceSafeListR R bounds body (s.setReg idx .nat [] (Tile.scalar c)) ∧
      ∃ s', stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar c)) = some s' ∧
        P (c + step) s') :
    ∀ cur s, P cur s → Stmt.forRangeTraceSafeR R bounds idx cur stop step body s
  | cur, s, hP => by
      rw [Stmt.forRangeTraceSafeR]
      split
      · trivial
      · split
        · obtain ⟨hsafe, s', hrun, hP'⟩ := hstep cur s ‹cur < stop› hP
          refine ⟨hsafe, ?_⟩
          rw [hrun]
          exact Stmt.forRangeTraceSafeR_inv R bounds idx stop step body P hstep
            (cur + step) s' hP'
        · trivial
  termination_by cur _ _ => stop - cur
  decreasing_by omega

theorem Stmt.forRangeIntTraceSafeR_inv (R : MachineModel) (bounds : RegionBounds)
    (idx : RegName) (stop : Int) (step : Nat) (body : List Stmt)
    (P : Int → BlockState → Prop)
    (hstep : ∀ c s, c < stop → P c s →
      Stmt.TraceSafeListR R bounds body (s.setReg idx .int [] (Tile.scalar c)) ∧
      ∃ s', stepStmtsR R body (s.setReg idx .int [] (Tile.scalar c)) = some s' ∧
        P (c + step) s') :
    ∀ cur s, P cur s → Stmt.forRangeIntTraceSafeR R bounds idx cur stop step body s
  | cur, s, hP => by
      rw [Stmt.forRangeIntTraceSafeR]
      split
      · trivial
      · split
        · obtain ⟨hsafe, s', hrun, hP'⟩ := hstep cur s ‹cur < stop› hP
          refine ⟨hsafe, ?_⟩
          rw [hrun]
          exact Stmt.forRangeIntTraceSafeR_inv R bounds idx stop step body P hstep
            (cur + step) s' hP'
        · trivial
  termination_by cur _ _ => (stop - cur).toNat
  decreasing_by omega

/-- Kernel-level per-execution safety. -/
def Kernel.TraceSafeR (R : MachineModel) (bounds : RegionBounds) (k : Kernel)
    (s : BlockState) : Prop :=
  Stmt.TraceSafeListR R bounds k.body s

/-! ## Write-side commutation under `R` -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- Flattening commutes with a single in-bounds `R`-rounded float write: the
stored cell is `MemCell.of _ (fd.ofExt (R.storeValue fd v))` on both sides
(float carriers translate identically), so this is `flattenState_writeMemTyped`
with the rounded cell. -/
theorem flattenState_writeMemAsR (hd : A.Disjoint) (R : MachineModel)
    (s : BlockState) {r : RegionName} (hr : r ∈ A.regions) {o : Nat}
    (ho : o < A.extent r) (fd : FloatDType) (v : TileCarrier fd.toTileDType) :
    A.flattenState (s.writeMemAsR R.round fd r o v)
      = (A.flattenState s).writeMemAsR R.round fd A.flat (A.addr r o) v := by
  cases fd <;>
  · refine BlockState.ext (fun r' o' => ?_) (fun _ _ _ => rfl) (fun _ => rfl)
      (fun _ _ => rfl) (fun _ => rfl)
    show (if r' = A.flat then A.readFlat _ o' else MemCell.real 0) = _
    simp only [BlockState.writeMemAsR]
    by_cases hrf : r' = A.flat
    · subst hrf
      rw [ite_eq_left rfl, A.readFlat_update hd s hr ho]
      by_cases heq : o' = A.addr r o
      · subst heq
        rw [ite_eq_left rfl, ite_eq_left ⟨rfl, rfl⟩]
        rfl
      · rw [ite_eq_right heq, ite_eq_right (fun h => heq h.2)]
        show A.readFlat s o'
            = if A.flat = A.flat then A.readFlat s o' else MemCell.real 0
        rw [ite_eq_left rfl]
    · rw [ite_eq_right hrf, ite_eq_right (fun h => hrf h.1)]
      show MemCell.real 0
          = if r' = A.flat then A.readFlat s o' else MemCell.real 0
      rw [ite_eq_right hrf]

/-- Flattening commutes with a single in-bounds `writeMemTypedR`: narrowing
float channels route through `flattenState_writeMemAsR`, every other channel
is the exact `flattenState_writeMemTyped`. -/
theorem flattenState_writeMemTypedR (hd : A.Disjoint) (R : MachineModel)
    (s : BlockState) {r : RegionName} (hr : r ∈ A.regions) {o : Nat}
    (ho : o < A.extent r) (d : TileDType) (v : TileCarrier d) :
    A.flattenState (s.writeMemTypedR R.round d r o v)
      = (A.flattenState s).writeMemTypedR R.round d A.flat (A.addr r o)
          (A.trCarrier d v) := by
  cases d
  case fp32 => exact A.flattenState_writeMemAsR hd R s hr ho .fp32 v
  case fp16 => exact A.flattenState_writeMemAsR hd R s hr ho .fp16 v
  case bf16 => exact A.flattenState_writeMemAsR hd R s hr ho .bf16 v
  case f8e4 => exact A.flattenState_writeMemAsR hd R s hr ho .f8e4 v
  case f8e5 => exact A.flattenState_writeMemAsR hd R s hr ho .f8e5 v
  all_goals exact A.flattenState_writeMemTyped hd s hr ho _ v

end FlatAlloc

/-! ## Fold-level write commutation under `R` -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- A guarded `writeMemTyped` fold (the shape of every store) commutes with
flattening, provided every active write is in bounds. The per-lane
`reg`/`off`/`v`/`act` functions cover all three access forms at once. -/
theorem flattenState_foldl_storeR (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel)
    {ι : Type _} {d : TileDType} (l : List ι) (s : BlockState)
    (act : ι → Bool) (reg : ι → RegionName) (off : ι → Nat)
    (v : ι → TileCarrier d)
    (hbound : ∀ i ∈ l, act i = true → off i < A.extent (reg i)) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTypedR R.round d (reg i) (off i) (v i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTypedR R.round d A.flat (A.addr (reg i) (off i))
            (A.trCarrier d (v i)) else acc) (A.flattenState s) := by
  induction l generalizing s with
  | nil => rfl
  | cons j rest ih =>
      simp only [List.foldl_cons]
      by_cases hj : act j = true
      · have hb := hbound j (List.mem_cons_self ..) hj
        have hrj : reg j ∈ A.regions := by
          by_contra hnr
          rw [hcov _ hnr] at hb
          exact absurd hb (Nat.not_lt_zero _)
        rw [ite_eq_left hj, ite_eq_left hj,
          ← A.flattenState_writeMemTypedR hd R s hrj hb d (v j)]
        exact ih _ fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact
      · rw [ite_eq_right hj, ite_eq_right hj]
        exact ih _ fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact

/-- The store bridge for an access through pointer values: on the lanes that
write, the relocated pointer is at the relocated natural address. -/
theorem flattenState_foldl_storeR_ptr (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel)
    {sh : TileShape} {d : TileDType} (l : List (TileIndex sh)) (s : BlockState)
    (act : TileIndex sh → Bool) (ps : Tile .ptr sh) (v : TileIndex sh → TileCarrier d)
    (hvalid : ∀ i, act i = true → 0 ≤ (ps.data i).2)
    (hbound : ∀ i ∈ l, act i = true → (ps.data i).2.toNat < A.extent (ps.data i).1) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTypedR R.round d (ps.data i).1 (ps.data i).2.toNat (v i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTypedR R.round d ((A.trTile ps).data i).1
            ((A.trTile ps).data i).2.toNat (A.trCarrier d (v i)) else acc)
          (A.flattenState s) := by
  rw [A.flattenState_foldl_storeR hd hcov R l s act _ _ v hbound]
  refine congrArg (fun f => List.foldl f (A.flattenState s) l)
    (funext fun acc => funext fun i => ?_)
  by_cases hi : act i = true
  · simp only [hi, ite_true]
    rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (hvalid i hi)]
  · simp only [hi, Bool.false_eq_true, ite_false]

/-- The rounded store bridge for an access through a block pointer. -/
theorem flattenState_foldl_storeR_block (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel)
    {sh : TileShape} {d : TileDType} (l : List (TileIndex sh)) (s : BlockState)
    (act : TileIndex sh → Bool) (bc : List Nat) (ps : Tile .blockPtr sh)
    (v : TileIndex sh → TileCarrier d)
    (hvalid : ∀ i, act i = true →
      (ps.data i).inBounds (TileShape.indexToList sh i) bc = true →
      0 ≤ (ps.data i).address (TileShape.indexToList sh i))
    (hbound : ∀ i ∈ l, act i = true →
      (ps.data i).inBounds (TileShape.indexToList sh i) bc = true →
      ((ps.data i).address (TileShape.indexToList sh i)).toNat < A.extent (ps.data i).region) :
    A.flattenState (l.foldl
      (fun acc i => if act i && (ps.data i).inBounds (TileShape.indexToList sh i) bc
        then acc.writeMemTypedR R.round d (ps.data i).region
          ((ps.data i).address (TileShape.indexToList sh i)).toNat (v i) else acc) s)
      = l.foldl
        (fun acc i =>
          if act i && ((A.trTile ps).data i).inBounds (TileShape.indexToList sh i) bc
          then acc.writeMemTypedR R.round d ((A.trTile ps).data i).region
            (((A.trTile ps).data i).address (TileShape.indexToList sh i)).toNat
            (A.trCarrier d (v i)) else acc) (A.flattenState s) := by
  rw [A.flattenState_foldl_storeR hd hcov R l s
    (fun i => act i && (ps.data i).inBounds (TileShape.indexToList sh i) bc) _ _ v
    (fun i hi hact => by
      simp only [Bool.and_eq_true] at hact
      exact hbound i hi hact.1 hact.2)]
  refine congrArg (fun f => List.foldl f (A.flattenState s) l)
    (funext fun acc => funext fun i => ?_)
  rw [A.trTile_block_region, A.trTile_block_inBounds]
  by_cases hi : (act i && (ps.data i).inBounds (TileShape.indexToList sh i) bc) = true
  · simp only [hi, ite_true]
    simp only [Bool.and_eq_true] at hi
    rw [A.trTile_block_toNat ps i _ (hvalid i hi.1 hi.2)]
  · simp only [hi, Bool.false_eq_true, ite_false]


/-- Read-modify-write variant of `flattenState_foldl_store`: the written
value may depend on the running accumulator (the `atomicAdd` shape). The
`hv` hypothesis relates the two per-lane value functions across the
flattening at every intermediate state. -/
theorem flattenState_foldl_rmwR (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel)
    {ι : Type _} {d : TileDType} (l : List ι) (s : BlockState)
    (act : ι → Bool) (reg : ι → RegionName) (off : ι → Nat)
    (v vf : BlockState → ι → TileCarrier d)
    (hbound : ∀ i ∈ l, act i = true → off i < A.extent (reg i))
    (hv : ∀ acc i, i ∈ l → act i = true →
      vf (A.flattenState acc) i = A.trCarrier d (v acc i)) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTypedR R.round d (reg i) (off i) (v acc i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTypedR R.round d A.flat (A.addr (reg i) (off i))
            (vf acc i) else acc) (A.flattenState s) := by
  induction l generalizing s with
  | nil => rfl
  | cons j rest ih =>
      simp only [List.foldl_cons]
      by_cases hj : act j = true
      · have hb := hbound j (List.mem_cons_self ..) hj
        have hrj : reg j ∈ A.regions := by
          by_contra hnr
          rw [hcov _ hnr] at hb
          exact absurd hb (Nat.not_lt_zero _)
        rw [ite_eq_left hj, ite_eq_left hj, hv s j (List.mem_cons_self ..) hj,
          ← A.flattenState_writeMemTypedR hd R s hrj hb d (v s j)]
        exact ih _ (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)
          (fun acc i hi hact => hv acc i (List.mem_cons_of_mem _ hi) hact)
      · rw [ite_eq_right hj, ite_eq_right hj]
        exact ih _ (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)
          (fun acc i hi hact => hv acc i (List.mem_cons_of_mem _ hi) hact)

/-- `flattenState_foldl_rmwR` for the machine layer's integer atomics: each
lane's sum passes through a partial fit `f`, and the fold stops at the first
lane without a value. On a data carrier (`htr`) flattening commutes with it. -/
theorem flattenState_foldlM_rmwR (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel)
    {ι : Type _} {d : TileDType} (l : List ι) (s : BlockState)
    (act : ι → Bool) (reg : ι → RegionName) (off : ι → Nat)
    (f : TileCarrier d → Option (TileCarrier d))
    (v vf : BlockState → ι → TileCarrier d)
    (htr : ∀ x : TileCarrier d, A.trCarrier d x = x)
    (hbound : ∀ i ∈ l, act i = true → off i < A.extent (reg i))
    (hv : ∀ acc i, i ∈ l → act i = true →
      vf (A.flattenState acc) i = A.trCarrier d (v acc i)) :
    (l.foldlM
      (fun acc i => if act i
        then (f (v acc i)).map (acc.writeMemTypedR R.round d (reg i) (off i))
        else some acc) s).map A.flattenState
      = l.foldlM
        (fun acc i => if act i
          then (f (vf acc i)).map
            (acc.writeMemTypedR R.round d A.flat (A.addr (reg i) (off i)))
          else some acc) (A.flattenState s) := by
  induction l generalizing s with
  | nil => rfl
  | cons j rest ih =>
      simp only [List.foldlM_cons, Option.bind_eq_bind]
      have hb' : ∀ i ∈ rest, act i = true → off i < A.extent (reg i) :=
        fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact
      have hv' : ∀ acc i, i ∈ rest → act i = true →
          vf (A.flattenState acc) i = A.trCarrier d (v acc i) :=
        fun acc i hi hact => hv acc i (List.mem_cons_of_mem _ hi) hact
      by_cases hj : act j = true
      · have hb := hbound j (List.mem_cons_self ..) hj
        have hrj : reg j ∈ A.regions := by
          by_contra hnr
          rw [hcov _ hnr] at hb
          exact absurd hb (Nat.not_lt_zero _)
        rw [ite_eq_left hj, ite_eq_left hj, hv s j (List.mem_cons_self ..) hj, htr]
        cases hfj : f (v s j) with
        | none => rfl
        | some x =>
            simp only [Option.map_some, Option.bind_some]
            rw [ih _ hb' hv', A.flattenState_writeMemTypedR hd R s hrj hb d x, htr]
      · rw [ite_eq_right hj, ite_eq_right hj]
        simp only [Option.bind_some]
        exact ih _ hb' hv'

end FlatAlloc

/-! ## `stepStmtR` preserves `undef` on the covered fragment -/

@[simp] theorem BlockState.writeMemTypedR_undef (R : MachineModel)
    (s : BlockState) (dtype : TileDType) (region : RegionName) (offset : Nat)
    (v : TileCarrier dtype) (r : RegionName) (o : Int) :
    (s.writeMemTypedR R.round dtype region offset v).undef r o = s.undef r o := by
  cases dtype <;> rfl

private theorem foldl_guarded_writeR_undef (R : MachineModel)
    {ι : Type _} {d : TileDType}
    (l : List ι) (s : BlockState) (act : ι → Bool) (reg : ι → RegionName)
    (off : ι → Nat) (v : BlockState → ι → TileCarrier d) :
    (l.foldl (fun acc i => if act i
      then acc.writeMemTypedR R.round d (reg i) (off i) (v acc i) else acc) s).undef
      = s.undef := by
  induction l generalizing s with
  | nil => rfl
  | cons j rest ih =>
      simp only [List.foldl_cons]
      by_cases hj : act j = true
      · rw [ite_eq_left hj, ih]
        funext rr oo
        exact BlockState.writeMemTypedR_undef ..
      · rw [ite_eq_right hj]
        exact ih _

/-- `foldl_guarded_writeR_undef` for the lane fold of an integer atomic. -/
private theorem foldlM_guarded_writeR_undef (R : MachineModel)
    {ι : Type _} {d : TileDType} :
    ∀ (l : List ι) (s s' : BlockState) (act : ι → Bool) (reg : ι → RegionName)
      (off : ι → Nat) (v : BlockState → ι → Option (TileCarrier d)),
      l.foldlM (fun acc i => if act i
        then (v acc i).map (acc.writeMemTypedR R.round d (reg i) (off i))
        else some acc) s = some s' → s'.undef = s.undef
  | [], s, s', _, _, _, _, h => by
      simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at h
      rw [h]
  | j :: rest, s, s', act, reg, off, v, h => by
      simp only [List.foldlM_cons, Option.bind_eq_bind] at h
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
      rw [foldlM_guarded_writeR_undef R rest a s' act reg off v h]
      split_ifs at ha
      · obtain ⟨x, -, rfl⟩ := Option.map_eq_some_iff.mp ha
        funext rr oo
        exact BlockState.writeMemTypedR_undef ..
      · cases ha; rfl

set_option maxHeartbeats 1600000 in
/-- An integer atomic the machine fits never changes `undef`. -/
private theorem stepStmtR_atomicAdd_fit_undef (R : MachineModel) {d : TileDType}
    (nd : NumericDType d) {sh : TileShape} (mem : MemAccess d sh) (val : Op d sh)
    (mask : MaskOpt d sh) {width : Option IntCheck}
    {fit : TileCarrier d → Option (TileCarrier d)}
    (hfit : R.int.atomicFit? width d = some fit) {s s' : BlockState}
    (h : stepStmtR R (.atomicAdd nd sh mem val mask width) s = some s') :
    s'.undef = s.undef := by
  rw [stepStmtR.eq_def] at h
  simp only [hfit] at h
  rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
  · simp only [Option.bind_eq_bind, Option.pure_def, Option.bind_map,
      Function.comp_def, Option.bind_eq_some_iff] at h
    repeat (obtain ⟨_, -, h⟩ := (h : ∃ _, _ ∧ _))
    first
      | exact foldlM_guarded_writeR_undef R _ _ _ _ _ _ _ h
      | (obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
         exact foldlM_guarded_writeR_undef R _ _ _ _ _ _ _ h)

mutual

/-- On the covered fragment, stepping a statement never changes `undef`. -/
theorem stepStmtR_undef (R : MachineModel) : ∀ (st : Stmt) (s s' : BlockState),
    st.FlattenOkR → stepStmtR R st s = some s' → s'.undef = s.undef
  | .assign d sh n e, s, s', _, h => by
      simp only [stepStmtR] at h
      cases hv : evalOpR R e s with
      | none => rw [hv] at h; exact absurd h (by simp)
      | some v =>
          rw [hv] at h
          replace h : some (s.setReg n d sh v) = some s' := h
          obtain rfl := Option.some_inj.mp h
          rfl
  | .store d sh mem val mask, s, s', _, h => by
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOpR R off s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOpR R p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.ptrLanesValid _ = true then some ((TileShape.allIndices sh).foldl _ s) else none)
                    = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOpR R p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.blockLanesValid _ _ = true then
                    some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hv : evalOpR R val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
  | @Stmt.atomicAdd d nd sh mem val mask width, s, s', _, h => by
      cases hfit : R.int.atomicFit? width d
      case some fit => exact stepStmtR_atomicAdd_fit_undef R nd mem val mask hfit h
      rw [stepStmtR_atomicAdd_of_atomicFit_none hfit] at h
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOpR R off s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOpR R p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.ptrLanesValid _ = true then some ((TileShape.allIndices sh).foldl _ s) else none)
                    = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOpR R p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.blockLanesValid _ _ = true then
                    some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
      · simp only [stepStmtR] at h
        cases hvv : evalOpR R val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOpR R m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOpR R p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_writeR_undef ..
  | .atomicRMW op d sh mem input extra mask dest resultType, s, s', hok, h => by
      simp only [stepStmtR] at h
      -- RMW delegates to the exact semantics; the `FlattenOkR` clause for it
      -- is the exact-side one verbatim, so just respell it.
      exact stepStmt_undef _ s s'
        (by simp only [Stmt.FlattenOkR] at hok
            simp only [Stmt.FlattenOk]; exact hok) h
  | .forLoop idx n body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      exact stepForLoopAuxR_undef R idx 0 n body s s' hok h
  | .forRange idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      split at h
      · exact stepForRangeAuxR_undef R idx start stop step body s s' hok h
      · cases h
  | .forRangeDyn idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      cases h1 : evalOpR R start s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some a =>
          rw [h1] at h
          cases h2 : evalOpR R stop s with
          | none => rw [h2] at h; exact absurd h (by simp)
          | some b =>
              rw [h2] at h
              cases h3 : evalOpR R step s with
              | none => rw [h3] at h; exact absurd h (by simp)
              | some c =>
                  rw [h3] at h
                  replace h : (if R.LoopEnds _ _ _ then stepForRangeAuxR R idx (a.data PUnit.unit)
                      (b.data PUnit.unit) (c.data PUnit.unit) body s else none)
                      = some s' := h
                  split at h
                  · exact stepForRangeAuxR_undef R idx _ _ _ body s s' hok.2.2.2 h
                  · cases h
  | .forRangeInt idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      cases h1 : evalOpR R start s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some a =>
          rw [h1] at h
          cases h2 : evalOpR R stop s with
          | none => rw [h2] at h; exact absurd h (by simp)
          | some b =>
              rw [h2] at h
              cases h3 : evalOpR R step s with
              | none => rw [h3] at h; exact absurd h (by simp)
              | some c =>
                  rw [h3] at h
                  replace h : (if R.LoopEnds _ _ _ then stepForRangeIntAuxR R idx (a.data PUnit.unit)
                      (b.data PUnit.unit) (c.data PUnit.unit) body s else none)
                      = some s' := h
                  split at h
                  · exact stepForRangeIntAuxR_undef R idx _ _ _ body s s' hok.2.2.2 h
                  · cases h
  | .whileLoop c body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      obtain ⟨n, h⟩ := exists_of_firstValue h
      exact stepWhileAuxR_undef R c body n s s' hok.2 h
  | .ifThen c body, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      cases hc : evalOpR R c s with
      | none => rw [hc] at h; exact absurd h (by simp)
      | some vc =>
          rw [hc] at h
          replace h : (if vc.data PUnit.unit = true then stepStmtsR R body s
              else some s) = some s' := h
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at h
            exact stepStmtsR_undef R body s s' hok.2 h
          · rw [ite_eq_right hb] at h
            obtain rfl := Option.some_inj.mp h
            rfl
  | .ifThenElse c tb eb, s, s', hok, h => by
      simp only [Stmt.FlattenOkR] at hok
      simp only [stepStmtR] at h
      cases hc : evalOpR R c s with
      | none => rw [hc] at h; exact absurd h (by simp)
      | some vc =>
          rw [hc] at h
          replace h : (if vc.data PUnit.unit = true then stepStmtsR R tb s
              else stepStmtsR R eb s) = some s' := h
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at h
            exact stepStmtsR_undef R tb s s' hok.2.1 h
          · rw [ite_eq_right hb] at h
            exact stepStmtsR_undef R eb s s' hok.2.2 h
  termination_by st _ _ _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- List version of `stepStmtR_undef R`. -/
theorem stepStmtsR_undef (R : MachineModel) : ∀ (l : List Stmt) (s s' : BlockState),
    StmtList.FlattenOkR l → stepStmtsR R l s = some s' → s'.undef = s.undef
  | [], s, s', _, h => by
      simp only [stepStmtsR] at h
      obtain rfl := Option.some_inj.mp h
      rfl
  | st :: rest, s, s', hok, h => by
      simp only [StmtList.FlattenOkR] at hok
      simp only [stepStmtsR] at h
      cases h1 : stepStmtR R st s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some s1 =>
          rw [h1] at h
          replace h : stepStmtsR R rest s1 = some s' := h
          rw [stepStmtsR_undef R rest s1 s' hok.2 h,
            stepStmtR_undef R st s s1 hok.1 h1]
  termination_by l _ _ _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- `forLoop` auxiliary version of `stepStmtR_undef R`. -/
theorem stepForLoopAuxR_undef (R : MachineModel) : ∀ (idx : RegName) (start n : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOkR body →
    stepForLoopAuxR R idx start n body s = some s' → s'.undef = s.undef
  | idx, start, n, body, s, s', hok, h => by
      rw [stepForLoopAuxR] at h
      dsimp only at h
      split at h
      · cases h1 : stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar start)) with
        | none => rw [h1] at h; exact absurd h (by simp)
        | some s1 =>
            rw [h1] at h
            replace h : stepForLoopAuxR R idx (start + 1) n body s1 = some s' := h
            rw [stepForLoopAuxR_undef R idx (start + 1) n body s1 s' hok h,
              stepStmtsR_undef R body _ s1 hok h1]
            rfl
      · obtain rfl := Option.some_inj.mp h
        rfl
  termination_by _ start n body _ _ _ _ => (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- `forRange` auxiliary version of `stepStmtR_undef R`. -/
theorem stepForRangeAuxR_undef (R : MachineModel) : ∀ (idx : RegName) (cur stop step : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOkR body →
    stepForRangeAuxR R idx cur stop step body s = some s' → s'.undef = s.undef
  | idx, cur, stop, step, body, s, s', hok, h => by
      rw [stepForRangeAuxR] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · cases h1 : stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar cur)) with
          | none => rw [h1] at h; exact absurd h (by simp)
          | some s1 =>
              rw [h1] at h
              replace h : stepForRangeAuxR R idx (cur + step) stop step body s1
                  = some s' := h
              rw [stepForRangeAuxR_undef R idx (cur + step) stop step body s1 s'
                  hok h,
                stepStmtsR_undef R body _ s1 hok h1]
              rfl
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

theorem stepForRangeIntAuxR_undef (R : MachineModel) : ∀ (idx : RegName) (cur stop : Int) (step : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOkR body →
    stepForRangeIntAuxR R idx cur stop step body s = some s' → s'.undef = s.undef
  | idx, cur, stop, step, body, s, s', hok, h => by
      rw [stepForRangeIntAuxR] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · cases h1 : stepStmtsR R body (s.setReg idx .int [] (Tile.scalar cur)) with
          | none => rw [h1] at h; exact absurd h (by simp)
          | some s1 =>
              rw [h1] at h
              replace h : stepForRangeIntAuxR R idx (cur + step) stop step body s1
                  = some s' := h
              rw [stepForRangeIntAuxR_undef R idx (cur + step) stop step body s1 s'
                  hok h,
                stepStmtsR_undef R body _ s1 hok h1]
              rfl
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

theorem stepWhileAuxR_undef (R : MachineModel) (c : Op .bool []) (body : List Stmt)
    (n : Nat) (s s' : BlockState) (hok : StmtList.FlattenOkR body)
    (h : stepWhileAuxR R c body n s = some s') : s'.undef = s.undef := by
  match n with
  | 0 => simp [stepWhileAuxR] at h
  | n + 1 =>
      rw [stepWhileAuxR] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · split at h
          · rename_i s1 h1
            rw [stepWhileAuxR_undef R c body n s1 s' hok h,
              stepStmtsR_undef R body s s1 hok h1]
          · cases h
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by (sizeOf body, n)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-! ## Statement-level bridge under `R` -/

set_option maxHeartbeats 1600000 in
/-- The statement-level bridge for an integer atomic the machine fits: its
lane fold, which stops at a sum without a value, commutes with flattening as
the exact one does (`flattenState_foldlM_rmwR`). -/
theorem FlatAlloc.stepStmtR_flatten_atomicAdd_fit (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) {d : TileDType}
    (nd : NumericDType d) {sh : TileShape} (mem : MemAccess d sh) (val : Op d sh)
    (mask : MaskOpt d sh) {width : Option IntCheck}
    {fit : TileCarrier d → Option (TileCarrier d)}
    (hfit : R.int.atomicFit? width d = some fit) (s : BlockState)
    (hms : (Stmt.atomicAdd nd sh mem val mask width).TraceSafeR R A.extent s)
    (hok : (Stmt.atomicAdd nd sh mem val mask width).FlattenOkR)
    (hu : A.UndefShared s) :
    stepStmtR R (A.flattenStmt (.atomicAdd nd sh mem val mask width)) (A.flattenState s)
      = (stepStmtR R (.atomicAdd nd sh mem val mask width) s).map A.flattenState := by
  simp only [Stmt.TraceSafeR] at hms
  simp only [Stmt.FlattenOkR] at hok
  simp only [FlatAlloc.flattenStmt]
  rw [stepStmtR.eq_def, stepStmtR.eq_def]
  simp only [hfit]
  rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
    simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [evalOpR_shiftAdd,
          show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
            rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
              A.trTileFun_data (d := .nat) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hoffs : evalOpR R off s with
        | none => rfl
        | some offs =>
            have hfold := A.flattenState_foldlM_rmwR hd hcov R
              (TileShape.allIndices sh) s (f := fit)
              (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
              (act := fun _ => true)
              (reg := fun _ => (Region.cast r : RegionName))
              (off := fun i => offs.data i)
              (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
              (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
              (fun i _ _ => haddr offs hoffs i trivial)
              (fun acc i _ _ => by
                have hb2 := haddr offs hoffs i trivial
                have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                  by_contra hnr
                  rw [hcov _ hnr] at hb2
                  exact absurd hb2 (Nat.not_lt_zero _)
                rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                    ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                  A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
            exact hfold.symm
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
        cases hps : evalOpR R p s with
        | none => rfl
        | some ps =>
            have hfold := A.flattenState_foldlM_rmwR hd hcov R
              (TileShape.allIndices sh) s (f := fit)
              (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
              (act := fun _ => true)
              (reg := fun i => (ps.data i).1)
              (off := fun i => (ps.data i).2.toNat)
              (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
              (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
              (fun i _ _ => (haddr ps hps i trivial).2)
              (fun acc i _ _ => by
                have hb2 := (haddr ps hps i trivial).2
                have hr2 : (ps.data i).1 ∈ A.regions := by
                  by_contra hnr
                  rw [hcov _ hnr] at hb2
                  exact absurd hb2 (Nat.not_lt_zero _)
                rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                    ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                  A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
            have hval : ps.ptrLanesValid (fun _ => true) = true :=
              (Tile.ptrLanesValid_iff _ _).2 (fun i _ => (haddr ps hps i trivial).1)
            refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
            refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
            refine Eq.trans ?_ hfold.symm
            refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
            dsimp only
            split_ifs with hi
            all_goals first
              | rfl
              | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i trivial).1]
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
        cases hps : evalOpR R p s with
        | none => rfl
        | some ps =>
            have hfold := A.flattenState_foldlM_rmwR hd hcov R
              (TileShape.allIndices sh) s (f := fit)
              (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
              (act := fun i => true && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
              (reg := fun i => (ps.data i).region)
              (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
              (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
              (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
              (fun i _ hact => by
                simp only [Bool.and_eq_true] at hact
                exact (haddr ps hps i trivial hact.2).2)
              (fun acc i _ hact => by
                simp only [Bool.and_eq_true] at hact
                have hb2 := (haddr ps hps i trivial hact.2).2
                have hr2 : (ps.data i).region ∈ A.regions := by
                  by_contra hnr
                  rw [hcov _ hnr] at hb2
                  exact absurd hb2 (Nat.not_lt_zero _)
                rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                    ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                  A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
            have hval : ps.blockLanesValid bc (fun _ => true) = true :=
              (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i trivial hb).1
            refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
            refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
            refine Eq.trans ?_ hfold.symm
            refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
            dsimp only
            rw [A.trTile_block_region, A.trTile_block_inBounds]
            split_ifs with hi
            · rw [A.trTile_block_toNat ps i _ (by
                simp only [Bool.and_eq_true] at hi
                exact (haddr ps hps i trivial hi.2).1)]
            · rfl
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [evalOpR_shiftAdd,
              show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOpR R off s with
            | none => rfl
            | some offs =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i)
                  (reg := fun _ => (Region.cast r : RegionName))
                  (off := fun i => offs.data i)
                  (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
                  (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)
                  (fun acc i _ hact => by
                    have hb2 := haddr offs hoffs i ⟨ms, hm, hact⟩
                    have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                exact hfold.symm
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i)
                  (reg := fun i => (ps.data i).1)
                  (off := fun i => (ps.data i).2.toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                  (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)
                  (fun acc i _ hact => by
                    have hb2 := (haddr ps hps i ⟨ms, hm, hact⟩).2
                    have hr2 : (ps.data i).1 ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                split_ifs with hi
                all_goals first
                  | rfl
                  | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hi⟩).1]
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  (reg := fun i => (ps.data i).region)
                  (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                  (fun i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    exact (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                  (fun acc i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    have hb2 := (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                    have hr2 : (ps.data i).region ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                rw [A.trTile_block_region, A.trTile_block_inBounds]
                split_ifs with hi
                · rw [A.trTile_block_toNat ps i _ (by
                    simp only [Bool.and_eq_true] at hi
                    exact (haddr ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                · rfl
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [evalOpR_shiftAdd,
              show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOpR R off s with
            | none => rfl
            | some offs =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i)
                  (reg := fun _ => (Region.cast r : RegionName))
                  (off := fun i => offs.data i)
                  (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
                  (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)
                  (fun acc i _ hact => by
                    have hb2 := haddr offs hoffs i ⟨ms, hm, hact⟩
                    have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                exact hfold.symm
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i)
                  (reg := fun i => (ps.data i).1)
                  (off := fun i => (ps.data i).2.toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                  (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)
                  (fun acc i _ hact => by
                    have hb2 := (haddr ps hps i ⟨ms, hm, hact⟩).2
                    have hr2 : (ps.data i).1 ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                split_ifs with hi
                all_goals first
                  | rfl
                  | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hi⟩).1]
  · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
    obtain ⟨hokmem, hokval, hokmask⟩ := hok
    simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
    try simp only
    rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
      A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
    cases hvv : evalOpR R val s with
    | none => rfl
    | some values =>
        rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
            rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
              A.trTileFun_data (d := .bool) (by decide) (by decide),
              Option.map_id, id_eq]]
        cases hm : evalOpR R m s with
        | none => rfl
        | some ms =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldlM_rmwR hd hcov R
                  (TileShape.allIndices sh) s (f := fit)
                  (htr := A.trCarrier_data nd.ne_ptr nd.ne_blockPtr)
                  (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  (reg := fun i => (ps.data i).region)
                  (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                  (fun i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    exact (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                  (fun acc i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    have hb2 := (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                    have hr2 : (ps.data i).region ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldlM f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                rw [A.trTile_block_region, A.trTile_block_inBounds]
                split_ifs with hi
                · rw [A.trTile_block_toNat ps i _ (by
                    simp only [Bool.and_eq_true] at hi
                    exact (haddr ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                · rfl

mutual

/-- **Statement-level bridge under `R`**: on the covered fragment, stepping
the translated statement with `stepStmtR R` in the flattened state is the
flattening of the source `R`-step. -/
theorem FlatAlloc.stepStmtR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ (st : Stmt) (s : BlockState),
      st.TraceSafeR R A.extent s → st.FlattenOkR → A.UndefShared s →
      stepStmtR R (A.flattenStmt st) (A.flattenState s)
        = (stepStmtR R st s).map A.flattenState
  | .assign d sh n e, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [A.evalOpR_flatten hd hcov R e s hms hok hu]
      cases hv : evalOpR R e s with
      | none => rfl
      | some v =>
          refine congrArg some ?_
          exact (A.flattenState_setReg s n d sh v).symm
  | .store d sh mem val mask, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt]
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
        simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
      -- none.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [evalOpR_shiftAdd,
              show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOpR R off s with
            | none => rfl
            | some offs =>
                refine congrArg some ?_
                rw [A.flattenState_foldl_storeR hd hcov R _ s _ _ _ _
                  (fun i _ _ => haddr offs hoffs i trivial)]
                rfl
      -- none.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hval : ps.ptrLanesValid (fun _ => true) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 (fun i _ => (haddr ps hps i trivial).1)
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                rw [A.flattenState_foldl_storeR_ptr hd hcov R _ s _ ps _
                  (fun i _ => (haddr ps hps i trivial).1)
                  (fun i _ _ => (haddr ps hps i trivial).2)]
                rfl
      -- none.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hval : ps.blockLanesValid bc (fun _ => true) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i trivial hb).1
                refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                rw [A.flattenState_foldl_storeR_block hd hcov R _ s _ bc ps _
                  (fun i hi hb => (haddr ps hps i trivial hb).1)
                  (fun i _ hi hb => (haddr ps hps i trivial hb).2)]
                rfl
      -- mask.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [evalOpR_shiftAdd,
                  show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                    rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOpR R off s with
                | none => rfl
                | some offs =>
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR hd hcov R _ s _ _ _ _
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)]
                    rfl
      -- mask.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR_ptr hd hcov R _ s _ ps _
                      (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                      (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)]
                    rfl
      -- mask.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR_block hd hcov R _ s _ bc ps _
                      (fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1)
                      (fun i _ hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).2)]
                    rfl
      -- mask.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [evalOpR_shiftAdd,
                  show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                    rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOpR R off s with
                | none => rfl
                | some offs =>
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR hd hcov R _ s _ _ _ _
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)]
                    rfl
      -- mask.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR_ptr hd hcov R _ s _ ps _
                      (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                      (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)]
                    rfl
      -- mask.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu]
        cases hv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_storeR_block hd hcov R _ s _ bc ps _
                      (fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1)
                      (fun i _ hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).2)]
                    rfl
  | @Stmt.atomicAdd d nd sh mem val mask width, s, hms, hok, hu => by
      cases hfit : R.int.atomicFit? width d
      case some fit =>
        exact A.stepStmtR_flatten_atomicAdd_fit hd hcov R nd mem val mask hfit s hms hok hu
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt]
      rw [stepStmtR_atomicAdd_of_atomicFit_none hfit, stepStmtR_atomicAdd_of_atomicFit_none hfit]
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
        simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [evalOpR_shiftAdd,
              show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOpR R off s with
            | none => rfl
            | some offs =>
                have hfold := A.flattenState_foldl_rmwR hd hcov R
                  (TileShape.allIndices sh) s
                  (act := fun _ => true)
                  (reg := fun _ => (Region.cast r : RegionName))
                  (off := fun i => offs.data i)
                  (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
                  (fun i _ _ => haddr offs hoffs i trivial)
                  (fun acc i _ _ => by
                    have hb2 := haddr offs hoffs i trivial
                    have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                refine congrArg some ?_
                exact hfold.symm
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldl_rmwR hd hcov R
                  (TileShape.allIndices sh) s
                  (act := fun _ => true)
                  (reg := fun i => (ps.data i).1)
                  (off := fun i => (ps.data i).2.toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                  (fun i _ _ => (haddr ps hps i trivial).2)
                  (fun acc i _ _ => by
                    have hb2 := (haddr ps hps i trivial).2
                    have hr2 : (ps.data i).1 ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.ptrLanesValid (fun _ => true) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 (fun i _ => (haddr ps hps i trivial).1)
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                split_ifs with hi
                all_goals first
                  | rfl
                  | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i trivial).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
            cases hps : evalOpR R p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldl_rmwR hd hcov R
                  (TileShape.allIndices sh) s
                  (act := fun i => true && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  (reg := fun i => (ps.data i).region)
                  (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                  (fun i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    exact (haddr ps hps i trivial hact.2).2)
                  (fun acc i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    have hb2 := (haddr ps hps i trivial hact.2).2
                    have hr2 : (ps.data i).region ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.blockLanesValid bc (fun _ => true) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i trivial hb).1
                refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                rw [A.trTile_block_region, A.trTile_block_inBounds]
                split_ifs with hi
                · rw [A.trTile_block_toNat ps i _ (by
                    simp only [Bool.and_eq_true] at hi
                    exact (haddr ps hps i trivial hi.2).1)]
                · rfl
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [evalOpR_shiftAdd,
                  show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                    rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOpR R off s with
                | none => rfl
                | some offs =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun _ => (Region.cast r : RegionName))
                      (off := fun i => offs.data i)
                      (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)
                      (fun acc i _ hact => by
                        have hb2 := haddr offs hoffs i ⟨ms, hm, hact⟩
                        have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    refine congrArg some ?_
                    exact hfold.symm
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun i => (ps.data i).1)
                      (off := fun i => (ps.data i).2.toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                      (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)
                      (fun acc i _ hact => by
                        have hb2 := (haddr ps hps i ⟨ms, hm, hact⟩).2
                        have hr2 : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    split_ifs with hi
                    all_goals first
                      | rfl
                      | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hi⟩).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      (reg := fun i => (ps.data i).region)
                      (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                      (fun acc i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        have hb2 := (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                        have hr2 : (ps.data i).region ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    rw [A.trTile_block_region, A.trTile_block_inBounds]
                    split_ifs with hi
                    · rw [A.trTile_block_toNat ps i _ (by
                        simp only [Bool.and_eq_true] at hi
                        exact (haddr ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                    · rfl
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [evalOpR_shiftAdd,
                  show evalOpR R (A.flattenOp off) (A.flattenState s) = evalOpR R off s from by
                    rw [A.evalOpR_flatten hd hcov R off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOpR R off s with
                | none => rfl
                | some offs =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun _ => (Region.cast r : RegionName))
                      (off := fun i => offs.data i)
                      (v := fun acc i => nd.add (acc.readMemValue _ (Region.cast r) (offs.data i)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (Region.cast r) (offs.data i))) (values.data i))
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)
                      (fun acc i _ hact => by
                        have hb2 := haddr offs hoffs i ⟨ms, hm, hact⟩
                        have hr2 : (Region.cast r : RegionName) ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    refine congrArg some ?_
                    exact hfold.symm
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun i => (ps.data i).1)
                      (off := fun i => (ps.data i).2.toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                      (fun i _ hact => (haddr ps hps i ⟨ms, hm, hact⟩).2)
                      (fun acc i _ hact => by
                        have hb2 := (haddr ps hps i ⟨ms, hm, hact⟩).2
                        have hr2 : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    split_ifs with hi
                    all_goals first
                      | rfl
                      | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr ps hps i ⟨ms, hm, hi⟩).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR] at haddr
        simp only [stepStmtR]
        rw [A.evalOpR_flatten hd hcov R val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOpR R val s with
        | none => rfl
        | some values =>
            rw [show evalOpR R (A.flattenOp m) (A.flattenState s) = evalOpR R m s from by
                rw [A.evalOpR_flatten hd hcov R m s hmsmask hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOpR R m s with
            | none => rfl
            | some ms =>
                rw [A.evalOpR_flatten hd hcov R p s hmsmem hokmem hu]
                cases hps : evalOpR R p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmwR hd hcov R
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      (reg := fun i => (ps.data i).region)
                      (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                      (fun acc i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        have hb2 := (haddr ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                        have hr2 : (ps.data i).region ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    rw [A.trTile_block_region, A.trTile_block_inBounds]
                    split_ifs with hi
                    · rw [A.trTile_block_toNat ps i _ (by
                        simp only [Bool.and_eq_true] at hi
                        exact (haddr ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                    · rfl
  | .atomicRMW op d sh mem input extra mask dest resultType, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      have h := A.stepStmt_flatten hd hcov
        (.atomicRMW op d sh mem input extra mask dest resultType) s
        (by simp only [Stmt.TraceSafe]; exact hms)
        (by simp only [Stmt.FlattenOkR] at hok
            simp only [Stmt.FlattenOk]; exact hok) hu
      simp only [FlatAlloc.flattenStmt] at h ⊢
      simp only [stepStmtR]
      exact h
  | .forLoop idx n body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      exact A.stepForLoopAuxR_flatten hd hcov R idx 0 n body s hms hok hu
  | .forRange idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      split
      · exact A.stepForRangeAuxR_flatten hd hcov R idx start stop step body s hms hok hu
      · rfl
  | .forRangeDyn idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      obtain ⟨hms1, hms2, hms3, hmsb⟩ := hms
      obtain ⟨hok1, hok2, hok3, hokb⟩ := hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [show evalOpR R (A.flattenOp start) (A.flattenState s) = evalOpR R start s from by
          rw [A.evalOpR_flatten hd hcov R start s hms1 hok1 hu,
            A.trTileFun_data (d := .nat) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOpR R start s with
      | none => rfl
      | some a =>
          rw [show evalOpR R (A.flattenOp stop) (A.flattenState s) = evalOpR R stop s from by
              rw [A.evalOpR_flatten hd hcov R stop s hms2 hok2 hu,
                A.trTileFun_data (d := .nat) (by decide) (by decide),
                Option.map_id, id_eq]]
          cases h2 : evalOpR R stop s with
          | none => rfl
          | some b =>
              rw [show evalOpR R (A.flattenOp step) (A.flattenState s)
                  = evalOpR R step s from by
                  rw [A.evalOpR_flatten hd hcov R step s hms3 hok3 hu,
                    A.trTileFun_data (d := .nat) (by decide) (by decide),
                    Option.map_id, id_eq]]
              cases h3 : evalOpR R step s with
              | none => rfl
              | some c =>
                  rw [h1, h2, h3] at hmsb
                  replace hmsb : Stmt.forRangeTraceSafeR R A.extent idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s := hmsb
                  show (if R.LoopEnds _ _ _ then _ else none) =
                    Option.map _ (if R.LoopEnds _ _ _ then _ else none)
                  split
                  · exact A.stepForRangeAuxR_flatten hd hcov R idx _ _ _ body s
                      hmsb hokb hu
                  · rfl
  | .forRangeInt idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      obtain ⟨hms1, hms2, hms3, hmsb⟩ := hms
      obtain ⟨hok1, hok2, hok3, hokb⟩ := hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [show evalOpR R (A.flattenOp start) (A.flattenState s) = evalOpR R start s from by
          rw [A.evalOpR_flatten hd hcov R start s hms1 hok1 hu,
            A.trTileFun_data (d := .int) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOpR R start s with
      | none => rfl
      | some a =>
          rw [show evalOpR R (A.flattenOp stop) (A.flattenState s) = evalOpR R stop s from by
              rw [A.evalOpR_flatten hd hcov R stop s hms2 hok2 hu,
                A.trTileFun_data (d := .int) (by decide) (by decide),
                Option.map_id, id_eq]]
          cases h2 : evalOpR R stop s with
          | none => rfl
          | some b =>
              rw [show evalOpR R (A.flattenOp step) (A.flattenState s)
                  = evalOpR R step s from by
                  rw [A.evalOpR_flatten hd hcov R step s hms3 hok3 hu,
                    A.trTileFun_data (d := .nat) (by decide) (by decide),
                    Option.map_id, id_eq]]
              cases h3 : evalOpR R step s with
              | none => rfl
              | some c =>
                  rw [h1, h2, h3] at hmsb
                  replace hmsb : Stmt.forRangeIntTraceSafeR R A.extent idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s := hmsb
                  show (if R.LoopEnds _ _ _ then _ else none) =
                    Option.map _ (if R.LoopEnds _ _ _ then _ else none)
                  split
                  · exact A.stepForRangeIntAuxR_flatten hd hcov R idx _ _ _ body s
                      hmsb hokb hu
                  · rfl
  | .whileLoop c body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [← firstValue_map]
      exact congrArg firstValue (funext fun n =>
        A.stepWhileAuxR_flatten hd hcov R c body n s (hms n) hok.1 hok.2 hu)
  | .ifThen c body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [show evalOpR R (A.flattenOp c) (A.flattenState s) = evalOpR R c s from by
          rw [A.evalOpR_flatten hd hcov R c s hms.1 hok.1 hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases hc : evalOpR R c s with
      | none => rfl
      | some vc =>
          show (if vc.data PUnit.unit = true
              then stepStmtsR R (A.flattenStmts body) (A.flattenState s)
              else some (A.flattenState s))
            = (if vc.data PUnit.unit = true then stepStmtsR R body s
              else some s).map A.flattenState
          have hbody := hms.2
          rw [hc] at hbody
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb, ite_eq_left hb]
            replace hbody : (if vc.data PUnit.unit = true
                then Stmt.TraceSafeListR R A.extent body s else True) := hbody
            rw [ite_eq_left hb] at hbody
            exact A.stepStmtsR_flatten hd hcov R body s hbody hok.2 hu
          · rw [ite_eq_right hb, ite_eq_right hb]
            rfl
  | .ifThenElse c tb eb, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeR] at hms
      simp only [Stmt.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmt, stepStmtR]
      rw [show evalOpR R (A.flattenOp c) (A.flattenState s) = evalOpR R c s from by
          rw [A.evalOpR_flatten hd hcov R c s hms.1 hok.1 hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases hc : evalOpR R c s with
      | none => rfl
      | some vc =>
          show (if vc.data PUnit.unit = true
              then stepStmtsR R (A.flattenStmts tb) (A.flattenState s)
              else stepStmtsR R (A.flattenStmts eb) (A.flattenState s))
            = (if vc.data PUnit.unit = true then stepStmtsR R tb s
              else stepStmtsR R eb s).map A.flattenState
          have hbody := hms.2
          rw [hc] at hbody
          replace hbody : (if vc.data PUnit.unit = true
              then Stmt.TraceSafeListR R A.extent tb s
              else Stmt.TraceSafeListR R A.extent eb s) := hbody
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb, ite_eq_left hb]
            rw [ite_eq_left hb] at hbody
            exact A.stepStmtsR_flatten hd hcov R tb s hbody hok.2.1 hu
          · rw [ite_eq_right hb, ite_eq_right hb]
            rw [ite_eq_right hb] at hbody
            exact A.stepStmtsR_flatten hd hcov R eb s hbody hok.2.2 hu
  termination_by st _ _ _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- List version of the statement bridge. -/
theorem FlatAlloc.stepStmtsR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ (l : List Stmt) (s : BlockState),
      Stmt.TraceSafeListR R A.extent l s → StmtList.FlattenOkR l →
      A.UndefShared s →
      stepStmtsR R (A.flattenStmts l) (A.flattenState s)
        = (stepStmtsR R l s).map A.flattenState
  | [], s, _, _, _ => by
      simp only [FlatAlloc.flattenStmts, stepStmtsR, Option.map_some]
  | st :: rest, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeListR] at hms
      simp only [StmtList.FlattenOkR] at hok
      simp only [FlatAlloc.flattenStmts, stepStmtsR]
      rw [A.stepStmtR_flatten hd hcov R st s hms.1 hok.1 hu]
      cases h1 : stepStmtR R st s with
      | none => rfl
      | some s1 =>
          have hu1 : A.UndefShared s1 := by
            unfold FlatAlloc.UndefShared
            rw [stepStmtR_undef R st s s1 hok.1 h1]
            exact hu
          have hrest := hms.2
          rw [h1] at hrest
          replace hrest : Stmt.TraceSafeListR R A.extent rest s1 := hrest
          exact A.stepStmtsR_flatten hd hcov R rest s1 hrest hok.2 hu1
  termination_by l _ _ _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- `forLoop` auxiliary bridge. -/
theorem FlatAlloc.stepForLoopAuxR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ (idx : RegName) (start n : Nat) (body : List Stmt) (s : BlockState),
      Stmt.forLoopTraceSafeR R A.extent idx start n body s →
      StmtList.FlattenOkR body → A.UndefShared s →
      stepForLoopAuxR R idx start n (A.flattenStmts body) (A.flattenState s)
        = (stepForLoopAuxR R idx start n body s).map A.flattenState
  | idx, start, n, body, s, hms, hok, hu => by
      rw [stepForLoopAuxR, stepForLoopAuxR]
      rw [Stmt.forLoopTraceSafeR] at hms
      split
      next hlt =>
        rw [ite_eq_left hlt] at hms
        obtain ⟨hbody, hnext⟩ := hms
        have hset : (A.flattenState s).setReg idx .nat [] (Tile.scalar start)
            = A.flattenState (s.setReg idx .nat [] (Tile.scalar start)) :=
          (A.flattenState_setReg s idx .nat [] (Tile.scalar start)).symm
        dsimp only
        rw [hset, A.stepStmtsR_flatten hd hcov R body
          (s.setReg idx .nat [] (Tile.scalar start)) hbody hok hu]
        cases h1 : stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s1 =>
            have hu1 : A.UndefShared s1 := by
              unfold FlatAlloc.UndefShared
              rw [stepStmtsR_undef R body _ s1 hok h1]
              exact hu
            rw [h1] at hnext
            replace hnext : Stmt.forLoopTraceSafeR R A.extent idx (start + 1) n
                body s1 := hnext
            exact A.stepForLoopAuxR_flatten hd hcov R idx (start + 1) n body s1
              hnext hok hu1
      next => rfl
  termination_by _ start n body _ _ _ _ => (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- `forRange` auxiliary bridge. -/
theorem FlatAlloc.stepForRangeAuxR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ (idx : RegName) (cur stop step : Nat) (body : List Stmt)
      (s : BlockState),
      Stmt.forRangeTraceSafeR R A.extent idx cur stop step body s →
      StmtList.FlattenOkR body → A.UndefShared s →
      stepForRangeAuxR R idx cur stop step (A.flattenStmts body)
          (A.flattenState s)
        = (stepForRangeAuxR R idx cur stop step body s).map A.flattenState
  | idx, cur, stop, step, body, s, hms, hok, hu => by
      rw [stepForRangeAuxR, stepForRangeAuxR]
      rw [Stmt.forRangeTraceSafeR] at hms
      split
      next => rfl
      next hz =>
        rw [ite_eq_right hz] at hms
        split
        next hlt =>
          rw [ite_eq_left hlt] at hms
          obtain ⟨hbody, hnext⟩ := hms
          have hset : (A.flattenState s).setReg idx .nat [] (Tile.scalar cur)
              = A.flattenState (s.setReg idx .nat [] (Tile.scalar cur)) :=
            (A.flattenState_setReg s idx .nat [] (Tile.scalar cur)).symm
          dsimp only
          rw [hset, A.stepStmtsR_flatten hd hcov R body
            (s.setReg idx .nat [] (Tile.scalar cur)) hbody hok hu]
          cases h1 : stepStmtsR R body (s.setReg idx .nat [] (Tile.scalar cur)) with
          | none => rfl
          | some s1 =>
              have hu1 : A.UndefShared s1 := by
                unfold FlatAlloc.UndefShared
                rw [stepStmtsR_undef R body _ s1 hok h1]
                exact hu
              rw [h1] at hnext
              replace hnext : Stmt.forRangeTraceSafeR R A.extent idx (cur + step)
                  stop step body s1 := hnext
              exact A.stepForRangeAuxR_flatten hd hcov R idx (cur + step) stop step
                body s1 hnext hok hu1
        next => rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

theorem FlatAlloc.stepForRangeIntAuxR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) :
    ∀ (idx : RegName) (cur stop : Int) (step : Nat) (body : List Stmt)
      (s : BlockState),
      Stmt.forRangeIntTraceSafeR R A.extent idx cur stop step body s →
      StmtList.FlattenOkR body → A.UndefShared s →
      stepForRangeIntAuxR R idx cur stop step (A.flattenStmts body)
          (A.flattenState s)
        = (stepForRangeIntAuxR R idx cur stop step body s).map A.flattenState
  | idx, cur, stop, step, body, s, hms, hok, hu => by
      rw [stepForRangeIntAuxR, stepForRangeIntAuxR]
      rw [Stmt.forRangeIntTraceSafeR] at hms
      split
      next => rfl
      next hz =>
        rw [ite_eq_right hz] at hms
        split
        next hlt =>
          rw [ite_eq_left hlt] at hms
          obtain ⟨hbody, hnext⟩ := hms
          have hset : (A.flattenState s).setReg idx .int [] (Tile.scalar cur)
              = A.flattenState (s.setReg idx .int [] (Tile.scalar cur)) :=
            (A.flattenState_setReg s idx .int [] (Tile.scalar cur)).symm
          dsimp only
          rw [hset, A.stepStmtsR_flatten hd hcov R body
            (s.setReg idx .int [] (Tile.scalar cur)) hbody hok hu]
          cases h1 : stepStmtsR R body (s.setReg idx .int [] (Tile.scalar cur)) with
          | none => rfl
          | some s1 =>
              have hu1 : A.UndefShared s1 := by
                unfold FlatAlloc.UndefShared
                rw [stepStmtsR_undef R body _ s1 hok h1]
                exact hu
              rw [h1] at hnext
              replace hnext : Stmt.forRangeIntTraceSafeR R A.extent idx (cur + step)
                  stop step body s1 := hnext
              exact A.stepForRangeIntAuxR_flatten hd hcov R idx (cur + step) stop step
                body s1 hnext hok hu1
        next => rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

theorem FlatAlloc.stepWhileAuxR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) (c : Op .bool []) (body : List Stmt)
    (n : Nat) (s : BlockState) (hms : Stmt.whileTraceSafeR R A.extent c body n s)
    (hc : c.FlattenOkR) (hok : StmtList.FlattenOkR body) (hu : A.UndefShared s) :
    stepWhileAuxR R (A.flattenOp c) (A.flattenStmts body) n (A.flattenState s)
      = (stepWhileAuxR R c body n s).map A.flattenState := by
  match n with
  | 0 => rw [stepWhileAuxR, stepWhileAuxR]; rfl
  | n + 1 =>
      rw [stepWhileAuxR, stepWhileAuxR]
      dsimp only
      rw [Stmt.whileTraceSafeR] at hms
      obtain ⟨hmsc, hms⟩ := hms
      rw [show evalOpR R (A.flattenOp c) (A.flattenState s) = evalOpR R c s from by
          rw [A.evalOpR_flatten hd hcov R c s hmsc hc hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOpR R c s with
      | none => rfl
      | some vc =>
          simp only [h1] at hms ⊢
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at hms
            rw [ite_eq_left hb, ite_eq_left hb, A.stepStmtsR_flatten hd hcov R body s hms.1 hok hu]
            have hnext := hms.2
            cases h2 : stepStmtsR R body s with
            | none => rfl
            | some s1 =>
                have hu1 : A.UndefShared s1 := by
                  unfold FlatAlloc.UndefShared
                  rw [stepStmtsR_undef R body _ s1 hok h2]
                  exact hu
                simp only [h2] at hnext
                exact A.stepWhileAuxR_flatten hd hcov R c body n s1 hnext hc hok hu1
          · rw [ite_eq_right hb, ite_eq_right hb]
            rfl
  termination_by (sizeOf body, n)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-- **The flat-memory bridge under `R`**, on the `R` fragment `FlattenOkR`
(`FlattenOk` minus the `∀`-state no-underflow `ptrSub` conjunct — underflow
is discharged per trace by `Op.SafeAtR`): running the translated kernel under
`execR R` on the flattened state is the flattening of the source `execR R`
run. Every region-model rounding-surface theorem transports along this
equation to a single flat address space. -/
theorem FlatAlloc.execR_flattenR (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) (k : Kernel)
    (s : BlockState) (hms : k.TraceSafeR R A.extent s) (hok : k.FlattenOkR)
    (hu : A.UndefShared s) (hv : k.ShapesValid) :
    execR R (A.flattenKernel k) (A.flattenState s)
      = (execR R k s).map A.flattenState := by
  have hv' : (A.flattenKernel k).ShapesValid := A.shapesValid_flattenStmts k.body hv
  rw [execR_of_shapesValid R hv', execR_of_shapesValid R hv]
  exact A.stepStmtsR_flatten hd hcov R k.body s hms hok hu

/-- **The flat-memory bridge under `R`** on the exact fragment `FlattenOk`
(a corollary of `execR_flattenR` via `Kernel.FlattenOk.toR`): running the
translated kernel under `execR R` on the flattened state is the flattening
of the source `execR R` run. Every region-model rounding-surface theorem
transports along this equation to a single flat address space. -/
theorem FlatAlloc.execR_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (R : MachineModel) (k : Kernel)
    (s : BlockState) (hms : k.TraceSafeR R A.extent s) (hok : k.FlattenOk)
    (hu : A.UndefShared s) (hv : k.ShapesValid) :
    execR R (A.flattenKernel k) (A.flattenState s)
      = (execR R k s).map A.flattenState :=
  A.execR_flattenR hd hcov R k s hms hok.toR hu hv

/-- The flat image's memory is determined by the source memory: states that
agree cell-for-cell flatten to states that agree cell-for-cell. -/
theorem FlatAlloc.flattenState_mem_congr (A : FlatAlloc) {s t : BlockState}
    (h : ∀ r o, s.mem r o = t.mem r o) (r' : RegionName) (o' : Nat) :
    (A.flattenState s).mem r' o' = (A.flattenState t).mem r' o' := by
  show (if r' = A.flat then A.readFlat s o' else MemCell.real 0)
    = (if r' = A.flat then A.readFlat t o' else MemCell.real 0)
  by_cases hr : r' = A.flat
  · rw [ite_eq_left hr, ite_eq_left hr]
    unfold FlatAlloc.readFlat
    cases A.decode o' with
    | none => rfl
    | some p => exact congrArg A.trCell (h p.1 p.2)
  · rw [ite_eq_right hr, ite_eq_right hr]

end VeriTile.Triton
