/-
VeriTile.Triton.Semantics.BlockPtrEval

`evalOp` reduction lemmas for block-pointer construction / advance / load.

These are the block-pointer companions of the `@[simp] evalOp_*` family in
`EvalOp.lean`. They give the value of:

* `makeBlockPtrDynOffsets` (the `tl.make_block_ptr` with dynamic per-axis
  offsets) — `makeBlockPtr2_eval`;
* `advanceBlockPtr` (`tl.advance`) — `advanceBlockPtr_eval`;
* a no-boundary-check block-pointer real load — `load_blockPtr_none_real`,
  plus the zero-row-offset (`load_blockPtr_K_eval`) and `[rowOff, 0]`-advanced
  (`load_blockPtr_Q_eval`) specializations that resolve to a per-lane `readMem`
  at the contiguous address `base + row · strideT + col · strideS`.

The address/`inBounds` index lemmas they rely on live in
`Core/Types.lean` + `Core/Shape.lean` (`address_2d_offsets`, `inBounds_nil_*`,
`advance_2d_offsets`, the `blockPtr_*_index` forms).
-/

import VeriTile.Triton.Semantics.EvalOp

namespace VeriTile.Triton

open VeriTile.Triton

/-- **`makeBlockPtrDynOffsets` eval** (`tl.make_block_ptr` with dynamic offsets):
evaluates the base-offset op and each offset op, building a constant tile of the
resulting `BlockPtr`. -/
theorem makeBlockPtr2_eval (region : RegionName) (baseOffset : Op .nat [])
    (parentShape : List Nat) (blockShape : TileShape)
    (strides : List Nat) (offsets : List (Op .nat [])) (s : BlockState) :
    evalOp (.makeBlockPtrDynOffsets region baseOffset parentShape blockShape strides offsets) s
      = (do
          let base ← evalOp baseOffset s
          let offs ← offsets.mapM (fun off => do
            let v ← evalOp off s
            some (v.data PUnit.unit))
          some ⟨fun _ =>
            { region := region
            , baseOffset := (base.data PUnit.unit : Int)
            , parentShape := parentShape
            , blockShape := blockShape
            , strides := strides.map (Nat.cast : Nat → Int)
            , offsets := offs.map (Nat.cast : Nat → Int) }⟩) := by
  simp [evalOp]

/-- **`makeBlockPtrDynMetadata` eval**: the base, the strides and the offsets
are signed scalar expressions, evaluated in source order. -/
theorem makeBlockPtrDynMetadata_eval (region : RegionName) (baseOffset : Op .int [])
    (parentShape : List Nat) (blockShape : TileShape)
    (strides offsets : List (Op .int [])) (s : BlockState) :
    evalOp (.makeBlockPtrDynMetadata region baseOffset parentShape blockShape strides offsets) s
      = (do
          let base ← evalOp baseOffset s
          let strides ← strides.mapM (fun stride => do
            let v ← evalOp stride s
            some (v.data PUnit.unit))
          let offs ← offsets.mapM (fun off => do
            let v ← evalOp off s
            some (v.data PUnit.unit))
          some ⟨fun _ =>
            { region := region
            , baseOffset := base.data PUnit.unit
            , parentShape := parentShape
            , blockShape := blockShape
            , strides := strides
            , offsets := offs }⟩) := by
  simp [evalOp]

/-- **`makeBlockPtrDynShape` eval**: the base, the parent extents, the
strides and the offsets are signed scalar expressions, evaluated in source order. -/
theorem makeBlockPtrDynShape_eval (region : RegionName) (baseOffset : Op .int [])
    (parentShape : List (Op .int [])) (blockShape : TileShape)
    (strides offsets : List (Op .int [])) (s : BlockState) :
    evalOp (.makeBlockPtrDynShape region baseOffset parentShape blockShape strides offsets) s
      = (do
          let base ← evalOp baseOffset s
          let parentShape ← parentShape.mapM (fun extent => do
            let v ← evalOp extent s
            some (v.data PUnit.unit))
          let strides ← strides.mapM (fun stride => do
            let v ← evalOp stride s
            some (v.data PUnit.unit))
          let offs ← offsets.mapM (fun off => do
            let v ← evalOp off s
            some (v.data PUnit.unit))
          some ⟨fun _ =>
            { region := region
            , baseOffset := base.data PUnit.unit
            , parentShape := parentShape.map Int.toNat
            , blockShape := blockShape
            , strides := strides
            , offsets := offs }⟩) := by
  simp [evalOp]

/-- **`advanceBlockPtr` eval** (`tl.advance`): advances every lane's `BlockPtr`
by `deltas` (per-axis offset add). -/
@[simp] theorem advanceBlockPtr_eval {shape : TileShape}
    (ptr : Op .blockPtr shape) (deltas : List Int) (s : BlockState) :
    evalOp (.advanceBlockPtr ptr deltas) s
      = (do
          let p ← evalOp ptr s
          some ⟨fun i => (p.data i).advance deltas⟩) := by
  simp [evalOp]

/-- Dynamic advancement evaluates the signed coordinates before changing any
pointer metadata; a missing coordinate causes evaluation to fail. -/
@[simp] theorem advanceBlockPtrDyn_eval {shape : TileShape}
    (ptr : Op .blockPtr shape) (deltas : List (Op .int [])) (s : BlockState) :
    evalOp (.advanceBlockPtrDyn ptr deltas) s = (do
      let p ← evalOp ptr s
      let ds ← deltas.mapM (fun delta => do
        let v ← evalOp delta s
        some (v.data PUnit.unit))
      some ⟨fun i => (p.data i).advance ds⟩) := by simp [evalOp]

/-- Constant dynamic coordinates recover the existing static operation. -/
theorem advanceBlockPtrDyn_constants {shape : TileShape}
    (ptr : Op .blockPtr shape) (deltas : List Int) (s : BlockState) :
    evalOp (.advanceBlockPtrDyn ptr (deltas.map Op.constInt)) s =
      evalOp (.advanceBlockPtr ptr deltas) s := by
  have h : (deltas.map Op.constInt).mapM (fun delta => do
      let v ← evalOp delta s
      some (v.data PUnit.unit)) = some deltas := by
    induction deltas with
    | nil => rfl
    | cons d ds ih =>
        have hc : evalOp (.constInt d) s = some (Tile.scalar d) := by simp [evalOp]
        simp only [List.map_cons, List.mapM_cons, hc, Option.bind_some, Tile.scalar, ih]
        rfl
  simp only [advanceBlockPtrDyn_eval, advanceBlockPtr_eval, h]
  cases evalOp ptr s <;> rfl

/-- **No-boundary-check block-ptr real load.** With an empty `boundary_check`
list, `inBounds` is vacuously `true`, so an unmasked `.real` block-pointer load
whose lanes are all at positions inside the tensor's start reads `readMem` at
each lane's position `bp.address (indexToList …)`. -/
theorem load_blockPtr_none_real {shape : TileShape}
    (ptrOp : Op .blockPtr shape) (s : BlockState) (ptrs : Tile .blockPtr shape)
    (hp : evalOp ptrOp s = some ptrs)
    (hvalid : ∀ i, 0 ≤ (ptrs.data i).address (TileShape.indexToList shape i)) :
    evalOp (.load .real (.blockPtr ptrOp []) .none) s
      = some ⟨fun i =>
          (s.readMem (ptrs.data i).region
            ((ptrs.data i).address (TileShape.indexToList shape i)).toNat)⟩ := by
  have hv : ptrs.blockLanesValid [] (fun _ => true) = true :=
    (Tile.blockLanesValid_iff _ _ _).2 fun i _ _ => hvalid i
  simp only [evalOp, hp, Option.bind_eq_bind, Option.bind_some, Option.pure_def, hv, ite_true]
  refine congrArg some ?_
  ext i
  simp only [BlockPtr.inBounds_nil_checkedAxes, ite_true, BlockState.readMemValue_real]

/-- A no-boundary-check block-ptr load with a lane before the tensor has no
value. -/
theorem load_blockPtr_none_below {shape : TileShape} {dtype : TileDType}
    (ptrOp : Op .blockPtr shape) (s : BlockState) (ptrs : Tile .blockPtr shape)
    (hp : evalOp ptrOp s = some ptrs) (i : TileIndex shape)
    (hbelow : (ptrs.data i).address (TileShape.indexToList shape i) < 0) :
    evalOp (.load dtype (.blockPtr ptrOp []) .none) s = none := by
  have hv : ptrs.blockLanesValid [] (fun _ => true) = false := by
    cases h : ptrs.blockLanesValid [] (fun _ => true) with
    | false => rfl
    | true =>
        have := (Tile.blockLanesValid_iff _ _ _).1 h i rfl
          (BlockPtr.inBounds_nil_checkedAxes _ _)
        omega
  simp [evalOp, hp, hv]

/-- **2D block-ptr load at natural offsets.** A no-boundary-check `.real` load
of a 2D block pointer whose base, strides and offsets are natural numbers reads
`readMem` at `base + (rowOff + i)·strideT + (colOff + j)·strideS`. -/
theorem load_blockPtr_nat_eval
    (region : RegionName) (base rows cols BT BS strideT strideS rowOff colOff : Nat)
    (ptrOp : Op .blockPtr [BT, BS]) (s : BlockState)
    (hp : evalOp ptrOp s = some
      ⟨fun _ : TileIndex [BT, BS] =>
        { region := region, baseOffset := base, parentShape := [rows, cols],
          blockShape := [BT, BS], strides := [strideT, strideS],
          offsets := [rowOff, colOff] }⟩) :
    evalOp (.load .real (.blockPtr ptrOp []) .none) s
      = some ⟨fun idx : TileIndex [BT, BS] =>
          (s.readMem region
            (base + (rowOff + idx.1.val) * strideT + (colOff + idx.2.1.val) * strideS))⟩ := by
  have haddr : ∀ idx : TileIndex [BT, BS],
      BlockPtr.address
        { region := region, baseOffset := base, parentShape := [rows, cols],
          blockShape := [BT, BS], strides := [strideT, strideS],
          offsets := [rowOff, colOff] }
        (TileShape.indexToList [BT, BS] idx) =
        ((base + (rowOff + idx.1.val) * strideT + (colOff + idx.2.1.val) * strideS : Nat) : Int) := by
    intro idx
    rw [TileShape.blockPtr_address_2d_offsets_index]
    push_cast
    ring
  rw [load_blockPtr_none_real ptrOp s _ hp (fun idx => by
    show 0 ≤ BlockPtr.address _ _
    rw [haddr idx]; exact Int.natCast_nonneg _)]
  refine congrArg some ?_
  ext idx
  show s.readMem region (BlockPtr.address _ _).toNat = _
  rw [haddr idx, Int.toNat_natCast]

/-- **Zero-row-offset block-ptr load**: the `K`-style load (key tile, no row
advance yet). -/
theorem load_blockPtr_K_eval
    (region : RegionName) (base rows cols BT BS strideT strideS colOff : Nat)
    (ptrOp : Op .blockPtr [BT, BS]) (s : BlockState)
    (hp : evalOp ptrOp s = some
      ⟨fun _ : TileIndex [BT, BS] =>
        { region := region, baseOffset := base, parentShape := [rows, cols],
          blockShape := [BT, BS], strides := [strideT, strideS],
          offsets := [0, colOff] }⟩) :
    evalOp (.load .real (.blockPtr ptrOp []) .none) s
      = some ⟨fun idx : TileIndex [BT, BS] =>
          (s.readMem region
            (base + idx.1.val * strideT + (colOff + idx.2.1.val) * strideS))⟩ := by
  have h := load_blockPtr_nat_eval region base rows cols BT BS strideT strideS 0 colOff
    ptrOp s (by simpa using hp)
  simpa using h

/-- **`[rowOff, 0]`-advanced block-ptr load**: the `Q`-style row-advanced load. -/
theorem load_blockPtr_Q_eval
    (region : RegionName) (base rows cols BT BS strideT strideS rowOff : Nat)
    (ptrOp : Op .blockPtr [BT, BS]) (s : BlockState)
    (hp : evalOp ptrOp s = some
      ⟨fun _ : TileIndex [BT, BS] =>
        { region := region, baseOffset := base, parentShape := [rows, cols],
          blockShape := [BT, BS], strides := [strideT, strideS],
          offsets := [rowOff, 0] }⟩) :
    evalOp (.load .real (.blockPtr ptrOp []) .none) s
      = some ⟨fun idx : TileIndex [BT, BS] =>
          (s.readMem region
            (base + (rowOff + idx.1.val) * strideT + idx.2.1.val * strideS))⟩ := by
  have h := load_blockPtr_nat_eval region base rows cols BT BS strideT strideS rowOff 0
    ptrOp s (by simpa using hp)
  simpa using h

end VeriTile.Triton
