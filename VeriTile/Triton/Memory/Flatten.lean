/-
VeriTile.Triton.Memory.Flatten

Flat-memory bridge (stage 2 of the address-layout realism roadmap in
`documents/GpuMemoryModel.md`).

The operational model addresses memory as `(RegionName, Nat)` with a total
`mem : RegionName → Nat → MemCell`; distinct tensors live in distinct regions,
so non-aliasing holds *by construction*. Real kernels receive raw pointers
into one flat address space. This file closes that gap without re-proving any
kernel: a `FlatAlloc` places finitely many regions at disjoint base offsets
inside one designated flat region, and the bridge theorems show that the
*translated* kernel (every region access rewritten to `flat` + shifted
offsets) run on the *flattened* state steps to the flattened result. Every
region-model theorem then transports to a flat-memory corollary.

Design notes:

- Pointer and block-pointer values are first-class (`TileCarrier .ptr =
  RegionName × Nat`, `TileCarrier .blockPtr = BlockPtr`) and can sit in
  registers and memory cells, so flattening translates *values* as well as
  syntax: `(r, o) ↦ (flat, base r + o)` and a `BlockPtr` shifts its
  `baseOffset` into the flat interval of its region. On the four float
  channels and `.int`/`.nat`/`.bool` the value translation is the identity.

- The in-bounds side conditions come from the #48 memory-safety layer
  (`RegionBounds`, `Op.MemorySafe`, `MemAccess.ActiveAddressSafe` in
  `VeriTile.Triton.Memory.Bounds`): the allocation's `extent` *is* a
  `RegionBounds`, and active-lane addresses below the extent are exactly
  what keeps the flat images of distinct regions from colliding.

- A masked-off lane reads `s.undef region address`, and its address is *not*
  bounded by the safety contracts, so in the flat space it may fall on another
  region. The bridge therefore takes states whose undefined values depend on
  the flat address alone (`UndefShared`). Every choice of undefined values in
  the flat space comes from such a state.
-/

import VeriTile.Triton.Core
import VeriTile.Triton.Semantics
import VeriTile.Triton.Memory.Bounds

namespace VeriTile.Triton

/-! ## Allocation -/

/-- An allocation of finitely many named regions into one flat address
space: region `r` occupies the interval `[base r, base r + extent r)` of the
designated `flat` region. `extent` doubles as the #48 `RegionBounds` map used
for the in-bounds side conditions. -/
structure FlatAlloc where
  /-- The single region every translated access lands in. -/
  flat : RegionName
  /-- Finite support: the regions the kernel may touch. -/
  regions : List RegionName
  /-- Base offset of each region inside `flat`. -/
  base : RegionName → Nat
  /-- Capacity of each region (also the `RegionBounds` for #48 contracts). -/
  extent : RegionBounds

namespace FlatAlloc

variable (A : FlatAlloc)

/-- Flat address of `(r, o)`. -/
def addr (r : RegionName) (o : Nat) : Nat := A.base r + o

/-- The allocated intervals of distinct listed regions do not overlap. -/
def Disjoint : Prop :=
  ∀ r ∈ A.regions, ∀ r' ∈ A.regions, r ≠ r' →
    A.base r + A.extent r ≤ A.base r' ∨ A.base r' + A.extent r' ≤ A.base r

/-- Decode a flat offset back to the unique listed region covering it. -/
def decode (o' : Nat) : Option (RegionName × Nat) :=
  (A.regions.find? fun r =>
    decide (A.base r ≤ o' ∧ o' < A.base r + A.extent r)).map
    fun r => (r, o' - A.base r)

/-- Under disjointness, decoding the flat address of an in-bounds `(r, o)`
recovers `(r, o)`. -/
theorem decode_addr (hd : A.Disjoint) {r : RegionName} (hr : r ∈ A.regions)
    {o : Nat} (ho : o < A.extent r) :
    A.decode (A.addr r o) = some (r, o) := by
  unfold decode addr
  have hex : ∃ x ∈ A.regions,
      (fun r' => decide (A.base r' ≤ A.base r + o ∧
        A.base r + o < A.base r' + A.extent r')) x = true :=
    ⟨r, hr, by simp; omega⟩
  obtain ⟨r', hfind⟩ := Option.isSome_iff_exists.mp
    (List.find?_isSome.mpr hex)
  have hr' : r' ∈ A.regions := List.mem_of_find?_eq_some hfind
  have hpred := List.find?_some hfind
  simp only [decide_eq_true_eq] at hpred
  have hrr : r' = r := by
    by_contra hne
    rcases hd r' hr' r hr hne with h | h <;> omega
  subst hrr
  rw [hfind]
  simp

/-! ## Value translation

Pointer-shaped values are relocated into the flat region; every other carrier
is untouched. -/

/-- Translate one carrier value: `.ptr` pairs and `.blockPtr` records move to
the flat region; all data channels are the identity. -/
def trCarrier : (d : TileDType) → TileCarrier d → TileCarrier d
  | .real, v => v
  | .fp32, v => v
  | .fp16, v => v
  | .bf16, v => v
  | .f8e4, v => v
  | .f8e5, v => v
  | .int,  v => v
  | .nat,  v => v
  | .bool, v => v
  | .ptr,  p => (A.flat, (A.base p.1 : Int) + p.2)
  | .blockPtr, bp =>
      { bp with region := A.flat, baseOffset := (A.base bp.region : Int) + bp.baseOffset }

/-- Translate a memory cell (keeps the dtype tag). -/
def trCell : MemCell → MemCell
  | ⟨d, v⟩ => ⟨d, A.trCarrier d v⟩

/-- Translate a tile pointwise. -/
def trTile {d : TileDType} {sh : TileShape} (t : Tile d sh) : Tile d sh :=
  ⟨fun i => A.trCarrier d (t.data i)⟩

/-- Translate a register file pointwise. -/
def trRegs (regs : RegFile) : RegFile :=
  fun d sh n => (regs d sh n).map A.trTile

/-! ## State flattening -/

/-- One flat cell: decode the offset and read the translated source cell
(default cell outside every allocated interval). -/
noncomputable def readFlat (s : BlockState) (o' : Nat) : MemCell :=
  match A.decode o' with
  | some (r, o) => A.trCell (s.mem r o)
  | none => MemCell.real 0

/-- The flattened state: all listed regions' cells are laid out inside `flat`
at their allocated intervals (values translated); every other flat offset and
every other region reads as the default cell. Registers are translated
pointwise; `pids`/`numPids` are preserved. An undefined lane keeps its value at
the shifted address when `UndefShared` holds. -/
noncomputable def flattenState (s : BlockState) : BlockState where
  mem := fun r' o' => if r' = A.flat then A.readFlat s o' else MemCell.real 0
  regs := A.trRegs s.regs
  pids := s.pids
  undef := fun _ address => s.undef A.flat (address - A.base A.flat)
  poison := s.poison
  numPids := s.numPids

/-- Reading the flat image of an in-bounds `(r, o)` sees the translated
source cell. -/
theorem flattenState_mem_addr (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r) :
    (A.flattenState s).mem A.flat (A.addr r o) = A.trCell (s.mem r o) := by
  show (if A.flat = A.flat then A.readFlat s (A.addr r o) else MemCell.real 0)
      = A.trCell (s.mem r o)
  rw [ite_eq_left rfl]
  unfold readFlat
  rw [A.decode_addr hd hr ho]

/-- The value of an undefined lane depends on its flat address alone: two names
of one address give one value. A state like this exists for every choice of
undefined values in the flat space. -/
def UndefShared (s : BlockState) : Prop :=
  ∀ (r r' : RegionName) (z z' : Int),
    (A.base r : Int) + z = A.base r' + z' → s.undef r z = s.undef r' z'

/-- Every choice `g` of undefined values in the flat space is the choice of a
flattened state, so a statement about all `UndefShared` states covers it. -/
theorem undefShared_of_flat (s : BlockState) (g : Int → Ext) :
    let t := { s with undef := fun r z => g (A.base r + z) }
    A.UndefShared t ∧ (A.flattenState t).undef A.flat = g :=
  ⟨fun _ _ _ _ h => congrArg g h, funext fun z => congrArg g (by omega)⟩

/-- States whose undefined lanes are zero satisfy `UndefShared`. -/
theorem undefShared_of_zero {s : BlockState} (h : s.undef = fun _ _ => 0) :
    A.UndefShared s := fun _ _ _ _ _ => by simp only [h]

theorem flattenState_undef {s : BlockState} (hu : A.UndefShared s) (r : RegionName)
    {z z' : Int} (h : z' = A.base r + z) :
    (A.flattenState s).undef A.flat z' = s.undef r z :=
  hu _ _ _ _ (by rw [h]; omega)

/-- A poison lane does not depend on an address, so it keeps its integer. -/
@[simp] theorem flattenState_toSignedInt (s : BlockState) (width : Nat) {shape : TileShape}
    (i : TileIndex shape) (x : Ext) :
    (A.flattenState s).toSignedInt width i x = s.toSignedInt width i x := rfl

@[simp] theorem flattenState_shiftLane (s : BlockState) (t : IntType) (left : Bool)
    {shape : TileShape} (i : TileIndex shape) (x count : Int) :
    (A.flattenState s).shiftLane t left i x count = s.shiftLane t left i x count := rfl

@[simp] theorem flattenState_toUnsignedInt (s : BlockState) (width : Nat) {shape : TileShape}
    (i : TileIndex shape) (x : Ext) :
    (A.flattenState s).toUnsignedInt width i x = s.toUnsignedInt width i x := rfl

/-- An undefined lane has the same value at the shifted address. -/
theorem flattenState_unspecifiedValue {s : BlockState} (hu : A.UndefShared s)
    {d : TileDType} (hdt : d ≠ .ptr ∧ d ≠ .blockPtr) (r : RegionName)
    {z z' : Int} (h : z' = A.base r + z) {type : Option IntType} :
    (A.flattenState s).unspecifiedValue d A.flat z' type
      = A.trCarrier d (s.unspecifiedValue d r z type) := by
  cases d
  all_goals first
    | exact absurd rfl hdt.1
    | exact absurd rfl hdt.2
    | simp only [BlockState.unspecifiedValue, A.flattenState_undef hu r h]; rfl

/-- Padding has the same value at the shifted address. -/
theorem flattenState_paddingValue {s : BlockState} (hu : A.UndefShared s)
    {d : TileDType} (hdt : d ≠ .ptr ∧ d ≠ .blockPtr) (padding : PaddingOption)
    (r : RegionName) {z z' : Int} (h : z' = A.base r + z) :
    (A.flattenState s).paddingValue d padding A.flat z'
      = A.trCarrier d (s.paddingValue d padding r z) := by
  cases padding with
  | unspecified => exact A.flattenState_unspecifiedValue hu hdt r h (type := none)
  | unspecifiedInt type => exact A.flattenState_unspecifiedValue hu hdt r h (type := some type)
  | zero | nan =>
      cases d
      all_goals first
        | exact absurd rfl hdt.1
        | exact absurd rfl hdt.2
        | rfl
        | exact A.flattenState_unspecifiedValue (d := .int) hu (by decide) r h (type := none)
        | exact A.flattenState_unspecifiedValue (d := .nat) hu (by decide) r h (type := none)
        | exact A.flattenState_unspecifiedValue (d := .bool) hu (by decide) r h (type := none)

/-! ## Syntax translation -/

/-- Broadcast shape for adding a scalar base offset onto a `sh`-shaped
offset tile. -/
def shiftBroadcast : (sh : TileShape) → Broadcast [] sh sh
  | [] => .nil
  | _ :: _ => .scalarL

set_option maxHeartbeats 1600000 in
/-- Translate an `Op`: direct-region loads land in `flat` with shifted
offsets, pointer/block-pointer constructors relocate their region argument,
and everything else is a congruence. -/
def flattenOp (A : FlatAlloc) :
    {d : TileDType} → {sh : TileShape} → Op d sh → Op d sh
  | _, _, .const x => .const x
  | _, _, .constFloat dt x => .constFloat dt x
  | _, _, .constNat n => .constNat n
  | _, _, .constInt n => .constInt n
  | _, _, .constBool b => .constBool b
  | _, _, .negInf => .negInf
  | _, _, .programId ax => .programId ax
  | _, _, .numPrograms ax => .numPrograms ax
  | _, _, .ref d sh n => .ref d sh n
  | _, _, .arange n => .arange n
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3 =>
      .philox4x32 cfg plan field (A.flattenOp seed)
        (A.flattenOp c0) (A.flattenOp c1) (A.flattenOp c2) (A.flattenOp c3)
  | _, _, .uniform32 word => .uniform32 (A.flattenOp word)
  | _, _, .rand cfg seed offsets => .rand cfg (A.flattenOp seed) (A.flattenOp offsets)
  | _, _, .randTensor cfg seed offsets => .randTensor cfg (A.flattenOp seed) (A.flattenOp offsets)
  | _, _, .broadcast e sh => .broadcast (A.flattenOp e) sh
  | _, _, .full sh e => .full sh (A.flattenOp e)
  | _, _, .withPrecision dtype precision a => .withPrecision dtype precision (A.flattenOp a)
  | _, _, .castFloat src dst a => .castFloat src dst (A.flattenOp a)
  | _, _, .castFloatTowardZero src dst a => .castFloatTowardZero src dst (A.flattenOp a)
  | _, _, .negFloat dtype a => .negFloat dtype (A.flattenOp a)
  | _, _, .absFloat dtype a => .absFloat dtype (A.flattenOp a)
  | _, _, .floatToInt precision src width a => .floatToInt precision src width (A.flattenOp a)
  | _, _, .floatToNat precision src width a => .floatToNat precision src width (A.flattenOp a)
  | _, _, .castNatToInt a => .castNatToInt (A.flattenOp a)
  | _, _, .castIntToNat a => .castIntToNat (A.flattenOp a)
  | _, _, .castRealToInt8 a => .castRealToInt8 (A.flattenOp a)
  | _, _, .decodeFloat8E5 dst a => .decodeFloat8E5 dst (A.flattenOp a)
  | _, _, .add nd bc a b => .add nd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .sub nd bc a b => .sub nd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .mul nd bc a b => .mul nd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .div nd bc a b => .div nd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .divRN bc a b => .divRN bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .floorDiv id bc a b => .floorDiv id bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .mod id bc a b => .mod id bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .bitAnd bc a b => .bitAnd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .bitOr bc a b => .bitOr bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .bitXor bc a b => .bitXor bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .shiftLeft bc a b => .shiftLeft bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .shiftIn t left bc a b => .shiftIn t left bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .shiftRight bc a b => .shiftRight bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .exp a => .exp (A.flattenOp a)
  | _, _, .libdeviceExp a => .libdeviceExp (A.flattenOp a)
  | _, _, .libdeviceLog a => .libdeviceLog (A.flattenOp a)
  | _, _, .libdeviceExpm1 a => .libdeviceExpm1 (A.flattenOp a)
  | _, _, .libdeviceTanh a => .libdeviceTanh (A.flattenOp a)
  | _, _, .libdeviceLog1p a => .libdeviceLog1p (A.flattenOp a)
  | _, _, .exp2 a => .exp2 (A.flattenOp a)
  | _, _, .log a => .log (A.flattenOp a)
  | _, _, .log2 a => .log2 (A.flattenOp a)
  | _, _, .sigmoid a => .sigmoid (A.flattenOp a)
  | _, _, .sqrt a => .sqrt (A.flattenOp a)
  | _, _, .sqrtRN a => .sqrtRN (A.flattenOp a)
  | _, _, .rsqrt a => .rsqrt (A.flattenOp a)
  | _, _, .libdeviceRsqrt a => .libdeviceRsqrt (A.flattenOp a)
  | _, _, .tanh a => .tanh (A.flattenOp a)
  | _, _, .sin a => .sin (A.flattenOp a)
  | _, _, .cos a => .cos (A.flattenOp a)
  | _, _, .tan a => .tan (A.flattenOp a)
  | _, _, .atan a => .atan (A.flattenOp a)
  | _, _, .cosh a => .cosh (A.flattenOp a)
  | _, _, .sinh a => .sinh (A.flattenOp a)
  | _, _, .erf a => .erf (A.flattenOp a)
  | _, _, .minPosInf a => .minPosInf (A.flattenOp a)
  | _, _, .lt cd bc a b => .lt cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .le cd bc a b => .le cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .eq cd bc a b => .eq cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .gt cd bc a b => .gt cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .ge cd bc a b => .ge cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .ne cd bc a b => .ne cd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .boolAnd bc a b => .boolAnd bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .boolOr bc a b => .boolOr bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .boolNot a => .boolNot (A.flattenOp a)
  | _, _, .max2 bc a b => .max2 bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .maximumFloat dtype bc a b => .maximumFloat dtype bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .minimumFloat dtype bc a b => .minimumFloat dtype bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .pow bc a b => .pow bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .libdevicePowi bc a b => .libdevicePowi bc (A.flattenOp a) (A.flattenOp b)
  | _, _, .where c a b => .where (A.flattenOp c) (A.flattenOp a) (A.flattenOp b)
  | _, _, .ite c a b => .ite (A.flattenOp c) (A.flattenOp a) (A.flattenOp b)
  | _, _, .natRequire c a => .natRequire (A.flattenOp c) (A.flattenOp a)
  | _, _, .intRequire c a => .intRequire (A.flattenOp c) (A.flattenOp a)
  | _, _, .natFit t a => .natFit t (A.flattenOp a)
  | _, _, .intFit t a => .intFit t (A.flattenOp a)
  | _, _, .reduceMin ax kd a => .reduceMin ax kd (A.flattenOp a)
  | _, _, .reduceMax ax kd a => .reduceMax ax kd (A.flattenOp a)
  | _, _, .reduceMaxNat ax kd a => .reduceMaxNat ax kd (A.flattenOp a)
  | _, _, .reduceMaxInt ax kd a => .reduceMaxInt ax kd (A.flattenOp a)
  | _, _, .reduceSumInt ax kd a => .reduceSumInt ax kd (A.flattenOp a)
  | _, _, .reduceSum ax kd a => .reduceSum ax kd (A.flattenOp a)
  | _, _, .reduceSumBool ax kd a => .reduceSumBool ax kd (A.flattenOp a)
  | _, _, .reduceBitNat bitOp ax kd a => .reduceBitNat bitOp ax kd (A.flattenOp a)
  | _, _, .reduceSumTyped dtype ax kd a => .reduceSumTyped dtype ax kd (A.flattenOp a)
  | _, _, .reduceMaxTyped dtype ax kd a => .reduceMaxTyped dtype ax kd (A.flattenOp a)
  | _, _, .scan op ax dir a => .scan op ax dir (A.flattenOp a)
  | _, _, .scanInt op ax dir a => .scanInt op ax dir (A.flattenOp a)
  | _, _, .argMax ax a => .argMax ax (A.flattenOp a)
  | _, _, .argMaxInt ax a => .argMaxInt ax (A.flattenOp a)
  | _, _, .argMaxTyped dtype ax a p => .argMaxTyped dtype ax (A.flattenOp a) p
  | _, _, .indexedMaxValue dtype ax a => .indexedMaxValue dtype ax (A.flattenOp a)
  | _, _, .argMin ax a => .argMin ax (A.flattenOp a)
  | _, _, .sort ax a => .sort ax (A.flattenOp a)
  | _, _, .bitonicMerge descending ax a => .bitonicMerge descending ax (A.flattenOp a)
  | _, _, .sortInt ax a => .sortInt ax (A.flattenOp a)
  | _, _, .bitonicMergeInt descending ax a => .bitonicMergeInt descending ax (A.flattenOp a)
  | _, _, .dot (options := options) a b =>
      .dot (options := options) (A.flattenOp a) (A.flattenOp b)
  | _, _, .dotTyped left right out a b options =>
      .dotTyped left right out (A.flattenOp a) (A.flattenOp b) options
  | _, _, .dotAcc left right out a b acc options =>
      .dotAcc left right out (A.flattenOp a) (A.flattenOp b) (A.flattenOp acc) options
  | _, _, .dotInt (options := options) a b =>
      .dotInt (options := options) (A.flattenOp a) (A.flattenOp b)
  | _, _, .transpose a => .transpose (A.flattenOp a)
  | _, _, .reshape outSh a => .reshape outSh (A.flattenOp a)
  | _, _, .remap outSh f a => .remap outSh f (A.flattenOp a)
  | _, _, .join a b => .join (A.flattenOp a) (A.flattenOp b)
  | _, _, .gather outSh f a b => .gather outSh f (A.flattenOp a) (A.flattenOp b)
  | _, _, .split side a => .split side (A.flattenOp a)
  | _, _, .expandDim ax a => .expandDim ax (A.flattenOp a)
  | _, _, .ptrBase r =>
      .ptrAdd .nil (.ptrBase A.flat) (.constNat (A.base (Region.cast r)))
  | _, _, .ptrAdd bc p o => .ptrAdd bc (A.flattenOp p) (A.flattenOp o)
  | _, _, .ptrAddInt bc p o => .ptrAddInt bc (A.flattenOp p) (A.flattenOp o)
  | _, _, .ptrSub bc p o => .ptrSub bc (A.flattenOp p) (A.flattenOp o)
  | _, _, .makeBlockPtr r bo ps bs strides offs =>
      .makeBlockPtr A.flat (A.addr (Region.cast r) bo) ps bs strides offs
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs =>
      .makeBlockPtrDyn A.flat
        (.add .nat .nil (.constNat (A.base r)) (A.flattenOp bo)) ps bs strides offs
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs =>
      .makeBlockPtrDynOffsets A.flat
        (.add .nat .nil (.constNat (A.base r)) (A.flattenOp bo)) ps bs strides
        (offs.attach.map fun ⟨o, _⟩ => A.flattenOp o)
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs =>
      .makeBlockPtrDynMetadata A.flat
        (.add .int .nil (.constInt (A.base r)) (A.flattenOp bo)) ps bs
        (strides.attach.map fun ⟨stride,_⟩ => A.flattenOp stride)
        (offs.attach.map fun ⟨off,_⟩ => A.flattenOp off)
  | _, _, .makeBlockPtrDynShape r bo ps bs strides offs =>
      .makeBlockPtrDynShape A.flat
        (.add .int .nil (.constInt (A.base r)) (A.flattenOp bo))
        (ps.attach.map fun ⟨extent,_⟩ => A.flattenOp extent) bs
        (strides.attach.map fun ⟨stride,_⟩ => A.flattenOp stride)
        (offs.attach.map fun ⟨off,_⟩ => A.flattenOp off)
  | _, _, .advanceBlockPtr p ds => .advanceBlockPtr (A.flattenOp p) ds
  | _, _, .advanceBlockPtrDyn p ds =>
      .advanceBlockPtrDyn (A.flattenOp p) (ds.map A.flattenOp)
  | _, _, .load d mem mask padding =>
      .load d
        (match mem with
         | .region r off =>
             .region (Region.cast A.flat)
               (.add .nat (shiftBroadcast _)
                 (.constNat (A.base (Region.cast r))) (A.flattenOp off))
         | .ptr p => .ptr (A.flattenOp p)
         | .blockPtr p bc => .blockPtr (A.flattenOp p) bc)
        (match mask with
         | .none => .none
         | .mask m => .mask (A.flattenOp m)
         | .maskOther m o => .maskOther (A.flattenOp m) (A.flattenOp o)) padding
  | _, _, .natToReal a => .natToReal (A.flattenOp a)
  | _, _, .intToReal a => .intToReal (A.flattenOp a)
termination_by _ _ op => sizeOf op
decreasing_by
  all_goals
    simp_wf
    try omega
    try
      have hs := List.sizeOf_lt_of_mem (by assumption)
      omega

/-- Translate a memory access (the named form of the `.load` case above,
shared with the store/atomic statements). -/
def flattenAccess (A : FlatAlloc) :
    {d : TileDType} → {sh : TileShape} → MemAccess d sh → MemAccess d sh
  | _, _, .region r off =>
      .region (Region.cast A.flat)
        (.add .nat (shiftBroadcast _)
          (.constNat (A.base (Region.cast r))) (A.flattenOp off))
  | _, _, .ptr p => .ptr (A.flattenOp p)
  | _, _, .blockPtr p bc => .blockPtr (A.flattenOp p) bc

/-- Translate a mask option. -/
def flattenMask (A : FlatAlloc) :
    {d : TileDType} → {sh : TileShape} → MaskOpt d sh → MaskOpt d sh
  | _, _, .none => .none
  | _, _, .mask m => .mask (A.flattenOp m)
  | _, _, .maskOther m o => .maskOther (A.flattenOp m) (A.flattenOp o)

/-- The `.load` case of `flattenOp` in terms of the named access/mask
translations. -/
@[simp] theorem flattenOp_load (A : FlatAlloc) {d : TileDType}
    {sh : TileShape} (mem : MemAccess d sh) (mask : MaskOpt d sh)
    (padding : PaddingOption := .zero) :
    A.flattenOp (.load d mem mask padding)
      = .load d (A.flattenAccess mem) (A.flattenMask mask) padding := by
  cases mem <;> cases mask <;>
    simp only [flattenOp, flattenAccess, flattenMask]

/-! ## Statement and kernel translation -/

mutual

/-- Translate one statement. -/
def flattenStmt (A : FlatAlloc) : Stmt → Stmt
  | .assign d sh n e => .assign d sh n (A.flattenOp e)
  | .store d sh mem v mask =>
      .store d sh (A.flattenAccess mem) (A.flattenOp v) (A.flattenMask mask)
  | .atomicAdd nd sh mem v mask width =>
      .atomicAdd nd sh (A.flattenAccess mem) (A.flattenOp v) (A.flattenMask mask) width
  | .atomicRMW op d sh mem input extra mask dest resultType =>
      .atomicRMW op d sh (A.flattenAccess mem) (A.flattenOp input)
        (extra.map A.flattenOp) (A.flattenMask mask) dest resultType
  | .forLoop idx n body => .forLoop idx n (A.flattenStmts body)
  | .forRange idx start stop step body =>
      .forRange idx start stop step (A.flattenStmts body)
  | .forRangeDyn idx start stop step body =>
      .forRangeDyn idx (A.flattenOp start) (A.flattenOp stop) (A.flattenOp step)
        (A.flattenStmts body)
  | .forRangeInt idx start stop step body =>
      .forRangeInt idx (A.flattenOp start) (A.flattenOp stop) (A.flattenOp step)
        (A.flattenStmts body)
  | .whileLoop c body => .whileLoop (A.flattenOp c) (A.flattenStmts body)
  | .ifThen c body => .ifThen (A.flattenOp c) (A.flattenStmts body)
  | .ifThenElse c tb eb =>
      .ifThenElse (A.flattenOp c) (A.flattenStmts tb) (A.flattenStmts eb)

/-- Translate a statement list. -/
def flattenStmts (A : FlatAlloc) : List Stmt → List Stmt
  | [] => []
  | st :: rest => A.flattenStmt st :: A.flattenStmts rest

end

/-- Translate a whole kernel: the body is translated and the region metadata
collapses to the single flat region. -/
def flattenKernel (A : FlatAlloc) (k : Kernel) : Kernel where
  inputs := [A.flat]
  outputs := [A.flat]
  body := A.flattenStmts k.body

/-! ## Value-translation identities

On every data channel the carrier translation is the identity; only the two
pointer-shaped channels move. -/

@[simp] theorem trCarrier_real (v : TileCarrier .real) : A.trCarrier .real v = v := rfl
@[simp] theorem trCarrier_fp32 (v : TileCarrier .fp32) : A.trCarrier .fp32 v = v := rfl
@[simp] theorem trCarrier_fp16 (v : TileCarrier .fp16) : A.trCarrier .fp16 v = v := rfl
@[simp] theorem trCarrier_bf16 (v : TileCarrier .bf16) : A.trCarrier .bf16 v = v := rfl
@[simp] theorem trCarrier_f8e4 (v : TileCarrier .f8e4) : A.trCarrier .f8e4 v = v := rfl
@[simp] theorem trCarrier_f8e5 (v : TileCarrier .f8e5) : A.trCarrier .f8e5 v = v := rfl
@[simp] theorem trCarrier_int (v : TileCarrier .int) : A.trCarrier .int v = v := rfl
@[simp] theorem trCarrier_nat (v : TileCarrier .nat) : A.trCarrier .nat v = v := rfl
@[simp] theorem trCarrier_bool (v : TileCarrier .bool) : A.trCarrier .bool v = v := rfl

@[simp] theorem trTile_real {sh : TileShape} (t : Tile .real sh) : A.trTile t = t := rfl
@[simp] theorem trTile_fp32 {sh : TileShape} (t : Tile .fp32 sh) : A.trTile t = t := rfl
@[simp] theorem trTile_fp16 {sh : TileShape} (t : Tile .fp16 sh) : A.trTile t = t := rfl
@[simp] theorem trTile_bf16 {sh : TileShape} (t : Tile .bf16 sh) : A.trTile t = t := rfl
@[simp] theorem trTile_int {sh : TileShape} (t : Tile .int sh) : A.trTile t = t := rfl
@[simp] theorem trTile_nat {sh : TileShape} (t : Tile .nat sh) : A.trTile t = t := rfl
@[simp] theorem trTile_bool {sh : TileShape} (t : Tile .bool sh) : A.trTile t = t := rfl

/-! ## Reading through the flattening -/

/-- `readAs` commutes with the cell translation: the dtype tag is preserved,
so the tag test is unchanged and a matching payload comes back translated. -/
theorem readAs_trCell (c : MemCell) (d : TileDType) :
    (A.trCell c).readAs d = (c.readAs d).map (A.trCarrier d) := by
  obtain ⟨cd, v⟩ := c
  unfold trCell MemCell.readAs
  by_cases h : cd = d
  · subst h; simp
  · simp [h]

/-- Float-channel reads are unchanged by flattening at in-bounds addresses
(the float carriers translate identically). -/
theorem flattenState_readMemAs (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (fd : FloatDType) :
    (A.flattenState s).readMemAs fd A.flat (A.addr r o)
      = s.readMemAs fd r o := by
  unfold BlockState.readMemAs
  rw [A.flattenState_mem_addr hd s hr ho, A.readAs_trCell]
  cases hcell : (s.mem r o).readAs fd.toTileDType with
  | none => simp
  | some v =>
      cases fd <;> simp

/-- Exact typed reads come back translated at in-bounds addresses. -/
theorem flattenState_readMemTyped (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (d : TileDType) :
    (A.flattenState s).readMemTyped d A.flat (A.addr r o)
      = (s.readMemTyped d r o).map (A.trCarrier d) := by
  unfold BlockState.readMemTyped
  rw [A.flattenState_mem_addr hd s hr ho, A.readAs_trCell]

/-- The operational `tl.load` read commutes with flattening at in-bounds
addresses on every **data** channel. (`.ptr`/`.blockPtr` element loads are
excluded from the bridge: their dtype-mismatch fallback `defaultCarrier` does
not relocate.) -/
theorem flattenState_readMemValue (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (d : TileDType) (hdt : d ≠ .ptr ∧ d ≠ .blockPtr) :
    (A.flattenState s).readMemValue d A.flat (A.addr r o)
      = s.readMemValue d r o := by
  unfold BlockState.readMemValue
  cases d with
  | ptr => exact absurd rfl hdt.1
  | blockPtr => exact absurd rfl hdt.2
  | real => exact A.flattenState_readMemAs hd s hr ho .real
  | fp32 => exact A.flattenState_readMemAs hd s hr ho .fp32
  | fp16 => exact A.flattenState_readMemAs hd s hr ho .fp16
  | bf16 => exact A.flattenState_readMemAs hd s hr ho .bf16
  | f8e4 => exact A.flattenState_readMemAs hd s hr ho .f8e4
  | f8e5 => exact A.flattenState_readMemAs hd s hr ho .f8e5
  | int =>
      rw [A.flattenState_readMemTyped hd s hr ho .int]
      cases s.readMemTyped .int r o <;> simp
  | nat =>
      rw [A.flattenState_readMemTyped hd s hr ho .nat]
      cases s.readMemTyped .nat r o <;> simp
  | bool =>
      rw [A.flattenState_readMemTyped hd s hr ho .bool]
      cases s.readMemTyped .bool r o <;> simp

end FlatAlloc

/-! ## The flattenable fragment

Two constructs are excluded from the v1 bridge (see the module docstring and
the address-layout roadmap in `documents/GpuMemoryModel.md`):

- `Op.ptrSub` is covered under a per-state no-underflow side condition
  (truncated `Nat` subtraction diverges under relocation when it underflows:
  `base + (o ∸ k) ≠ (base + o) ∸ k` for `k > o`).
- element loads at `.ptr`/`.blockPtr` dtype: their dtype-mismatch fallback
  `BlockState.defaultCarrier` is a fixed junk pointer that does not relocate.
  `Op.reshape` at pointer dtype is excluded for the same reason (its
  out-of-range lanes fall back to `defaultCarrier`).


Everything else — including `advanceBlockPtr`, whose offset arithmetic is
orthogonal to the relocation — is covered. The predicate mirrors the #48
`Op.MemorySafe` recursion structure. -/

set_option maxHeartbeats 1600000 in
/-- The `Op` fragment covered by the flat-memory bridge: no `ptrSub`, no
pointer-dtype element loads; recursive everywhere else. -/
def Op.FlattenOk : Op dtype shape → Prop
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
      seed.FlattenOk ∧ c0.FlattenOk ∧ c1.FlattenOk ∧ c2.FlattenOk ∧ c3.FlattenOk
  | .uniform32 word => word.FlattenOk
  | .rand _ seed offsets => seed.FlattenOk ∧ offsets.FlattenOk
  | .randTensor _ seed offsets => seed.FlattenOk ∧ offsets.FlattenOk
  | .broadcast e _ => e.FlattenOk
  | .full _ e => e.FlattenOk
  | .withPrecision _ _ e => e.FlattenOk
  | .castFloat _ _ e => e.FlattenOk
  | .castFloatTowardZero _ _ e => e.FlattenOk
  | .castNatToInt e => e.FlattenOk
  | .negFloat _ e => e.FlattenOk
  | .absFloat _ e => e.FlattenOk
  | .floatToInt _ _ _ e => e.FlattenOk
  | .floatToNat _ _ _ e => e.FlattenOk
  | .castIntToNat e => e.FlattenOk
  | .castRealToInt8 e => e.FlattenOk
  | .decodeFloat8E5 _ e => e.FlattenOk
  | .add _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .sub _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .mul _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .div _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .divRN _ a b => a.FlattenOk ∧ b.FlattenOk
  | .floorDiv _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .mod _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .bitAnd _ a b => a.FlattenOk ∧ b.FlattenOk
  | .bitOr _ a b => a.FlattenOk ∧ b.FlattenOk
  | .bitXor _ a b => a.FlattenOk ∧ b.FlattenOk
  | .shiftLeft _ a b => a.FlattenOk ∧ b.FlattenOk
  | .shiftIn _ _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .shiftRight _ a b => a.FlattenOk ∧ b.FlattenOk
  | .exp a => a.FlattenOk
  | .libdeviceExp a => a.FlattenOk
  | .libdeviceLog a => a.FlattenOk
  | .libdeviceExpm1 a => a.FlattenOk
  | .libdeviceTanh a => a.FlattenOk
  | .libdeviceLog1p a => a.FlattenOk
  | .exp2 a => a.FlattenOk
  | .log a => a.FlattenOk
  | .log2 a => a.FlattenOk
  | .sigmoid a => a.FlattenOk
  | .sqrt a => a.FlattenOk
  | .sqrtRN a => a.FlattenOk
  | .rsqrt a => a.FlattenOk
  | .libdeviceRsqrt a => a.FlattenOk
  | .tanh a => a.FlattenOk
  | .sin a => a.FlattenOk
  | .cos a => a.FlattenOk
  | .tan a => a.FlattenOk
  | .atan a => a.FlattenOk
  | .cosh a => a.FlattenOk
  | .sinh a => a.FlattenOk
  | .erf a => a.FlattenOk
  | .minPosInf a => a.FlattenOk
  | .lt _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .le _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .eq _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .gt _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .ge _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .ne _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .boolAnd _ a b => a.FlattenOk ∧ b.FlattenOk
  | .boolOr _ a b => a.FlattenOk ∧ b.FlattenOk
  | .boolNot a => a.FlattenOk
  | .max2 _ a b => a.FlattenOk ∧ b.FlattenOk
  | .maximumFloat _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .minimumFloat _ _ a b => a.FlattenOk ∧ b.FlattenOk
  | .pow _ a b => a.FlattenOk ∧ b.FlattenOk
  | .libdevicePowi _ a b => a.FlattenOk ∧ b.FlattenOk
  | .where c a b => c.FlattenOk ∧ a.FlattenOk ∧ b.FlattenOk
  | .ite c a b => c.FlattenOk ∧ a.FlattenOk ∧ b.FlattenOk
  | .natRequire c a => c.FlattenOk ∧ a.FlattenOk
  | .intRequire c a => c.FlattenOk ∧ a.FlattenOk
  | .natFit _ a | .intFit _ a => a.FlattenOk
  | .reduceMin _ _ a => a.FlattenOk
  | .reduceMax _ _ a => a.FlattenOk
  | .reduceMaxNat _ _ a => a.FlattenOk
  | .reduceMaxInt _ _ a => a.FlattenOk
  | .reduceSumInt _ _ a => a.FlattenOk
  | .reduceSum _ _ a => a.FlattenOk
  | .reduceSumBool _ _ a => a.FlattenOk
  | .reduceBitNat _ _ _ a => a.FlattenOk
  | .reduceSumTyped _ _ _ a => a.FlattenOk
  | .reduceMaxTyped _ _ _ a => a.FlattenOk
  | .scan _ _ _ a => a.FlattenOk
  | .scanInt _ _ _ a => a.FlattenOk
  | .argMax _ a => a.FlattenOk
  | .argMaxInt _ a => a.FlattenOk
  | .argMaxTyped _ _ a _ => a.FlattenOk
  | .indexedMaxValue _ _ a => a.FlattenOk
  | .argMin _ a => a.FlattenOk
  | .sort _ a => a.FlattenOk
  | .bitonicMerge _ _ a => a.FlattenOk
  | .sortInt _ a => a.FlattenOk
  | .bitonicMergeInt _ _ a => a.FlattenOk
  | .dot a b _ => a.FlattenOk ∧ b.FlattenOk
  | .dotAcc _ _ _ a b acc _ => a.FlattenOk ∧ b.FlattenOk ∧ acc.FlattenOk
  | .dotTyped _ _ _ a b _ => a.FlattenOk ∧ b.FlattenOk
  | .dotInt a b _ => a.FlattenOk ∧ b.FlattenOk
  | .transpose a => a.FlattenOk
  | .reshape _ a => (dtype ≠ .ptr ∧ dtype ≠ .blockPtr) ∧ a.FlattenOk
  | .remap _ _ a => a.FlattenOk
  | .join a b => a.FlattenOk ∧ b.FlattenOk
  | .gather _ _ a b => (dtype ≠ .ptr ∧ dtype ≠ .blockPtr) ∧ a.FlattenOk ∧ b.FlattenOk
  | .split _ a => a.FlattenOk
  | .expandDim _ a => a.FlattenOk
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.FlattenOk ∧ off.FlattenOk
  | .ptrAddInt _ ptr off => ptr.FlattenOk ∧ off.FlattenOk
  | .ptrSub bc p off => p.FlattenOk ∧ off.FlattenOk ∧
      ∀ s ptrs offs, evalOp p s = some ptrs → evalOp off s = some offs →
        ∀ i, offs.data (bc.rightIndex i) ≤ (ptrs.data (bc.leftIndex i)).2
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.FlattenOk
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.FlattenOk ∧ ∀ off ∈ offsets, off.FlattenOk
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.FlattenOk ∧ (∀ stride ∈ strides,stride.FlattenOk) ∧
        ∀ off ∈ offsets,off.FlattenOk
  | .makeBlockPtrDynShape _ base shape _ strides offsets =>
      base.FlattenOk ∧ (∀ extent ∈ shape,extent.FlattenOk) ∧
        (∀ stride ∈ strides,stride.FlattenOk) ∧
        ∀ off ∈ offsets,off.FlattenOk
  | .advanceBlockPtr ptr _ => ptr.FlattenOk
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.FlattenOk ∧ ∀ delta ∈ deltas, delta.FlattenOk
  | .load d mem mask padding =>
      -- NaN padding is not a zero of the flat memory: outside this bridge.
      padding ≠ .nan ∧
      (d ≠ .ptr ∧ d ≠ .blockPtr) ∧
      (match mem with
        | .region _ off => off.FlattenOk
        | .ptr ptr => ptr.FlattenOk
        | .blockPtr ptr _ => ptr.FlattenOk) ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOk
        | .maskOther m other => m.FlattenOk ∧ other.FlattenOk)
  | .natToReal a => a.FlattenOk
  | .intToReal a => a.FlattenOk

set_option maxHeartbeats 1600000 in
/-- The `Op` fragment covered by the **rounding-model** flat-memory bridge
(`FlattenR`). Identical to `Op.FlattenOk` except at `.ptrSub`, which here is
pure structural recursion (mirroring the `.ptrAdd` clause): the `∀`-state
no-underflow conjunct is dropped. The `R`-bridge discharges underflow from
the per-trace `Op.SafeAtR` clause instead, so the `R` fragment needs no
`∀`-state condition — this is what admits reverse-pointer-decrement loop
kernels. -/
def Op.FlattenOkR : Op dtype shape → Prop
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
      seed.FlattenOkR ∧ c0.FlattenOkR ∧ c1.FlattenOkR ∧ c2.FlattenOkR ∧ c3.FlattenOkR
  | .uniform32 word => word.FlattenOkR
  | .rand _ seed offsets => seed.FlattenOkR ∧ offsets.FlattenOkR
  | .randTensor _ seed offsets => seed.FlattenOkR ∧ offsets.FlattenOkR
  | .broadcast e _ => e.FlattenOkR
  | .full _ e => e.FlattenOkR
  | .withPrecision _ _ e => e.FlattenOkR
  | .castFloat _ _ e => e.FlattenOkR
  | .castFloatTowardZero _ _ e => e.FlattenOkR
  | .castNatToInt e => e.FlattenOkR
  | .negFloat _ e => e.FlattenOkR
  | .absFloat _ e => e.FlattenOkR
  | .floatToInt _ _ _ e => e.FlattenOkR
  | .floatToNat _ _ _ e => e.FlattenOkR
  | .castIntToNat e => e.FlattenOkR
  | .castRealToInt8 e => e.FlattenOkR
  | .decodeFloat8E5 _ e => e.FlattenOkR
  | .add _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .sub _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .mul _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .div _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .divRN _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .floorDiv _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .mod _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .bitAnd _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .bitOr _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .bitXor _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .shiftLeft _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .shiftIn _ _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .shiftRight _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .exp a => a.FlattenOkR
  | .libdeviceExp a => a.FlattenOkR
  | .libdeviceLog a => a.FlattenOkR
  | .libdeviceExpm1 a => a.FlattenOkR
  | .libdeviceTanh a => a.FlattenOkR
  | .libdeviceLog1p a => a.FlattenOkR
  | .exp2 a => a.FlattenOkR
  | .log a => a.FlattenOkR
  | .log2 a => a.FlattenOkR
  | .sigmoid a => a.FlattenOkR
  | .sqrt a => a.FlattenOkR
  | .sqrtRN a => a.FlattenOkR
  | .rsqrt a => a.FlattenOkR
  | .libdeviceRsqrt a => a.FlattenOkR
  | .tanh a => a.FlattenOkR
  | .sin a => a.FlattenOkR
  | .cos a => a.FlattenOkR
  | .tan a => a.FlattenOkR
  | .atan a => a.FlattenOkR
  | .cosh a => a.FlattenOkR
  | .sinh a => a.FlattenOkR
  | .erf a => a.FlattenOkR
  | .minPosInf a => a.FlattenOkR
  | .lt _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .le _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .eq _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .gt _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .ge _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .ne _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .boolAnd _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .boolOr _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .boolNot a => a.FlattenOkR
  | .max2 _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .maximumFloat _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .minimumFloat _ _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .pow _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .libdevicePowi _ a b => a.FlattenOkR ∧ b.FlattenOkR
  | .where c a b => c.FlattenOkR ∧ a.FlattenOkR ∧ b.FlattenOkR
  | .ite c a b => c.FlattenOkR ∧ a.FlattenOkR ∧ b.FlattenOkR
  | .natRequire c a => c.FlattenOkR ∧ a.FlattenOkR
  | .intRequire c a => c.FlattenOkR ∧ a.FlattenOkR
  | .natFit _ a | .intFit _ a => a.FlattenOkR
  | .reduceMin _ _ a => a.FlattenOkR
  | .reduceMax _ _ a => a.FlattenOkR
  | .reduceMaxNat _ _ a => a.FlattenOkR
  | .reduceMaxInt _ _ a => a.FlattenOkR
  | .reduceSumInt _ _ a => a.FlattenOkR
  | .reduceSum _ _ a => a.FlattenOkR
  | .reduceSumBool _ _ a => a.FlattenOkR
  | .reduceBitNat _ _ _ a => a.FlattenOkR
  | .reduceSumTyped _ _ _ a => a.FlattenOkR
  | .reduceMaxTyped _ _ _ a => a.FlattenOkR
  | .scan _ _ _ a => a.FlattenOkR
  | .scanInt _ _ _ a => a.FlattenOkR
  | .argMax _ a => a.FlattenOkR
  | .argMaxInt _ a => a.FlattenOkR
  | .argMaxTyped _ _ a _ => a.FlattenOkR
  | .indexedMaxValue _ _ a => a.FlattenOkR
  | .argMin _ a => a.FlattenOkR
  | .sort _ a => a.FlattenOkR
  | .bitonicMerge _ _ a => a.FlattenOkR
  | .sortInt _ a => a.FlattenOkR
  | .bitonicMergeInt _ _ a => a.FlattenOkR
  | .dot a b _ => a.FlattenOkR ∧ b.FlattenOkR
  | .dotAcc _ _ _ a b acc _ => a.FlattenOkR ∧ b.FlattenOkR ∧ acc.FlattenOkR
  | .dotTyped _ _ _ a b _ => a.FlattenOkR ∧ b.FlattenOkR
  | .dotInt a b _ => a.FlattenOkR ∧ b.FlattenOkR
  | .transpose a => a.FlattenOkR
  | .reshape _ a => (dtype ≠ .ptr ∧ dtype ≠ .blockPtr) ∧ a.FlattenOkR
  | .remap _ _ a => a.FlattenOkR
  | .join a b => a.FlattenOkR ∧ b.FlattenOkR
  | .gather _ _ a b => (dtype ≠ .ptr ∧ dtype ≠ .blockPtr) ∧ a.FlattenOkR ∧ b.FlattenOkR
  | .split _ a => a.FlattenOkR
  | .expandDim _ a => a.FlattenOkR
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.FlattenOkR ∧ off.FlattenOkR
  | .ptrAddInt _ ptr off => ptr.FlattenOkR ∧ off.FlattenOkR
  | .ptrSub _ p off => p.FlattenOkR ∧ off.FlattenOkR
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.FlattenOkR
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.FlattenOkR ∧ ∀ off ∈ offsets, off.FlattenOkR
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.FlattenOkR ∧ (∀ stride ∈ strides,stride.FlattenOkR) ∧
        ∀ off ∈ offsets,off.FlattenOkR
  | .makeBlockPtrDynShape _ base shape _ strides offsets =>
      base.FlattenOkR ∧ (∀ extent ∈ shape,extent.FlattenOkR) ∧
        (∀ stride ∈ strides,stride.FlattenOkR) ∧
        ∀ off ∈ offsets,off.FlattenOkR
  | .advanceBlockPtr ptr _ => ptr.FlattenOkR
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.FlattenOkR ∧ ∀ delta ∈ deltas, delta.FlattenOkR
  | .load d mem mask padding =>
      -- NaN padding is not a zero of the flat memory: outside this bridge.
      padding ≠ .nan ∧
      (d ≠ .ptr ∧ d ≠ .blockPtr) ∧
      (match mem with
        | .region _ off => off.FlattenOkR
        | .ptr ptr => ptr.FlattenOkR
        | .blockPtr ptr _ => ptr.FlattenOkR) ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOkR
        | .maskOther m other => m.FlattenOkR ∧ other.FlattenOkR)
  | .natToReal a => a.FlattenOkR
  | .intToReal a => a.FlattenOkR

set_option maxHeartbeats 1600000 in
/-- The exact-bridge fragment sits inside the `R`-bridge fragment. -/
theorem Op.FlattenOk.toR {dtype : TileDType} {shape : TileShape}
    {e : Op dtype shape} : e.FlattenOk → e.FlattenOkR := by
  induction dtype, shape, e using Op.FlattenOk.induct
  all_goals intro h
  all_goals try simp only [Op.FlattenOk] at h
  all_goals try simp only [Op.FlattenOkR]
  all_goals try first | trivial | simp_all
  -- the `.load` arm: its nested matches on `mem`/`mask` only unfold once the
  -- constructors are exposed
  next sh d mem mask padding ih2 ih1 =>
    cases mem <;> cases mask <;> simp_all [Op.FlattenOk, Op.FlattenOkR]

/-! ## Tile-level commutation of the value translation -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- On every data channel the tile translation is the identity function. -/
theorem trTileFun_data {d : TileDType} (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    {sh : TileShape} : (A.trTile (d := d) (sh := sh)) = id := by
  cases d
  case ptr => exact absurd rfl h1
  case blockPtr => exact absurd rfl h2
  all_goals rfl

/-- `trTile` commutes with lane-wise select (the condition is untouched). -/
theorem trTile_select {d : TileDType} {sh : TileShape}
    (c : Tile .bool sh) (a b : Tile d sh) :
    A.trTile (Tile.select c a b) = Tile.select c (A.trTile a) (A.trTile b) := by
  apply Tile.ext
  intro i
  show A.trCarrier d (if c.data i then a.data i else b.data i)
      = if c.data i then A.trCarrier d (a.data i) else A.trCarrier d (b.data i)
  exact apply_ite (A.trCarrier d) _ _ _

/-- `trTile` commutes with the final-axis join. -/
theorem trTile_join {d : TileDType} {sh : TileShape} (a b : Tile d sh) :
    A.trTile (Tile.join a b) = Tile.join (A.trTile a) (A.trTile b) := by
  apply Tile.ext
  intro i
  show A.trCarrier d (if (TileShape.splitLastIndex sh i).2.val = 0
        then a.data (TileShape.splitLastIndex sh i).1
        else b.data (TileShape.splitLastIndex sh i).1) = _
  exact apply_ite (A.trCarrier d) _ _ _

/-- `trTile` commutes with the batched transpose. -/
theorem trTile_transpose {d : TileDType} (batch : TileShape) {M N : Nat}
    (x : Tile d (batch ++ [M, N])) :
    A.trTile (Tile.transpose batch x) = Tile.transpose batch (A.trTile x) := by
  induction batch with
  | nil => rfl
  | cons b rest ih =>
      apply Tile.ext
      rintro ⟨i, restIdx⟩
      have h := congrArg (fun t => t.data restIdx)
        (ih ⟨fun rIdx => x.data (i, rIdx)⟩)
      erw [Tile.transpose_cons_data, Tile.transpose_cons_data]
      exact h

/-- `trTile` commutes with `Tile.ptrAdd`: relocating the base then adding an
offset is adding then relocating (`Nat.add_assoc`). -/
theorem trTile_ptrAdd {a b out : TileShape} (bc : Broadcast a b out)
    (p : Tile .ptr a) (o : Tile .nat b) :
    A.trTile (Tile.ptrAdd bc p o) = Tile.ptrAdd bc (A.trTile p) o := by
  apply Tile.ext
  intro i
  show (A.flat, (A.base (p.data (bc.leftIndex i)).1 : Int) +
        ((p.data (bc.leftIndex i)).2 + (o.data (bc.rightIndex i) : Int))) = _
  simp [Tile.ptrAdd, trTile, trCarrier, add_assoc]

/-- `trTile` commutes with `Tile.ptrAddInt`. -/
theorem trTile_ptrAddInt {a b out : TileShape} (bc : Broadcast a b out)
    (p : Tile .ptr a) (o : Tile .int b) :
    A.trTile (Tile.ptrAddInt bc p o) = Tile.ptrAddInt bc (A.trTile p) o := by
  apply Tile.ext
  intro i
  show (A.flat, (A.base (p.data (bc.leftIndex i)).1 : Int) +
        ((p.data (bc.leftIndex i)).2 + o.data (bc.rightIndex i))) = _
  simp [Tile.ptrAddInt, trTile, trCarrier, add_assoc]

/-- `trTile` commutes with `Tile.ptrSub`: a pointer offset is an integer, so
the subtraction needs no side condition. -/
theorem trTile_ptrSub {a b out : TileShape} (bc : Broadcast a b out)
    (p : Tile .ptr a) (o : Tile .nat b) :
    A.trTile (Tile.ptrSub bc p o) = Tile.ptrSub bc (A.trTile p) o := by
  apply Tile.ext
  intro i
  show (A.flat, (A.base (p.data (bc.leftIndex i)).1 : Int) +
        ((p.data (bc.leftIndex i)).2 - (o.data (bc.rightIndex i) : Int))) = _
  simp [Tile.ptrSub, trTile, trCarrier, add_sub_assoc]

/-- A relocated pointer is at or above its base, so lanes that were at
natural offsets stay so. -/
theorem ptrLanesValid_trTile {sh : TileShape} (ps : Tile .ptr sh)
    (act : TileIndex sh → Bool) (h : ps.ptrLanesValid act = true) :
    (A.trTile ps).ptrLanesValid act = true := by
  rw [Tile.ptrLanesValid_iff] at h ⊢
  intro i hi
  have := h i hi
  show (0 : Int) ≤ ((A.base (ps.data i).1 : Nat) : Int) + (ps.data i).2
  omega

/-- The natural address of a relocated pointer lane. -/
theorem trTile_ptr_toNat {sh : TileShape} (ps : Tile .ptr sh) (i : TileIndex sh)
    (h : 0 ≤ (ps.data i).2) :
    ((A.trTile ps).data i).2.toNat = A.addr (ps.data i).1 (ps.data i).2.toNat := by
  show (((A.base (ps.data i).1 : Nat) : Int) + (ps.data i).2).toNat = _
  simp only [FlatAlloc.addr]
  omega

theorem trTile_ptr_region {sh : TileShape} (ps : Tile .ptr sh) (i : TileIndex sh) :
    ((A.trTile ps).data i).1 = A.flat := rfl

/-- Relocation commutes with `BlockPtr.advance` (they touch disjoint
fields). -/
theorem trCarrier_advance (bp : BlockPtr) (ds : List Int) :
    A.trCarrier .blockPtr (bp.advance ds)
      = (A.trCarrier .blockPtr bp).advance ds := rfl

/-- On every data channel the carrier translation is the identity. -/
theorem trCarrier_data {d : TileDType} (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    (v : TileCarrier d) : A.trCarrier d v = v := by
  cases d
  case ptr => exact absurd rfl h1
  case blockPtr => exact absurd rfl h2
  all_goals rfl

/-- The relocated block pointer lives in the flat region. -/
theorem trCarrier_blockPtr_region (bp : BlockPtr) :
    (A.trCarrier .blockPtr bp).region = A.flat := rfl

/-- Relocation shifts a block pointer's flat address by its region's base. -/
theorem trCarrier_blockPtr_address (bp : BlockPtr) (idx : List Nat) :
    (A.trCarrier .blockPtr bp).address idx
      = (A.base bp.region : Int) + bp.address idx := by
  simp [trCarrier, BlockPtr.address, Int.add_assoc]

/-- The natural position of a relocated block-pointer lane inside the tensor's
start. -/
theorem trCarrier_blockPtr_address_toNat (bp : BlockPtr) (idx : List Nat)
    (h : 0 ≤ bp.address idx) :
    ((A.trCarrier .blockPtr bp).address idx).toNat
      = A.addr bp.region (bp.address idx).toNat := by
  rw [trCarrier_blockPtr_address]
  simp only [FlatAlloc.addr]
  omega

theorem trTile_block_region {sh : TileShape} (ps : Tile .blockPtr sh) (i : TileIndex sh) :
    ((A.trTile ps).data i).region = A.flat := rfl

theorem trTile_block_inBounds {sh : TileShape} (ps : Tile .blockPtr sh) (i : TileIndex sh)
    (idx bc : List Nat) :
    ((A.trTile ps).data i).inBounds idx bc = (ps.data i).inBounds idx bc := rfl

/-- The natural position of a relocated block-pointer lane. -/
theorem trTile_block_toNat {sh : TileShape} (ps : Tile .blockPtr sh) (i : TileIndex sh)
    (idx : List Nat) (h : 0 ≤ (ps.data i).address idx) :
    (((A.trTile ps).data i).address idx).toNat
      = A.addr (ps.data i).region ((ps.data i).address idx).toNat :=
  A.trCarrier_blockPtr_address_toNat _ _ h

/-- Relocation keeps the accessed lanes of a block pointer at natural
positions. -/
theorem blockLanesValid_trTile {sh : TileShape} (ps : Tile .blockPtr sh)
    (bc : List Nat) (active : TileIndex sh → Bool)
    (h : ps.blockLanesValid bc active = true) :
    (A.trTile ps).blockLanesValid bc active = true := by
  rw [Tile.blockLanesValid_iff] at h ⊢
  intro i hi hb
  have := h i hi hb
  show 0 ≤ (A.trCarrier .blockPtr (ps.data i)).address _
  rw [trCarrier_blockPtr_address]
  omega

/-- Relocation does not change a block pointer's boundary check (it only
touches `region`/`baseOffset`). -/
theorem trCarrier_blockPtr_inBounds (bp : BlockPtr) (idx checkedAxes : List Nat) :
    (A.trCarrier .blockPtr bp).inBounds idx checkedAxes
      = bp.inBounds idx checkedAxes := rfl

end FlatAlloc

/-! ## dtype side facts -/

@[simp] theorem Region.cast_self {d : TileDType} (r : Region d) :
    (Region.cast r : Region d) = r := rfl


theorem NumericDType.ne_ptr {d : TileDType} (nd : NumericDType d) :
    d ≠ .ptr := by cases nd <;> simp
theorem NumericDType.ne_blockPtr {d : TileDType} (nd : NumericDType d) :
    d ≠ .blockPtr := by cases nd <;> simp
theorem ComparableDType.ne_ptr {d : TileDType} (cd : ComparableDType d) :
    d ≠ .ptr := by cases cd <;> simp
theorem ComparableDType.ne_blockPtr {d : TileDType} (cd : ComparableDType d) :
    d ≠ .blockPtr := by cases cd <;> simp
theorem IntegralDType.ne_ptr {d : TileDType} (id' : IntegralDType d) :
    d ≠ .ptr := by cases id' <;> simp
theorem IntegralDType.ne_blockPtr {d : TileDType} (id' : IntegralDType d) :
    d ≠ .blockPtr := by cases id' <;> simp
theorem FloatDType.toTileDType_ne_ptr (fd : FloatDType) :
    fd.toTileDType ≠ .ptr := by cases fd <;> simp [FloatDType.toTileDType]
theorem FloatDType.toTileDType_ne_blockPtr (fd : FloatDType) :
    fd.toTileDType ≠ .blockPtr := by cases fd <;> simp [FloatDType.toTileDType]

/-! ## Address-shift evaluation -/

/-- Evaluating the translated offset (`base + off`, as built by
`flattenAccess`) shifts every lane of the source offsets by `b`. -/
theorem evalOp_shiftAdd {sh : TileShape} (b : Nat) (off : Op .nat sh)
    (s : BlockState) :
    evalOp (.add .nat (FlatAlloc.shiftBroadcast sh) (.constNat b) off) s
      = (evalOp off s).map fun t => ⟨fun i => b + t.data i⟩ := by
  cases hoff : evalOp off s with
  | none => cases sh <;> simp [hoff, FlatAlloc.shiftBroadcast]
  | some t =>
      cases sh with
      | nil =>
          simp [hoff, FlatAlloc.shiftBroadcast, Tile.bop, NumericDType.nat_add]
          rfl
      | cons n r =>
          simp [hoff, FlatAlloc.shiftBroadcast, Tile.bop, NumericDType.nat_add]


/-! ## The integer inside a translated offset -/

/-- The number a natural-number literal names. -/
private def Op.constNat? : {d : TileDType} → {sh : TileShape} → Op d sh → Option Nat
  | _, _, .constNat n => some n
  | _, _, _ => none

private theorem Op.constNat?_some {d : TileDType} {sh : TileShape} (e : Op d sh) (n : Nat)
    (h : e.constNat? = some n) : d = .nat ∧ sh = [] ∧ HEq e (Op.constNat n) := by
  cases e with
  | constNat m => cases h; exact ⟨rfl, rfl, HEq.rfl⟩
  | _ => cases h

private theorem FlatAlloc.constNat?_flattenOp (A : FlatAlloc) {d : TileDType} {sh : TileShape}
    (e : Op d sh) : (A.flattenOp e).constNat? = e.constNat? := by
  cases e with
  | load _ access mask => cases access <;> cases mask <;> simp only [FlatAlloc.flattenOp] <;> rfl
  | _ => simp only [FlatAlloc.flattenOp] <;> rfl

/-- Translation keeps the integer inside an offset. -/
theorem FlatAlloc.signedOffset?_flattenOp (A : FlatAlloc) {d : TileDType} {sh : TileShape}
    (off : Op d sh) :
    match off.signedOffset? with
    | some z => ∃ small, (A.flattenOp off).signedOffset?
        = some ⟨z.inner, A.flattenOp z.op, z.lane, z.base, small⟩
    | none => (A.flattenOp off).signedOffset? = none := by
  fun_induction Op.signedOffset? off with
  | case1 _ c offset ih =>
      rw [FlatAlloc.flattenOp]
      cases hz : offset.signedOffset? with
      | none => simp only [hz] at ih; simp [Op.signedOffset?, ih]
      | some z =>
          simp only [hz] at ih
          obtain ⟨small, ih⟩ := ih
          simp [Op.signedOffset?, ih]
          omega
  | case2 _ offset =>
      rw [FlatAlloc.flattenOp]
      exact ⟨_, rfl⟩
  | case3 _ _ bc base offset ih =>
      rw [FlatAlloc.flattenOp, FlatAlloc.flattenOp]
      cases hz : offset.signedOffset? with
      | none => simp only [hz] at ih; simp [Op.signedOffset?, ih]
      | some z =>
          simp only [hz] at ih
          obtain ⟨small, ih⟩ := ih
          simp [Op.signedOffset?, ih]
          omega
  | case4 _ _ off h1 h2 h3 =>
      cases off with
      | add nd bc a b =>
          rw [FlatAlloc.flattenOp]
          cases nd with
          | nat =>
              have hn := A.constNat?_flattenOp a
              generalize A.flattenOp a = translated at hn ⊢
              refine Op.signedOffset?.eq_4 _ _ _ (fun _ _ _ h => by cases h) (fun _ _ h => by cases h)
                fun _ base _ _ _ h => ?_
              cases h
              obtain ⟨_, _, ha⟩ := Op.constNat?_some a base hn.symm
              cases ha
              exact h3 _ _ _ _ rfl HEq.rfl
          | _ => rfl
      | natRequire => exact (h1 _ _ rfl HEq.rfl).elim
      | castIntToNat => exact (h2 _ rfl HEq.rfl).elim
      | load _ access mask =>
          cases access <;> cases mask <;> rw [FlatAlloc.flattenOp.eq_def] <;> rfl
      | _ => rw [FlatAlloc.flattenOp]; rfl

theorem FlatAlloc.shiftBroadcast_rightIndex : (sh : TileShape) →
    (FlatAlloc.shiftBroadcast sh).rightIndex = id
  | [] => rfl
  | _ :: _ => rfl

/-- The signed lanes of the translated offset are those of the source offset,
shifted by `b`. -/
theorem FlatAlloc.signedLanes_shiftAdd (A : FlatAlloc) {sh : TileShape} (b : Nat)
    (off : Op .nat sh) (s : BlockState) (offsets : Tile .nat sh)
    (h : ∀ z, off.signedOffset? = some z →
      evalOp (A.flattenOp z.op) (A.flattenState s) = evalOp z.op s) :
    (Op.add .nat (FlatAlloc.shiftBroadcast sh) (.constNat b) (A.flattenOp off) :
        Op .nat sh).signedLanes (A.flattenState s) ⟨fun i => b + offsets.data i⟩
      = (off.signedLanes s offsets).map fun lanes i => (b : Int) + lanes i := by
  have hz := A.signedOffset?_flattenOp off
  cases hs : off.signedOffset? with
  | none =>
      simp only [hs] at hz
      simp [Op.signedLanes, Op.signedOffset?, hs, hz]
  | some z =>
      simp only [hs] at hz
      obtain ⟨small, hz⟩ := hz
      have he := h z hs
      cases hv : evalOp z.op s with
      | none => simp [Op.signedLanes, Op.signedOffset?, hs, hz, he, hv]
      | some v =>
          simp [Op.signedLanes, Op.signedOffset?, hs, hz, he, hv,
            FlatAlloc.shiftBroadcast_rightIndex, add_assoc]

/-! ## Per-state safety (bridge v1.2)

`Op.MemorySafe` quantifies its active-address bounds over **all** states,
which is dischargeable only when masks and addresses are visibly coupled
(inline addressing, block pointers) — not for the register-indirect
`offs := ...; tl.load(x + offs, ...)` style every DSL kernel uses. The
bridge therefore takes the *per-execution* contracts below: `Op.SafeAt`
bounds the active addresses in ONE state, and `Stmt.TraceSafe` threads it
along the actual execution (each step safe in the state it actually runs
in). `∀`-state `MemorySafe` users can always specialize. -/

set_option maxHeartbeats 1600000 in
/-- Single-state analogue of `Op.MemorySafe`: every load's active lanes are
in bounds **in the given state** (subterms recurse at the same state, since
expression evaluation never changes it).

It also asks that no lane is poison: each converted float has a value in the
integer type, and each shift count lies in `[0, width)`. LLVM gives a poison
lane no value at all, and every operation on it is poison again, so a statement
about the run says nothing about the compiled kernel once such a lane exists. -/
def Op.SafeAt (bounds : RegionBounds) (s : BlockState) : Op dtype shape → Prop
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
      seed.SafeAt bounds s ∧ c0.SafeAt bounds s ∧ c1.SafeAt bounds s ∧ c2.SafeAt bounds s ∧ c3.SafeAt bounds s
  | .uniform32 word => word.SafeAt bounds s
  | .rand _ seed offsets => seed.SafeAt bounds s ∧ offsets.SafeAt bounds s
  | .randTensor _ seed offsets => seed.SafeAt bounds s ∧ offsets.SafeAt bounds s
  | .broadcast e _ => e.SafeAt bounds s
  | .full _ e => e.SafeAt bounds s
  | .withPrecision _ _ e => e.SafeAt bounds s
  | .castFloat _ _ e => e.SafeAt bounds s
  | .castFloatTowardZero _ _ e => e.SafeAt bounds s
  | .castNatToInt e => e.SafeAt bounds s
  | .negFloat _ e => e.SafeAt bounds s
  | .absFloat _ e => e.SafeAt bounds s
  | .floatToInt _ src width e => e.SafeAt bounds s ∧
      ∀ v, evalOp e s = some v → ∀ i, ((src.toExt (v.data i)).truncSigned width).isSome
  | .floatToNat _ src width e => e.SafeAt bounds s ∧
      ∀ v, evalOp e s = some v → ∀ i, ((src.toExt (v.data i)).truncUnsigned width).isSome
  | .castIntToNat e => e.SafeAt bounds s
  | .castRealToInt8 e => e.SafeAt bounds s ∧
      ∀ v, evalOp e s = some v → ∀ i, ((v.data i : Ext).truncSigned 8).isSome
  | .decodeFloat8E5 _ e => e.SafeAt bounds s
  | .add _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .sub _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .mul _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .div _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .divRN _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .floorDiv _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .mod _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .bitAnd _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .bitOr _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .bitXor _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .shiftLeft _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .shiftIn t _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s ∧
      ∀ v, evalOp b s = some v → ∀ i, (0 : Int) ≤ v.data i ∧ (v.data i : Int) < t.width
  | .shiftRight _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .exp a => a.SafeAt bounds s
  | .libdeviceExp a => a.SafeAt bounds s
  | .libdeviceLog a => a.SafeAt bounds s
  | .libdeviceExpm1 a => a.SafeAt bounds s
  | .libdeviceTanh a => a.SafeAt bounds s
  | .libdeviceLog1p a => a.SafeAt bounds s
  | .exp2 a => a.SafeAt bounds s
  | .log a => a.SafeAt bounds s
  | .log2 a => a.SafeAt bounds s
  | .sigmoid a => a.SafeAt bounds s
  | .sqrt a => a.SafeAt bounds s
  | .sqrtRN a => a.SafeAt bounds s
  | .rsqrt a => a.SafeAt bounds s
  | .libdeviceRsqrt a => a.SafeAt bounds s
  | .tanh a => a.SafeAt bounds s
  | .sin a => a.SafeAt bounds s
  | .cos a => a.SafeAt bounds s
  | .tan a => a.SafeAt bounds s
  | .atan a => a.SafeAt bounds s
  | .cosh a => a.SafeAt bounds s
  | .sinh a => a.SafeAt bounds s
  | .erf a => a.SafeAt bounds s
  | .minPosInf a => a.SafeAt bounds s
  | .lt _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .le _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .eq _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .gt _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .ge _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .ne _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .boolAnd _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .boolOr _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .boolNot a => a.SafeAt bounds s
  | .max2 _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .maximumFloat _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .minimumFloat _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .pow _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .libdevicePowi _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .where c a b => c.SafeAt bounds s ∧ a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .ite c a b => c.SafeAt bounds s ∧ a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .natRequire c a => c.SafeAt bounds s ∧ a.SafeAt bounds s
  | .intRequire c a => c.SafeAt bounds s ∧ a.SafeAt bounds s
  | .natFit _ a | .intFit _ a => a.SafeAt bounds s
  | .reduceMin _ _ a => a.SafeAt bounds s
  | .reduceMax _ _ a => a.SafeAt bounds s
  | .reduceMaxNat _ _ a => a.SafeAt bounds s
  | .reduceMaxInt _ _ a => a.SafeAt bounds s
  | .reduceSumInt _ _ a => a.SafeAt bounds s
  | .reduceSum _ _ a => a.SafeAt bounds s
  | .reduceSumBool _ _ a => a.SafeAt bounds s
  | .reduceBitNat _ _ _ a => a.SafeAt bounds s
  | .reduceSumTyped _ _ _ a => a.SafeAt bounds s
  | .reduceMaxTyped _ _ _ a => a.SafeAt bounds s
  | .scan _ _ _ a => a.SafeAt bounds s
  | .scanInt _ _ _ a => a.SafeAt bounds s
  | .argMax _ a => a.SafeAt bounds s
  | .argMaxInt _ a => a.SafeAt bounds s
  | .argMaxTyped _ _ a _ => a.SafeAt bounds s
  | .indexedMaxValue _ _ a => a.SafeAt bounds s
  | .argMin _ a => a.SafeAt bounds s
  | .sort _ a => a.SafeAt bounds s
  | .bitonicMerge _ _ a => a.SafeAt bounds s
  | .sortInt _ a => a.SafeAt bounds s
  | .bitonicMergeInt _ _ a => a.SafeAt bounds s
  | .dot a b _ => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .dotAcc _ _ _ a b acc _ => a.SafeAt bounds s ∧ b.SafeAt bounds s ∧ acc.SafeAt bounds s
  | .dotTyped _ _ _ a b _ => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .dotInt a b _ => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .transpose a => a.SafeAt bounds s
  | .reshape _ a => a.SafeAt bounds s
  | .remap _ _ a => a.SafeAt bounds s
  | .join a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .gather _ _ a b => a.SafeAt bounds s ∧ b.SafeAt bounds s
  | .split _ a => a.SafeAt bounds s
  | .expandDim _ a => a.SafeAt bounds s
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.SafeAt bounds s ∧ off.SafeAt bounds s
  | .ptrAddInt _ ptr off => ptr.SafeAt bounds s ∧ off.SafeAt bounds s
  | .ptrSub _ ptr off => ptr.SafeAt bounds s ∧ off.SafeAt bounds s
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.SafeAt bounds s
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.SafeAt bounds s ∧ ∀ off ∈ offsets, off.SafeAt bounds s
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.SafeAt bounds s ∧ (∀ stride ∈ strides,stride.SafeAt bounds s) ∧
        ∀ off ∈ offsets,off.SafeAt bounds s
  | .makeBlockPtrDynShape _ base shape _ strides offsets =>
      base.SafeAt bounds s ∧ (∀ extent ∈ shape,extent.SafeAt bounds s) ∧
        (∀ stride ∈ strides,stride.SafeAt bounds s) ∧
        ∀ off ∈ offsets,off.SafeAt bounds s
  | .advanceBlockPtr ptr _ => ptr.SafeAt bounds s
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.SafeAt bounds s ∧ ∀ delta ∈ deltas, delta.SafeAt bounds s
  | .load _ mem mask padding =>
      (match mem with
        | .region _ off => off.SafeAt bounds s
        | .ptr ptr => ptr.SafeAt bounds s
        | .blockPtr ptr _ => ptr.SafeAt bounds s) ∧
      (match mask with
        | .none => True
        | .mask m => m.SafeAt bounds s
        | .maskOther m other => m.SafeAt bounds s ∧ other.SafeAt bounds s) ∧
      mem.ActiveAddressSafe bounds s (mask.Active s)
  | .natToReal a => a.SafeAt bounds s
  | .intToReal a => a.SafeAt bounds s


/-- `mapM`-level commutation for dynamic block-pointer offset lists: if every
member op evaluates identically after translation, so does the scalar-offset
`mapM`. -/
private theorem mapM_data_flatten {dtype : TileDType} (A : FlatAlloc) (s' s : BlockState) :
    ∀ (l : List (Op dtype [])),
      (∀ off ∈ l, evalOp (A.flattenOp off) s' = evalOp off s) →
      (l.map A.flattenOp).mapM (fun off => do
          let v ← evalOp off s'
          some (v.data PUnit.unit))
        = l.mapM (fun off => do
            let v ← evalOp off s
            some (v.data PUnit.unit))
  | [], _ => rfl
  | o :: rest, h => by
      simp only [List.map_cons, List.mapM_cons]
      rw [h o (List.mem_cons_self ..)]
      cases evalOp o s with
      | none => rfl
      | some v =>
          rw [mapM_data_flatten A s' s rest
            (fun off hoff => h off (List.mem_cons_of_mem _ hoff))]

/-! A condition on an offset holds of the integer inside it. -/

theorem Op.signedOffset?_flattenOk {d : TileDType} {sh : TileShape} {off : Op d sh}
    {z : SignedOffset sh (sizeOf off)} (hz : off.signedOffset? = some z)
    (h : off.FlattenOk) : z.op.FlattenOk :=
  Op.signedOffset?_induct (P := fun e => e.FlattenOk)
    (fun _ _ h => by simp only [Op.FlattenOk] at h; exact h.2)
    (fun _ h => by simpa only [Op.FlattenOk] using h)
    (fun _ _ _ h => by simp only [Op.FlattenOk] at h; exact h.2) off z hz h

theorem Op.signedOffset?_flattenOkR {d : TileDType} {sh : TileShape} {off : Op d sh}
    {z : SignedOffset sh (sizeOf off)} (hz : off.signedOffset? = some z)
    (h : off.FlattenOkR) : z.op.FlattenOkR :=
  Op.signedOffset?_induct (P := fun e => e.FlattenOkR)
    (fun _ _ h => by simp only [Op.FlattenOkR] at h; exact h.2)
    (fun _ h => by simpa only [Op.FlattenOkR] using h)
    (fun _ _ _ h => by simp only [Op.FlattenOkR] at h; exact h.2) off z hz h

theorem Op.signedOffset?_safeAt {d : TileDType} {sh : TileShape} {off : Op d sh}
    {z : SignedOffset sh (sizeOf off)} {bounds : RegionBounds} {s : BlockState} (hz : off.signedOffset? = some z)
    (h : off.SafeAt bounds s) : z.op.SafeAt bounds s :=
  Op.signedOffset?_induct (P := fun e => e.SafeAt bounds s)
    (fun _ _ h => by simp only [Op.SafeAt] at h; exact h.2)
    (fun _ h => by simpa only [Op.SafeAt] using h)
    (fun _ _ _ h => by simp only [Op.SafeAt] at h; exact h.2) off z hz h

set_option maxHeartbeats 3200000 in
/-- **Op-level bridge**: on the `FlattenOk` fragment, evaluating the
translated op in the flattened state returns the translated value. The
in-bounds obligations come from the #48 `Op.MemorySafe` contract at the
allocation's extents; `hcov` turns "active address below extent" into
membership in the allocation's region list (regions outside it have extent
`0`, so no active access can touch them). -/
theorem FlatAlloc.evalOp_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState),
      e.SafeAt A.extent s → e.FlattenOk → A.UndefShared s →
      evalOp (A.flattenOp e) (A.flattenState s)
        = (evalOp e s).map A.trTile
  | _, _, .const c, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .constFloat fd c, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]
      rw [A.trTileFun_data fd.toTileDType_ne_ptr fd.toTileDType_ne_blockPtr]; rfl
  | _, _, .constNat n, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .constInt n, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .constBool b, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .negInf, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .programId ax, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .numPrograms ax, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .ref d sh n, s, _, _, _ => by
      simp only [flattenOp, evalOp]; rfl
  | _, _, .arange n, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]; rfl
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov seed s hms.1 hok.1 hu,
        evalOp_flatten A hd hcov c0 s hms.2.1 hok.2.1 hu,
        evalOp_flatten A hd hcov c1 s hms.2.2.1 hok.2.2.1 hu,
        evalOp_flatten A hd hcov c2 s hms.2.2.2.1 hok.2.2.2.1 hu,
        evalOp_flatten A hd hcov c3 s hms.2.2.2.2 hok.2.2.2.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .uniform32 word, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov word s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .rand cfg seed offsets, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov seed s hms.1 hok.1 hu,
        evalOp_flatten A hd hcov offsets s hms.2 hok.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .randTensor cfg seed offsets, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov seed s hms.1 hok.1 hu,
        evalOp_flatten A hd hcov offsets s hms.2 hok.2 hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .broadcast e sh, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov e s hms hok hu]
      cases evalOp e s <;> rfl
  | _, _, .full sh e, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov e s hms hok hu]
      cases evalOp e s <;> rfl
  | _, _, .withPrecision _ _ a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simpa only [flattenOp, evalOp] using evalOp_flatten A hd hcov a s hms hok hu
  | _, _, .negFloat dtype a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr, Option.map_id, id_eq]
  | _, _, .absFloat dtype a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr, Option.map_id, id_eq]
  | _, _, .floatToInt _ src _ a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, A.flattenState_toSignedInt, evalOp_flatten A hd hcov a s hms.1 hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .floatToNat _ src _ a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, A.flattenState_toUnsignedInt, evalOp_flatten A hd hcov a s hms.1 hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .castFloat src dst a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .castFloatTowardZero src dst a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data src.toTileDType_ne_ptr src.toTileDType_ne_blockPtr,
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .add nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .sub nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .mul nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .div nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .divRN bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .floorDiv nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .mod nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
  | _, _, .lt nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .le nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .eq nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .gt nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .ge nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .ne nd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data nd.ne_ptr nd.ne_blockPtr,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitAnd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitOr bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitXor bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftLeft bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftIn t left bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb, _⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp, A.flattenState_shiftLane,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .shiftRight bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolAnd bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolOr bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .max2 bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .maximumFloat dtype bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .minimumFloat dtype bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .pow bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdevicePowi bc a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .dot a b _, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .dotTyped left right out a b _, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data left.toTileDType_ne_ptr left.toTileDType_ne_blockPtr,
        A.trTileFun_data right.toTileDType_ne_ptr right.toTileDType_ne_blockPtr,
        A.trTileFun_data out.toTileDType_ne_ptr out.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .dotAcc left right out a b acc _, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb, hmc⟩ := hms
      obtain ⟨hka, hkb, hkc⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        evalOp_flatten A hd hcov acc s hmc hkc hu,
        A.trTileFun_data left.toTileDType_ne_ptr left.toTileDType_ne_blockPtr,
        A.trTileFun_data right.toTileDType_ne_ptr right.toTileDType_ne_blockPtr,
        A.trTileFun_data out.toTileDType_ne_ptr out.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .dotInt a b _, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .exp a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceExp a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceLog a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceExpm1 a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceTanh a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceLog1p a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .exp2 a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .log a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .log2 a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sigmoid a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sqrtRN a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .rsqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .libdeviceRsqrt a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .tanh a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sin a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .cos a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .tan a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .atan a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .cosh a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sinh a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .erf a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .minPosInf a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .boolNot a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .natToReal a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .intToReal a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castNatToInt a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castIntToNat a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .castRealToInt8 a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms.1 hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .decodeFloat8E5 dst a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data dst.toTileDType_ne_ptr dst.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .sort ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitonicMerge descending ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .sortInt ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .bitonicMergeInt descending ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .scan op ax dir a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .scanInt op ax dir a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMax ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMaxInt ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMaxTyped dtype ax a _, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .argMin ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMin ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMax ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMaxNat ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceMaxInt ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumInt ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSum ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .real) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumBool ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceBitNat bitOp ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .reduceSumTyped dtype ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .reduceMaxTyped dtype ax kd a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .indexedMaxValue dtype ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data dtype.toTileDType_ne_ptr dtype.toTileDType_ne_blockPtr,
        Option.map_id, id_eq]
  | _, _, .where c a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmc, hma, hmb⟩ := hms
      obtain ⟨hkc, hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov c s hmc hkc hu,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOp c s <;> cases evalOp a s <;> cases evalOp b s <;>
        simp [A.trTile_select]
  | _, _, .ite c a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmc, hma, hmb⟩ := hms
      obtain ⟨hkc, hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov c s hmc hkc hu,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide), Option.map_id, id_eq]
      cases hvc : evalOp c s with
      | none => rfl
      | some vc => by_cases hb : vc.data PUnit.unit = true <;> simp [hb]
  | _, _, .natRequire c a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmc, hma⟩ := hms
      obtain ⟨hkc, hka⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov c s hmc hkc hu,
        evalOp_flatten A hd hcov a s hma hka hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .intRequire c a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmc, hma⟩ := hms
      obtain ⟨hkc, hka⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov c s hmc hkc hu,
        evalOp_flatten A hd hcov a s hma hka hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .intFit t a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .natFit t a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
  | _, _, .transpose a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu]
      cases evalOp a s <;> simp [A.trTile_transpose]
  | _, _, .reshape outSh a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨⟨h1, h2⟩, hka⟩ := hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hka hu,
        A.trTileFun_data h1 h2, Option.map_id, id_eq]
  | _, _, .remap outSh f a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu]
      cases evalOp a s <;> rfl
  | _, _, .join a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu]
      cases evalOp a s <;> cases evalOp b s <;> simp [A.trTile_join]
  | _, _, .gather outSh f a b, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hma, hmb⟩ := hms
      obtain ⟨⟨h1, h2⟩, hka, hkb⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov a s hma hka hu,
        evalOp_flatten A hd hcov b s hmb hkb hu,
        A.trTileFun_data h1 h2, A.trTileFun_data (d := .int) (by decide) (by decide),
        Option.map_id, id_eq]
  | _, _, .split side a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu]
      cases evalOp a s <;> rfl
  | _, _, .expandDim ax a, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov a s hms hok hu]
      cases evalOp a s <;> rfl
  | _, _, .ptrBase r, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]
      exact congrArg some (Tile.ext fun i => by
        show ((Region.cast A.flat : RegionName), (0 : Int) + ((A.base (Region.cast r) : Nat) : Int))
            = (A.flat, ((A.base (Region.cast r) : Nat) : Int) + 0)
        simp)
  | _, _, .ptrAdd bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmp, hmo⟩ := hms
      obtain ⟨hkp, hko⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov p s hmp hkp hu,
        evalOp_flatten A hd hcov o s hmo hko hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOp p s <;> cases evalOp o s <;> simp [A.trTile_ptrAdd]
  | _, _, .ptrAddInt bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmp, hmo⟩ := hms
      obtain ⟨hkp, hko⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov p s hmp hkp hu,
        evalOp_flatten A hd hcov o s hmo hko hu,
        A.trTileFun_data (d := .int) (by decide) (by decide), Option.map_id, id_eq]
      cases evalOp p s <;> cases evalOp o s <;> simp [A.trTile_ptrAddInt]
  | _, _, .ptrSub bc p o, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hkp, hko, _⟩ := hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov p s hms.1 hkp hu,
        evalOp_flatten A hd hcov o s hms.2 hko hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
      cases evalOp p s <;> cases evalOp o s <;> simp [A.trTile_ptrSub]
  | _, _, .makeBlockPtr r bo ps bs strides offs, s, _, _, _ => by
      simp only [flattenOp, evalOp, Option.map_some]
      simp [FlatAlloc.trTile, FlatAlloc.trCarrier, FlatAlloc.addr]
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov bo s hms hok hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide), Option.map_id, id_eq]
      cases hbo : evalOp bo s with
      | none => rfl
      | some b =>
          simp [Tile.bop, NumericDType.nat_add, FlatAlloc.trTile,
            FlatAlloc.trCarrier, FlatAlloc.addr]
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hkb, hkoffs⟩ := hok
      obtain ⟨hmb, hmoffs⟩ := hms
      have hmem : ∀ off ∈ offs,
          evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s :=
        fun off hoff => by
          rw [evalOp_flatten A hd hcov off s (hmoffs off hoff)
              (hkoffs off hoff) hu,
            A.trTileFun_data (d := .nat) (by decide) (by decide),
            Option.map_id, id_eq]
      have hattach : (offs.attach.map fun o => A.flattenOp o.1)
          = offs.map A.flattenOp := by
        simp
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov bo s hmb hkb hu,
        A.trTileFun_data (d := .nat) (by decide) (by decide),
        Option.map_id, id_eq]
      cases hbo : evalOp bo s with
      | none => rfl
      | some b =>
          rw [show (offs.attach.map fun o => A.flattenOp o.1)
              = offs.map A.flattenOp from hattach,
            mapM_data_flatten A (A.flattenState s) s offs hmem]
          cases hoffl : offs.mapM (fun off => do
              let v ← evalOp off s
              some (v.data PUnit.unit)) with
          | none => rfl
          | some offlist =>
              simp [Tile.bop, NumericDType.nat_add, FlatAlloc.trTile,
                FlatAlloc.trCarrier, FlatAlloc.addr]
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs,s,hms,hok,hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hkb,hkstrides,hkoffs⟩ := hok
      obtain ⟨hmb,hmstrides,hmoffs⟩ := hms
      have hstrides : ∀ stride ∈ strides,
          evalOp (A.flattenOp stride) (A.flattenState s)=evalOp stride s :=
        fun stride member => by
          rw [evalOp_flatten A hd hcov stride s (hmstrides stride member) (hkstrides stride member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hoffsets : ∀ off ∈ offs,
          evalOp (A.flattenOp off) (A.flattenState s)=evalOp off s :=
        fun off member => by
          rw [evalOp_flatten A hd hcov off s (hmoffs off member) (hkoffs off member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hattachS : (strides.attach.map fun value => A.flattenOp value.1)=strides.map A.flattenOp := by simp
      have hattachO : (offs.attach.map fun value => A.flattenOp value.1)=offs.map A.flattenOp := by simp
      simp only [flattenOp,evalOp,
        evalOp_flatten A hd hcov bo s hmb hkb hu,
        A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      cases hbase : evalOp bo s with
      | none => rfl
      | some base =>
          rw [hattachS,mapM_data_flatten A (A.flattenState s) s strides hstrides]
          cases hstride : strides.mapM (fun stride => do
              let value ← evalOp stride s
              some (value.data PUnit.unit)) with
          | none => rfl
          | some strideValues =>
              rw [hattachO,mapM_data_flatten A (A.flattenState s) s offs hoffsets]
              cases hoffset : offs.mapM (fun off => do
                  let value ← evalOp off s
                  some (value.data PUnit.unit)) with
              | none => rfl
              | some offsetValues =>
                  simp [Tile.bop,NumericDType.add,FlatAlloc.trTile,FlatAlloc.trCarrier,FlatAlloc.addr]
  | _, _, .makeBlockPtrDynShape r bo ps bs strides offs,s,hms,hok,hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hkb,hkshape,hkstrides,hkoffs⟩ := hok
      obtain ⟨hmb,hmshape,hmstrides,hmoffs⟩ := hms
      have hshape : ∀ extent ∈ ps,
          evalOp (A.flattenOp extent) (A.flattenState s)=evalOp extent s :=
        fun extent member => by
          rw [evalOp_flatten A hd hcov extent s (hmshape extent member) (hkshape extent member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hstrides : ∀ stride ∈ strides,
          evalOp (A.flattenOp stride) (A.flattenState s)=evalOp stride s :=
        fun stride member => by
          rw [evalOp_flatten A hd hcov stride s (hmstrides stride member) (hkstrides stride member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hoffsets : ∀ off ∈ offs,
          evalOp (A.flattenOp off) (A.flattenState s)=evalOp off s :=
        fun off member => by
          rw [evalOp_flatten A hd hcov off s (hmoffs off member) (hkoffs off member) hu,
            A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      have hattachE : (ps.attach.map fun value => A.flattenOp value.1)=ps.map A.flattenOp := by simp
      have hattachS : (strides.attach.map fun value => A.flattenOp value.1)=strides.map A.flattenOp := by simp
      have hattachO : (offs.attach.map fun value => A.flattenOp value.1)=offs.map A.flattenOp := by simp
      simp only [flattenOp,evalOp,
        evalOp_flatten A hd hcov bo s hmb hkb hu,
        A.trTileFun_data (d:=.int) (by decide) (by decide),Option.map_id,id_eq]
      cases hbase : evalOp bo s with
      | none => rfl
      | some base =>
          rw [hattachE,mapM_data_flatten A (A.flattenState s) s ps hshape]
          cases hextent : ps.mapM (fun extent => do
              let value ← evalOp extent s
              some (value.data PUnit.unit)) with
          | none => rfl
          | some extentValues =>
              rw [hattachS,mapM_data_flatten A (A.flattenState s) s strides hstrides]
              cases hstride : strides.mapM (fun stride => do
                  let value ← evalOp stride s
                  some (value.data PUnit.unit)) with
              | none => rfl
              | some strideValues =>
                  rw [hattachO,mapM_data_flatten A (A.flattenState s) s offs hoffsets]
                  cases hoffset : offs.mapM (fun off => do
                      let value ← evalOp off s
                      some (value.data PUnit.unit)) with
                  | none => rfl
                  | some offsetValues =>
                      simp [Tile.bop,NumericDType.add,FlatAlloc.trTile,FlatAlloc.trCarrier,FlatAlloc.addr]
  | _, _, .advanceBlockPtr p ds, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      simp only [flattenOp, evalOp, evalOp_flatten A hd hcov p s hms hok hu]
      cases evalOp p s <;>
        simp [FlatAlloc.trTile, FlatAlloc.trCarrier_advance]
  | _, _, .advanceBlockPtrDyn p ds, s, hms, hok, hu => by
      simp only [Op.SafeAt] at hms
      simp only [Op.FlattenOk] at hok
      obtain ⟨hmp, hmd⟩ := hms
      obtain ⟨hkp, hkd⟩ := hok
      have hmem : ∀ d ∈ ds,
          evalOp (A.flattenOp d) (A.flattenState s) = evalOp d s :=
        fun d hd' => by
          rw [evalOp_flatten A hd hcov d s (hmd d hd') (hkd d hd') hu,
            A.trTileFun_data (d := .int) (by decide) (by decide),
            Option.map_id, id_eq]
      simp only [flattenOp, evalOp,
        evalOp_flatten A hd hcov p s hmp hkp hu]
      cases hp : evalOp p s with
      | none => rfl
      | some ptrs =>
          rw [mapM_data_flatten A (A.flattenState s) s ds hmem]
          cases ds.mapM (fun d => do
              let v ← evalOp d s
              some (v.data PUnit.unit)) <;>
            simp [FlatAlloc.trTile, FlatAlloc.trCarrier_advance]
  | _, _, .load d mem mask padding, s, hms, hok, hu => by
      rw [FlatAlloc.flattenOp_load (padding := padding)]
      cases mem with
      | region r off =>
          cases mask with
          | none =>
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHoff : evalOp (A.flattenOp off) (A.flattenState s)
                  = evalOp off s := by
                rw [evalOp_flatten A hd hcov off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hoffs : evalOp off s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    evalOp_shiftAdd, IHoff, hoffs]
              | some offs =>
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOp, evalOp_shiftAdd, IHoff, hoffs, Option.map_some]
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
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHoff : evalOp (A.flattenOp off) (A.flattenState s)
                  = evalOp off s := by
                rw [evalOp_flatten A hd hcov off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHz : ∀ z, off.signedOffset? = some z →
                  evalOp (A.flattenOp z.op) (A.flattenState s) = evalOp z.op s := by
                intro z hz
                have := z.small
                rw [evalOp_flatten A hd hcov z.op s
                    (Op.signedOffset?_safeAt hz hmsmem) (Op.signedOffset?_flattenOk hz hokmem) hu,
                  A.trTileFun_data (d := .int) (by decide) (by decide),
                  Option.map_id, id_eq]
              simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
              rw [evalOp_load_region_mask, evalOp_load_region_mask, evalOp_shiftAdd, IHoff, IHm]
              cases hoffs : evalOp off s with
              | none => rfl
              | some offs =>
                  simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some]
                  rw [A.signedLanes_shiftAdd _ off s offs IHz]
                  cases hlanes : off.signedLanes s offs with
                  | none => rfl
                  | some lanes =>
                  cases hm : evalOp m s with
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
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHoff : evalOp (A.flattenOp off) (A.flattenState s)
                  = evalOp off s := by
                rw [evalOp_flatten A hd hcov off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOp (A.flattenOp other) (A.flattenState s)
                  = evalOp other s := by
                rw [evalOp_flatten A hd hcov other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hoffs : evalOp off s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    evalOp_shiftAdd, IHoff, hoffs]
              | some offs =>
                  cases hm : evalOp m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, evalOp_shiftAdd, IHoff, hoffs, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOp, evalOp_shiftAdd, IHoff, hoffs, IHm, hm,
                            IHo, ho]
                      | some os =>
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOp, evalOp_shiftAdd,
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
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOp, IHp, hps, Option.map_some]
                  have hv : ps.ptrLanesValid (fun _ => true) = true :=
                    (Tile.ptrLanesValid_iff _ _).2 fun i _ => (haddr.2 ps hps i trivial).1
                  simp only [Option.bind_eq_bind, Option.bind_some, hv,
                    A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                  have hbound : (ps.data i).2.toNat < A.extent (ps.data i).1 :=
                    (haddr.2 ps hps i trivial).2
                  have hreg : (ps.data i).1 ∈ A.regions := by
                    by_contra hnr
                    rw [hcov _ hnr] at hbound
                    exact absurd hbound (Nat.not_lt_zero _)
                  show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                      ((A.trTile ps).data i).2.toNat
                    = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                  rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr.2 ps hps i trivial).1,
                    A.flattenState_readMemValue hd s hreg hbound d hdt,
                    A.trCarrier_data hdt.1 hdt.2]
          | mask m =>
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOp m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm, Option.map_some]
                      have hv : ps.ptrLanesValid (fun i => ms.data i) = true :=
                        (Tile.ptrLanesValid_iff _ _).2 fun i hi =>
                          (haddr.2 ps hps i ⟨ms, hm, hi⟩).1
                      simp only [Option.bind_eq_bind, Option.bind_some, hv,
                        A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                      by_cases hact : ms.data i = true
                      · have hbound : (ps.data i).2.toNat < A.extent (ps.data i).1 :=
                          (haddr.2 ps hps i ⟨ms, hm, hact⟩).2
                        have hreg : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hbound
                          exact absurd hbound (Nat.not_lt_zero _)
                        simp only [hact, ite_true]
                        show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                            ((A.trTile ps).data i).2.toNat
                          = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                        rw [A.trTile_ptr_region,
                          A.trTile_ptr_toNat ps i (haddr.2 ps hps i ⟨ms, hm, hact⟩).1,
                          A.flattenState_readMemValue hd s hreg hbound d hdt,
                          A.trCarrier_data hdt.1 hdt.2]
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, ite_false]
                        exact A.flattenState_unspecifiedValue hu hdt (ps.data i).1 rfl
          | maskOther m other =>
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOp (A.flattenOp other) (A.flattenState s)
                  = evalOp other s := by
                rw [evalOp_flatten A hd hcov other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOp m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOp, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOp, IHp, hps, IHm, hm,
                            IHo, ho, Option.map_some]
                          have hv : ps.ptrLanesValid (fun i => ms.data i) = true :=
                            (Tile.ptrLanesValid_iff _ _).2 fun i hi =>
                              (haddr.2 ps hps i ⟨ms, hm, hi⟩).1
                          simp only [Option.bind_eq_bind, Option.bind_some, hv,
                            A.ptrLanesValid_trTile ps _ hv, ite_true, Option.map_some]
                          refine congrArg some (Tile.ext fun i => ?_)
                          simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                          by_cases hact : ms.data i = true
                          · have hbound : (ps.data i).2.toNat
                                < A.extent (ps.data i).1 :=
                              (haddr.2 ps hps i ⟨ms, hm, hact⟩).2
                            have hreg : (ps.data i).1 ∈ A.regions := by
                              by_contra hnr
                              rw [hcov _ hnr] at hbound
                              exact absurd hbound (Nat.not_lt_zero _)
                            simp only [hact, ite_true]
                            show (A.flattenState s).readMemValue d ((A.trTile ps).data i).1
                                ((A.trTile ps).data i).2.toNat
                              = A.trCarrier d (s.readMemValue d (ps.data i).1 (ps.data i).2.toNat)
                            rw [A.trTile_ptr_region,
                              A.trTile_ptr_toNat ps i (haddr.2 ps hps i ⟨ms, hm, hact⟩).1,
                              A.flattenState_readMemValue hd s hreg hbound
                                d hdt,
                              A.trCarrier_data hdt.1 hdt.2]
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, ite_false]
                            rw [A.trCarrier_data hdt.1 hdt.2]
      | blockPtr p bc =>
          cases mask with
          | none =>
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  have hv : ps.blockLanesValid bc (fun _ => true) = true :=
                    (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i trivial hb).1
                  simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                    evalOp, IHp, hps, Option.map_some, hv,
                    A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                  simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                  by_cases hib : (ps.data i).inBounds
                      (TileShape.indexToList _ i) bc = true
                  · have hbound := haddr.2 ps hps i trivial hib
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
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hokmask⟩ := hok
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOp m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      have hv : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                        (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
                      simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm, Option.map_some, hv,
                        A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                      simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                      by_cases hact : ms.data i = true
                      · simp only [hact, ite_true]
                        by_cases hib : (ps.data i).inBounds
                            (TileShape.indexToList _ i) bc = true
                        · have hbound := haddr.2 ps hps i ⟨ms, hm, hact⟩ hib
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
              simp only [Op.SafeAt] at hms
              simp only [Op.FlattenOk] at hok
              replace hok := hok.2
              obtain ⟨hdt, hokmem, hkm, hko⟩ := hok
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveAddressSafe,
                memAccessActiveAddressSafe, Op.PointerAddressesSafeOn] at haddr
              have IHp := evalOp_flatten A hd hcov p s hmsmem hokmem hu
              have IHm : evalOp (A.flattenOp m) (A.flattenState s)
                  = evalOp m s := by
                rw [evalOp_flatten A hd hcov m s hmm hkm hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]
              have IHo : evalOp (A.flattenOp other) (A.flattenState s)
                  = evalOp other s := by
                rw [evalOp_flatten A hd hcov other s hmo hko hu,
                  A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq]
              cases hps : evalOp p s with
              | none =>
                  simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask, evalOp,
                    IHp, hps]
              | some ps =>
                  cases hm : evalOp m s with
                  | none =>
                      simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                        evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s with
                      | none =>
                          simp [FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
                            evalOp, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          have hv : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                            (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
                          simp only [FlatAlloc.flattenAccess,
                            FlatAlloc.flattenMask, evalOp, IHp, hps, IHm, hm,
                            IHo, ho, Option.map_some, hv,
                            A.blockLanesValid_trTile ps _ _ hv, ite_true, Option.bind_some, Option.bind_eq_bind]
                          refine congrArg some (Tile.ext fun i => ?_)
                          simp only [reduceIte, FlatAlloc.trTile, Region.cast_cast, Region.cast_self]
                          simp only [A.trCarrier_blockPtr_region, A.trCarrier_blockPtr_inBounds]
                          by_cases hact : ms.data i = true
                          · simp only [hact, ite_true]
                            by_cases hib : (ps.data i).inBounds
                                (TileShape.indexToList _ i) bc = true
                            · have hbound := haddr.2 ps hps i ⟨ms, hm, hact⟩ hib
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

/-! ## State-level commutation (B3a)

The write-side counterparts of the read lemmas above: flattening commutes
with `setReg` and with a single in-bounds `writeMemTyped`. -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- Soundness of `decode`: a successful decode names a listed region, the
offset is in bounds, and re-encoding recovers the flat offset. -/
theorem decode_sound {o' : Nat} {r : RegionName} {o : Nat}
    (h : A.decode o' = some (r, o)) :
    r ∈ A.regions ∧ o' = A.addr r o ∧ o < A.extent r := by
  unfold decode at h
  cases hfind : A.regions.find? fun r2 =>
      decide (A.base r2 ≤ o' ∧ o' < A.base r2 + A.extent r2) with
  | none => rw [hfind] at h; simp at h
  | some r2 =>
      rw [hfind] at h
      simp only [Option.map_some, Option.some_inj] at h
      have hmem := List.mem_of_find?_eq_some hfind
      have hpred := List.find?_some hfind
      simp only [decide_eq_true_eq] at hpred
      rw [Prod.mk.injEq] at h
      obtain ⟨hr2, ho2⟩ := h
      subst hr2
      subst ho2
      refine ⟨hmem, ?_, ?_⟩
      · show o' = A.base r2 + (o' - A.base r2)
        omega
      · omega

/-- Reading the flat image of a single-cell update: the updated flat offset
sees the translated new cell; every other offset reads as before. -/
theorem readFlat_update (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (cell : MemCell) (o' : Nat) :
    A.readFlat { s with mem := fun rr oo =>
        if rr = r ∧ oo = o then cell else s.mem rr oo } o'
      = if o' = A.addr r o then A.trCell cell else A.readFlat s o' := by
  unfold readFlat
  cases hdec : A.decode o' with
  | none =>
      have hne : o' ≠ A.addr r o := fun he => by
        rw [he, A.decode_addr hd hr ho] at hdec
        simp at hdec
      rw [ite_eq_right hne]
  | some ro =>
      obtain ⟨r2, o2⟩ := ro
      obtain ⟨hr2, henc, ho2⟩ := A.decode_sound hdec
      by_cases he : o' = A.addr r o
      · rw [ite_eq_left he]
        rw [he, A.decode_addr hd hr ho] at hdec
        have h2 := Option.some_inj.mp hdec
        rw [Prod.mk.injEq] at h2
        obtain ⟨rfl, rfl⟩ := h2
        simp
      · rw [ite_eq_right he]
        have hcell : ¬(r2 = r ∧ o2 = o) := by
          rintro ⟨rfl, rfl⟩
          exact he henc
        simp [hcell]

/-- Flattening commutes with `setReg`. -/
theorem flattenState_setReg (s : BlockState) (n : RegName)
    (d : TileDType) (sh : TileShape) (t : Tile d sh) :
    A.flattenState (s.setReg n d sh t)
      = (A.flattenState s).setReg n d sh (A.trTile t) := by
  refine BlockState.ext (fun _ _ => rfl) (fun d' sh' n' => ?_) (fun _ => rfl)
    (fun _ _ => rfl) (fun _ => rfl)
  show A.trRegs ((s.setReg n d sh t).regs) d' sh' n' = _
  simp only [BlockState.setReg, trRegs]
  split
  · split
    · split
      · subst_vars; rfl
      · rfl
    · rfl
  · rfl

/-- Flattening commutes with a single in-bounds typed write: writing `(r, o)`
in the source is writing `(flat, base r + o)` (with the translated value) in
the image. -/
theorem flattenState_writeMemTyped (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (d : TileDType) (v : TileCarrier d) :
    A.flattenState (s.writeMemTyped d r o v)
      = (A.flattenState s).writeMemTyped d A.flat (A.addr r o)
          (A.trCarrier d v) := by
  cases d <;>
  · refine BlockState.ext (fun r' o' => ?_) (fun _ _ _ => rfl) (fun _ => rfl)
      (fun _ _ => rfl) (fun _ => rfl)
    show (if r' = A.flat then A.readFlat _ o' else MemCell.real 0) = _
    simp only [BlockState.writeMemTyped, BlockState.writeMemAs]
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

end FlatAlloc





/-- Address-form children are in the covered fragment. -/
def MemAccess.FlattenOkC :
    {d : TileDType} → {sh : TileShape} → MemAccess d sh → Prop
  | _, _, .region _ off => off.FlattenOk
  | _, _, .ptr p => p.FlattenOk
  | _, _, .blockPtr p _ => p.FlattenOk

/-- Mask children are in the covered fragment. -/
def MaskOpt.FlattenOkC :
    {d : TileDType} → {sh : TileShape} → MaskOpt d sh → Prop
  | _, _, .none => True
  | _, _, .mask m => m.FlattenOk
  | _, _, .maskOther m o => m.FlattenOk ∧ o.FlattenOk

/-- Address-form children are safe at `s`. -/
def MemAccess.SafeAt (bounds : RegionBounds) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MemAccess d sh → Prop
  | _, _, .region _ off => off.SafeAt bounds s
  | _, _, .ptr p => p.SafeAt bounds s
  | _, _, .blockPtr p _ => p.SafeAt bounds s

/-- Mask children are safe at `s`. -/
def MaskOpt.SafeAt (bounds : RegionBounds) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MaskOpt d sh → Prop
  | _, _, .none => True
  | _, _, .mask m => m.SafeAt bounds s
  | _, _, .maskOther m o => m.SafeAt bounds s ∧ o.SafeAt bounds s

/-! ## Per-execution statement safety (bridge v1.2, continued) -/

mutual

/-- Per-execution safety: the statement's own accesses are in bounds in the
state it runs in, and every successor state reached by the actual execution
is recursively safe. A failing step has no successors to constrain. -/
def Stmt.TraceSafe (bounds : RegionBounds) : Stmt → BlockState → Prop
  | .assign _ _ _ e, s => e.SafeAt bounds s
  | .store _ _ mem val mask, s =>
      mem.SafeAt bounds s ∧ val.SafeAt bounds s ∧ mask.SafeAt bounds s ∧
      mem.ActiveAddressSafe bounds s (mask.Active s)
  | .atomicAdd _ _ mem val mask _, s =>
      mem.SafeAt bounds s ∧ val.SafeAt bounds s ∧ mask.SafeAt bounds s ∧
      mem.ActiveAddressSafe bounds s (mask.Active s)
  | .atomicRMW _ _ _ mem input extra mask _ _, s =>
      mem.SafeAt bounds s ∧ input.SafeAt bounds s ∧
      extra.elim True (·.SafeAt bounds s) ∧ mask.SafeAt bounds s ∧
      mem.ActiveAddressSafe bounds s (mask.Active s)
  | .forLoop idx n body, s => Stmt.forLoopTraceSafe bounds idx 0 n body s
  | .forRange idx start stop step body, s =>
      Stmt.forRangeTraceSafe bounds idx start stop step body s
  | .forRangeDyn idx start stop step body, s =>
      start.SafeAt bounds s ∧ stop.SafeAt bounds s ∧ step.SafeAt bounds s ∧
      (match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            Stmt.forRangeTraceSafe bounds idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .forRangeInt idx start stop step body, s =>
      start.SafeAt bounds s ∧ stop.SafeAt bounds s ∧ step.SafeAt bounds s ∧
      (match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            Stmt.forRangeIntTraceSafe bounds idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .whileLoop c body, s => ∀ n, Stmt.whileTraceSafe bounds c body n s
  | .ifThen c body, s =>
      c.SafeAt bounds s ∧
      (match evalOp c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceSafeList bounds body s
                     else True
        | none => True)
  | .ifThenElse c tb eb, s =>
      c.SafeAt bounds s ∧
      (match evalOp c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceSafeList bounds tb s
                     else Stmt.TraceSafeList bounds eb s
        | none => True)
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- Per-execution safety for a statement list. -/
def Stmt.TraceSafeList (bounds : RegionBounds) : List Stmt → BlockState → Prop
  | [], _ => True
  | st :: rest, s =>
      st.TraceSafe bounds s ∧
      (match stepStmt st s with
        | some s' => Stmt.TraceSafeList bounds rest s'
        | none => True)
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forLoop` unrolling. -/
def Stmt.forLoopTraceSafe (bounds : RegionBounds) (idx : RegName)
    (start n : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if start < n then
    Stmt.TraceSafeList bounds body (s.setReg idx .nat [] (Tile.scalar start)) ∧
    (match stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
      | some s' => Stmt.forLoopTraceSafe bounds idx (start + 1) n body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forRange` unrolling. -/
def Stmt.forRangeTraceSafe (bounds : RegionBounds) (idx : RegName)
    (cur stop step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if cur < stop ∧ step = 0 then True
  else if cur < stop then
    Stmt.TraceSafeList bounds body (s.setReg idx .nat [] (Tile.scalar cur)) ∧
    (match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeTraceSafe bounds idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

def Stmt.forRangeIntTraceSafe (bounds : RegionBounds) (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if cur < stop ∧ step = 0 then True
  else if cur < stop then
    Stmt.TraceSafeList bounds body (s.setReg idx .int [] (Tile.scalar cur)) ∧
    (match stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeIntTraceSafe bounds idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety of the first `fuel` tests of a `while` loop and of
the iterations between them. A loop is safe when this holds for every
`fuel`. -/
def Stmt.whileTraceSafe (bounds : RegionBounds) (c : Op .bool []) (body : List Stmt)
    (fuel : Nat) (s : BlockState) : Prop :=
  match fuel with
  | 0 => True
  | fuel + 1 =>
      c.SafeAt bounds s ∧
      (match evalOp c s with
        | some vc =>
            if vc.data PUnit.unit then
              Stmt.TraceSafeList bounds body s ∧
              (match stepStmts body s with
                | some s' => Stmt.whileTraceSafe bounds c body fuel s'
                | none => True)
            else True
        | none => True)
  termination_by (sizeOf body, fuel)
  decreasing_by all_goals (first | omega | (simp_wf; omega))

end


/-- Introduction form for `TraceSafeList` at a cons: prove the head safe and
the tail safe for whatever successor the step actually produces. -/
theorem Stmt.TraceSafeList.cons_intro {bounds : RegionBounds} {st : Stmt}
    {rest : List Stmt} {s : BlockState}
    (h1 : st.TraceSafe bounds s)
    (h2 : ∀ s', stepStmt st s = some s' →
      Stmt.TraceSafeList bounds rest s') :
    Stmt.TraceSafeList bounds (st :: rest) s := by
  rw [Stmt.TraceSafeList]
  refine ⟨h1, ?_⟩
  cases h : stepStmt st s with
  | none => trivial
  | some s' => exact h2 s' h

/-- `TraceSafeList` of `[]` is trivial (registered for terminal steps). -/
theorem Stmt.TraceSafeList.nil_intro {bounds : RegionBounds}
    {s : BlockState} : Stmt.TraceSafeList bounds [] s := by
  rw [Stmt.TraceSafeList]
  trivial

/-- Kernel-level per-execution safety. -/
def Kernel.TraceSafe (bounds : RegionBounds) (k : Kernel)
    (s : BlockState) : Prop :=
  Stmt.TraceSafeList bounds k.body s


/-! ## atomicRMW support (bridge v1.2)

Every op but `add` is live (`RMWOp.apply` returns `none` on `add`), and the event record never enters the final state, so
the commutation only tracks the `(state, returned value)` pair. The `cas`
cell-equality test survives relocation on every data dtype: the translation
preserves the dtype tag, so tag-mismatched comparisons stay `false` on both
sides and tag-matched data cells translate identically. -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- Flattening commutes with a single in-bounds raw-cell write. -/
theorem flattenState_writeCell (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (cell : MemCell) :
    A.flattenState (s.writeCell r o cell)
      = (A.flattenState s).writeCell A.flat (A.addr r o) (A.trCell cell) := by
  refine BlockState.ext (fun r' o' => ?_) (fun _ _ _ => rfl) (fun _ => rfl)
    (fun _ _ => rfl) (fun _ => rfl)
  show (if r' = A.flat then A.readFlat _ o' else MemCell.real 0) = _
  simp only [BlockState.writeCell]
  by_cases hrf : r' = A.flat
  · subst hrf
    rw [ite_eq_left rfl, A.readFlat_update hd s hr ho]
    by_cases heq : o' = A.addr r o
    · subst heq
      rw [ite_eq_left rfl, ite_eq_left ⟨rfl, rfl⟩]
    · rw [ite_eq_right heq, ite_eq_right (fun h => heq h.2)]
      show A.readFlat s o'
          = if A.flat = A.flat then A.readFlat s o' else MemCell.real 0
      rw [ite_eq_left rfl]
  · rw [ite_eq_right hrf, ite_eq_right (fun h => hrf h.1)]
    show MemCell.real 0
        = if r' = A.flat then A.readFlat s o' else MemCell.real 0
    rw [ite_eq_right hrf]

/-- On data dtypes the cell translation reflects equality with a data cell
(the translation preserves the dtype tag). -/
theorem trCell_eq_data_iff {d : TileDType} (h1 : d ≠ .ptr)
    (h2 : d ≠ .blockPtr) (old : MemCell) (v : TileCarrier d) :
    A.trCell old = MemCell.of d v ↔ old = MemCell.of d v := by
  constructor
  · intro h
    obtain ⟨cd, w⟩ := old
    have htag : cd = d := congrArg Sigma.fst h
    subst htag
    rw [show A.trCell ⟨cd, w⟩ = ⟨cd, A.trCarrier cd w⟩ from rfl,
      A.trCarrier_data h1 h2] at h
    exact h
  · intro h
    rw [h]
    show ⟨d, A.trCarrier d v⟩ = MemCell.of d v
    rw [A.trCarrier_data h1 h2]
    rfl

/-- `BlockState.rmwReturnedValue` only reads the `result` cell through `readAs`, so a
translated result cell returns the same data value. -/
theorem BlockState.rmwReturnedValue_trCell {d : TileDType} (h1 : d ≠ .ptr)
    (h2 : d ≠ .blockPtr) (ev : RMWEvent) :
    BlockState.rmwReturnedValue d { ev with result := ev.result.map A.trCell }
      = BlockState.rmwReturnedValue d ev := by
  unfold BlockState.rmwReturnedValue
  cases hres : ev.result with
  | none => rfl
  | some cell =>
      simp only [Option.map_some]
      rw [A.readAs_trCell]
      cases hread : cell.readAs d with
      | none => rfl
      | some v =>
          simp only [Option.map_some]
          rw [A.trCarrier_data h1 h2]

/-- One in-bounds RMW commutes with flattening on the `(state, ret)` pair,
for every op with an update (`apply` is `none` on `add`). -/
theorem flattenState_atomicRMWAt (hd : A.Disjoint) (s : BlockState)
    {r : RegionName} (hr : r ∈ A.regions) {o : Nat} (ho : o < A.extent r)
    (op : RMWOp) {d : TileDType} (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    (input : TileCarrier d) (extra : Option (TileCarrier d)) :
    ((A.flattenState s).atomicRMWAt op d A.flat (A.addr r o) input extra).map
        (fun x => (x.1, x.2.1))
      = (s.atomicRMWAt op d r o input extra).map
        (fun x => (A.flattenState x.1, x.2.1)) := by
  have htr_of : A.trCell (MemCell.of d input) = MemCell.of d input := by
    show (⟨d, A.trCarrier d input⟩ : MemCell) = MemCell.of d input
    rw [A.trCarrier_data h1 h2]
    rfl
  have hret : ∀ old : MemCell,
      BlockState.rmwReturnedValue d
          (RMWEvent.withObservedResult
            { cell := ((A.flat : RegionName), A.addr r o), op := op,
              input := MemCell.of d input,
              extraInput := extra.map (MemCell.of d) } (A.trCell old))
        = BlockState.rmwReturnedValue d
          (RMWEvent.withObservedResult
            { cell := (r, o), op := op, input := MemCell.of d input,
              extraInput := extra.map (MemCell.of d) } old) := by
    intro old
    unfold BlockState.rmwReturnedValue RMWEvent.withObservedResult
    simp only []
    rw [A.readAs_trCell]
    cases hread : old.readAs d with
    | none => rfl
    | some v =>
        simp only [Option.map_some]
        rw [A.trCarrier_data h1 h2]
  -- `max`, `min`, `and`, `or`, `xor`: the old cell is read at the operand's
  -- type, which flattening does not change for a data cell.
  have hupd : ∀ (op' : RMWOp) (old : MemCell),
      RMWOp.update op' (A.trCell old) (MemCell.of d input)
        = RMWOp.update op' old (MemCell.of d input) := by
    intro op' old
    unfold RMWOp.update
    show ((A.trCell old).readAs d).bind _ = (old.readAs d).bind _
    rw [A.readAs_trCell]
    cases old.readAs d with
    | none => rfl
    | some v =>
        simp only [Option.map_some]
        rw [A.trCarrier_data h1 h2]
  have hcell : ∀ (op' : RMWOp) (old cell : MemCell),
      RMWOp.update op' old (MemCell.of d input) = some cell → A.trCell cell = cell := by
    intro op' old cell h
    unfold RMWOp.update at h
    obtain ⟨held, -, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨c, -, rfl⟩ := Option.map_eq_some_iff.mp h
    show (⟨d, A.trCarrier d c⟩ : MemCell) = MemCell.of d c
    erw [A.trCarrier_data h1 h2]
    rfl
  unfold BlockState.atomicRMWAt
  rw [A.flattenState_mem_addr hd s hr ho]
  cases op with
  | add => rfl
  | max =>
      simp only [RMWOp.apply, hupd]
      cases hu : RMWOp.update .max (s.mem r o) (MemCell.of d input) with
      | none => rfl
      | some cell =>
          refine congrArg some (Prod.ext ?_ ?_)
          · simp only []
            rw [A.flattenState_writeCell hd s hr ho, hcell _ _ _ hu]
          · simp only []
            exact hret (s.mem r o)
  | min =>
      simp only [RMWOp.apply, hupd]
      cases hu : RMWOp.update .min (s.mem r o) (MemCell.of d input) with
      | none => rfl
      | some cell =>
          refine congrArg some (Prod.ext ?_ ?_)
          · simp only []
            rw [A.flattenState_writeCell hd s hr ho, hcell _ _ _ hu]
          · simp only []
            exact hret (s.mem r o)
  | and =>
      simp only [RMWOp.apply, hupd]
      cases hu : RMWOp.update .and (s.mem r o) (MemCell.of d input) with
      | none => rfl
      | some cell =>
          refine congrArg some (Prod.ext ?_ ?_)
          · simp only []
            rw [A.flattenState_writeCell hd s hr ho, hcell _ _ _ hu]
          · simp only []
            exact hret (s.mem r o)
  | or =>
      simp only [RMWOp.apply, hupd]
      cases hu : RMWOp.update .or (s.mem r o) (MemCell.of d input) with
      | none => rfl
      | some cell =>
          refine congrArg some (Prod.ext ?_ ?_)
          · simp only []
            rw [A.flattenState_writeCell hd s hr ho, hcell _ _ _ hu]
          · simp only []
            exact hret (s.mem r o)
  | xor =>
      simp only [RMWOp.apply, hupd]
      cases hu : RMWOp.update .xor (s.mem r o) (MemCell.of d input) with
      | none => rfl
      | some cell =>
          refine congrArg some (Prod.ext ?_ ?_)
          · simp only []
            rw [A.flattenState_writeCell hd s hr ho, hcell _ _ _ hu]
          · simp only []
            exact hret (s.mem r o)
  | xchg =>
      simp only [RMWOp.apply, Option.bind_eq_bind]
      refine congrArg some (Prod.ext ?_ ?_)
      · simp only []
        rw [A.flattenState_writeCell hd s hr ho, htr_of]
      · simp only []
        exact hret (s.mem r o)
  | cas =>
      cases hex : extra with
      | none => rfl
      | some replacement =>
          have htr_rep : A.trCell (MemCell.of d replacement)
              = MemCell.of d replacement := by
            show (⟨d, A.trCarrier d replacement⟩ : MemCell)
                = MemCell.of d replacement
            rw [A.trCarrier_data h1 h2]
            rfl
          simp only [RMWOp.apply, Option.map_some]
          by_cases heq : s.mem r o = MemCell.of d input
          · rw [dite_eq_left heq,
              dite_eq_left ((A.trCell_eq_data_iff h1 h2 _ input).mpr heq)]
            refine congrArg some (Prod.ext ?_ ?_)
            · simp only []
              rw [A.flattenState_writeCell hd s hr ho, htr_rep]
            · simp only []
              exact hret (s.mem r o)
          · rw [dite_eq_right heq,
              dite_eq_right (fun h => heq ((A.trCell_eq_data_iff h1 h2 _ input).mp h))]
            refine congrArg some (Prod.ext ?_ ?_)
            · simp only []
              rw [A.flattenState_writeCell hd s hr ho]
            · simp only []
              exact hret (s.mem r o)

end FlatAlloc


namespace FlatAlloc

variable (A : FlatAlloc)

omit A in
/-- The fold reads the offset of an active lane only. -/
theorem foldAtomicRMWIndices_congr_active {dtype : TileDType} {shape : TileShape}
    (op : RMWOp) (regionFn : TileIndex shape → RegionName)
    (o₁ o₂ : TileIndex shape → Nat) (inputFn : TileIndex shape → TileCarrier dtype)
    (extraFn : Option (TileIndex shape → TileCarrier dtype))
    (active : TileIndex shape → Bool) (h : ∀ i, active i = true → o₁ i = o₂ i) :
    ∀ (l : List (TileIndex shape)) (s : BlockState)
      (retFn : TileIndex shape → TileCarrier dtype),
      foldAtomicRMWIndices op regionFn o₁ inputFn extraFn active l s retFn
        = foldAtomicRMWIndices op regionFn o₂ inputFn extraFn active l s retFn
  | [], _, _ => rfl
  | i :: rest, s, retFn => by
      rw [foldAtomicRMWIndices, foldAtomicRMWIndices]
      by_cases hi : active i = true
      · rw [ite_eq_left hi, ite_eq_left hi, h i hi]
        cases s.atomicRMWAt op dtype (regionFn i) (o₂ i) (inputFn i)
            (extraFn.map (fun f => f i)) with
        | none => rfl
        | some r =>
            exact foldAtomicRMWIndices_congr_active op regionFn o₁ o₂ inputFn extraFn active h
              rest _ _
      · rw [ite_eq_right hi, ite_eq_right hi]
        exact foldAtomicRMWIndices_congr_active op regionFn o₁ o₂ inputFn extraFn active h
          rest s retFn

/-- The RMW fold commutes with flattening: same returned tile, flattened
state, provided every active lane is in bounds. -/
theorem flattenState_foldAtomicRMW (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {sh : TileShape} (op : RMWOp) {d : TileDType}
    (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    (regionFn : TileIndex sh → RegionName) (offsetFn : TileIndex sh → Nat)
    (inputFn : TileIndex sh → TileCarrier d)
    (extraFn : Option (TileIndex sh → TileCarrier d))
    (active : TileIndex sh → Bool) :
    ∀ (l : List (TileIndex sh)) (s : BlockState)
      (retFn : TileIndex sh → TileCarrier d),
      (∀ i ∈ l, active i = true → offsetFn i < A.extent (regionFn i)) →
      foldAtomicRMWIndices op (fun _ => A.flat)
          (fun i => A.addr (regionFn i) (offsetFn i)) inputFn extraFn active
          l (A.flattenState s) retFn
        = (foldAtomicRMWIndices op regionFn offsetFn inputFn extraFn active
            l s retFn).map (fun x => (A.flattenState x.1, x.2))
  | [], s, retFn, _ => rfl
  | j :: rest, s, retFn, hbound => by
      rw [foldAtomicRMWIndices, foldAtomicRMWIndices]
      by_cases hj : active j = true
      · rw [ite_eq_left hj, ite_eq_left hj]
        have hb := hbound j (List.mem_cons_self ..) hj
        have hrj : regionFn j ∈ A.regions := by
          by_contra hnr
          rw [hcov _ hnr] at hb
          exact absurd hb (Nat.not_lt_zero _)
        have hcomm := A.flattenState_atomicRMWAt hd s hrj hb op h1 h2
          (inputFn j) (extraFn.map (fun f => f j))
        cases hsrc : s.atomicRMWAt op d (regionFn j) (offsetFn j) (inputFn j)
            (extraFn.map (fun f => f j)) with
        | none =>
            rw [hsrc] at hcomm
            cases hflat : (A.flattenState s).atomicRMWAt op d A.flat
                (A.addr (regionFn j) (offsetFn j)) (inputFn j)
                (extraFn.map (fun f => f j)) with
            | none => rfl
            | some x =>
                rw [hflat] at hcomm
                exact absurd hcomm (by simp)
        | some x =>
            obtain ⟨s', ret, ev⟩ := x
            rw [hsrc] at hcomm
            cases hflat : (A.flattenState s).atomicRMWAt op d A.flat
                (A.addr (regionFn j) (offsetFn j)) (inputFn j)
                (extraFn.map (fun f => f j)) with
            | none =>
                rw [hflat] at hcomm
                exact absurd hcomm (by simp)
            | some y =>
                obtain ⟨sf', retf, evf⟩ := y
                rw [hflat] at hcomm
                simp only [Option.map_some, Option.some_inj, Prod.mk.injEq]
                  at hcomm
                obtain ⟨hs', hret⟩ := hcomm
                subst hret
                rw [hs']
                exact flattenState_foldAtomicRMW hd hcov op h1 h2 regionFn
                  offsetFn inputFn extraFn active rest s' _
                  (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)
      · rw [ite_eq_right hj, ite_eq_right hj]
        exact flattenState_foldAtomicRMW hd hcov op h1 h2 regionFn offsetFn
          inputFn extraFn active rest s retFn
          (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)

/-- Flattening commutes with the pid-restoring wrapper. -/
theorem flattenState_setPids (s base : BlockState) :
    A.flattenState { s with pids := base.pids }
      = { A.flattenState s with pids := base.pids } := by
  refine BlockState.ext (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ => rfl)
    (fun _ _ => rfl) (fun _ => rfl)

end FlatAlloc

/-! ### atomicRMW `undef` preservation -/

@[simp] theorem BlockState.writeCell_undef (s : BlockState) (r : RegionName)
    (o : Nat) (cell : MemCell) : (s.writeCell r o cell).undef = s.undef := rfl

theorem atomicRMWAt_undef {s s' : BlockState} {op : RMWOp} {d : TileDType}
    {r : RegionName} {o : Nat} {input : TileCarrier d}
    {extra : Option (TileCarrier d)} {ret : TileCarrier d} {ev : RMWEvent}
    (h : s.atomicRMWAt op d r o input extra = some (s', ret, ev)) :
    s'.undef = s.undef := by
  unfold BlockState.atomicRMWAt at h
  simp only [] at h
  cases happ : RMWOp.apply op (s.mem r o)
      { cell := (r, o), op := op, input := MemCell.of d input,
        extraInput := extra.map (MemCell.of d) } with
  | none => rw [happ] at h; exact absurd h (by simp)
  | some x =>
      obtain ⟨nextCell, ev'⟩ := x
      rw [happ] at h
      replace h : some (s.writeCell r o nextCell,
          BlockState.rmwReturnedValue d ev', ev') = some (s', ret, ev) := h
      obtain ⟨h1, -, -⟩ := Prod.mk.injEq .. ▸ Option.some_inj.mp h
      rw [← h1]
      rfl

theorem foldAtomicRMW_undef {sh : TileShape} {op : RMWOp} {d : TileDType}
    {regionFn : TileIndex sh → RegionName} {offsetFn : TileIndex sh → Nat}
    {inputFn : TileIndex sh → TileCarrier d}
    {extraFn : Option (TileIndex sh → TileCarrier d)}
    {active : TileIndex sh → Bool} :
    ∀ (l : List (TileIndex sh)) (s s' : BlockState)
      (retFn : TileIndex sh → TileCarrier d) (rets : Tile d sh),
      foldAtomicRMWIndices op regionFn offsetFn inputFn extraFn active l s
          retFn = some (s', rets) →
      s'.undef = s.undef
  | [], s, s', retFn, rets, h => by
      rw [foldAtomicRMWIndices] at h
      obtain ⟨h1, -⟩ := Prod.mk.injEq .. ▸ Option.some_inj.mp h
      rw [← h1]
  | j :: rest, s, s', retFn, rets, h => by
      rw [foldAtomicRMWIndices] at h
      by_cases hj : active j = true
      · rw [ite_eq_left hj] at h
        cases hstep : s.atomicRMWAt op d (regionFn j) (offsetFn j) (inputFn j)
            (extraFn.map (fun f => f j)) with
        | none => rw [hstep] at h; exact absurd h (by simp)
        | some x =>
            obtain ⟨s1, ret, ev⟩ := x
            rw [hstep] at h
            replace h : foldAtomicRMWIndices op regionFn offsetFn inputFn
                extraFn active rest s1 _ = some (s', rets) := h
            rw [foldAtomicRMW_undef rest s1 s' _ rets h,
              atomicRMWAt_undef hstep]
      · rw [ite_eq_right hj] at h
        exact foldAtomicRMW_undef rest s s' retFn rets h



/-- Inversion for a successful raw RMW step. -/
theorem stepAtomicRMWRaw_inv {op : RMWOp} {dtype : TileDType}
    {shape : TileShape} {mem : MemAccess dtype shape}
    {input : Op dtype shape} {extraInput : Option (Op dtype shape)}
    {mask : MaskOpt dtype shape} {dest : Option RegName} {s s' : BlockState}
    {resultType : Option IntType}
    (h : stepAtomicRMWRaw op dtype shape mem input extraInput mask dest s resultType
      = some s') :
    ∃ inputs extraFn active s1 rets,
      evalOp input s = some inputs ∧
      rmwExtras extraInput s = some extraFn ∧
      rmwActive mask s = some active ∧
      rmwDispatch op mem inputs extraFn active s resultType = some (s1, rets) ∧
      rmwCommit dest s1 rets = some s' := by
  unfold stepAtomicRMWRaw at h
  cases h1 : evalOp input s with
  | none => rw [h1] at h; exact absurd h (by simp)
  | some inputs =>
      rw [h1] at h
      replace h : (rmwExtras extraInput s).bind (fun extraFn =>
          (rmwActive mask s).bind (fun active =>
            (rmwDispatch op mem inputs extraFn active s resultType).bind (fun x =>
              rmwCommit dest x.1 x.2))) = some s' := h
      cases h2 : rmwExtras extraInput s with
      | none => rw [h2] at h; exact absurd h (by simp)
      | some extraFn =>
          rw [h2] at h
          replace h : (rmwActive mask s).bind (fun active =>
              (rmwDispatch op mem inputs extraFn active s resultType).bind (fun x =>
                rmwCommit dest x.1 x.2)) = some s' := h
          cases h3 : rmwActive mask s with
          | none => rw [h3] at h; exact absurd h (by simp)
          | some active =>
              rw [h3] at h
              replace h : (rmwDispatch op mem inputs extraFn active s resultType).bind
                  (fun x => rmwCommit dest x.1 x.2) = some s' := h
              cases h4 : rmwDispatch op mem inputs extraFn active s resultType with
              | none => rw [h4] at h; exact absurd h (by simp)
              | some x =>
                  obtain ⟨s1, rets⟩ := x
                  rw [h4] at h
                  replace h : rmwCommit dest s1 rets = some s' := h
                  exact ⟨inputs, extraFn, active, s1, rets,
                    rfl, rfl, rfl, h4, h⟩

/-- The RMW dispatch preserves `undef` (each branch is the fold). -/
theorem rmwDispatch_undef {dtype : TileDType} {shape : TileShape}
    {op : RMWOp} {mem : MemAccess dtype shape} {inputs : Tile dtype shape}
    {extraFn : Option (TileIndex shape → TileCarrier dtype)}
    {active : TileIndex shape → Bool} {s s' : BlockState}
    {rets : Tile dtype shape} {resultType : Option IntType}
    (h : rmwDispatch op mem inputs extraFn active s resultType = some (s', rets)) :
    s'.undef = s.undef := by
  cases mem with
  | region r off =>
      simp only [rmwDispatch] at h
      cases hoffs : evalOp off s with
      | none => rw [hoffs] at h; exact absurd h (by simp)
      | some offs =>
          rw [hoffs] at h
          simp only [Option.bind_eq_bind, Option.bind_some] at h
          cases hl : off.signedLanes s offs with
          | none => rw [hl] at h; exact absurd h (by simp)
          | some lanes =>
              rw [hl] at h
              exact foldAtomicRMW_undef _ s s' _ rets h
  | ptr p =>
      simp only [rmwDispatch] at h
      cases hps : evalOp p s with
      | none => rw [hps] at h; exact absurd h (by simp)
      | some ps =>
          rw [hps] at h
          simp only [Option.bind_eq_bind, Option.bind_some] at h
          obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
          exact foldAtomicRMW_undef _ s s' _ rets h
  | blockPtr p bc =>
      simp only [rmwDispatch] at h
      cases hps : evalOp p s with
      | none => rw [hps] at h; exact absurd h (by simp)
      | some ps =>
          rw [hps] at h
          simp only [Option.bind_eq_bind, Option.bind_some] at h
          obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
          exact foldAtomicRMW_undef _ s s' _ rets h

/-- The raw RMW step preserves `undef`. -/
theorem stepAtomicRMWRaw_undef {op : RMWOp} {dtype : TileDType}
    {shape : TileShape} {mem : MemAccess dtype shape}
    {input : Op dtype shape} {extraInput : Option (Op dtype shape)}
    {mask : MaskOpt dtype shape} {dest : Option RegName} {s s' : BlockState}
    {resultType : Option IntType}
    (h : stepAtomicRMWRaw op dtype shape mem input extraInput mask dest s resultType
      = some s') :
    s'.undef = s.undef := by
  obtain ⟨inputs, extraFn, active, s1, rets, -, -, -, h4, h5⟩ :=
    stepAtomicRMWRaw_inv h
  have hu1 := rmwDispatch_undef h4
  cases dest with
  | none =>
      replace h5 : some s1 = some s' := h5
      obtain rfl := Option.some_inj.mp h5
      exact hu1
  | some name =>
      replace h5 : some (s1.setReg name dtype shape rets) = some s' := h5
      obtain rfl := Option.some_inj.mp h5
      exact hu1


namespace FlatAlloc

variable (A : FlatAlloc)

/-- `rmwExtras` commutes with flattening on data dtypes. -/
theorem rmwExtras_flatten (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {d : TileDType} {sh : TileShape} (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    (extra : Option (Op d sh)) (s : BlockState)
    (hms : extra.elim True (·.SafeAt A.extent s))
    (hok : extra.elim True (·.FlattenOk))
    (hu : A.UndefShared s) :
    rmwExtras (extra.map A.flattenOp) (A.flattenState s)
      = rmwExtras extra s := by
  cases extra with
  | none => rfl
  | some e =>
      simp only [Option.map_some, rmwExtras]
      rw [A.evalOp_flatten hd hcov e s hms hok hu,
        A.trTileFun_data h1 h2, Option.map_id, id_eq]

/-- `rmwActive` commutes with flattening (masks are boolean). -/
theorem rmwActive_flatten (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {d : TileDType} {sh : TileShape} (mask : MaskOpt d sh) (s : BlockState)
    (hms : mask.SafeAt A.extent s) (hok : mask.FlattenOkC)
    (hu : A.UndefShared s) :
    rmwActive (A.flattenMask mask) (A.flattenState s) = rmwActive mask s := by
  cases mask with
  | none => rfl
  | mask m =>
      simp only [flattenMask, rmwActive]
      rw [A.evalOp_flatten hd hcov m s hms hok hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]
  | maskOther m o =>
      simp only [flattenMask, rmwActive]
      rw [A.evalOp_flatten hd hcov m s hms.1 hok.1 hu,
        A.trTileFun_data (d := .bool) (by decide) (by decide),
        Option.map_id, id_eq]

end FlatAlloc

/-- Successful `rmwActive` lanes are `Active` in the mask sense. -/
theorem rmwActive_active {d : TileDType} {sh : TileShape}
    {mask : MaskOpt d sh} {s : BlockState} {act : TileIndex sh → Bool}
    (h : rmwActive mask s = some act) {i : TileIndex sh}
    (hi : act i = true) : mask.Active s i := by
  cases mask with
  | none => trivial
  | mask m =>
      simp only [rmwActive] at h
      cases hm : evalOp m s with
      | none => rw [hm] at h; exact absurd h (by simp)
      | some ms =>
          rw [hm] at h
          replace h : some (fun i => ms.data i) = some act := h
          obtain rfl := Option.some_inj.mp h
          exact ⟨ms, hm, hi⟩
  | maskOther m o =>
      simp only [rmwActive] at h
      cases hm : evalOp m s with
      | none => rw [hm] at h; exact absurd h (by simp)
      | some ms =>
          rw [hm] at h
          replace h : some (fun i => ms.data i) = some act := h
          obtain rfl := Option.some_inj.mp h
          exact ⟨ms, hm, hi⟩

namespace FlatAlloc

variable (A : FlatAlloc)

/-- The RMW dispatch commutes with flattening. -/
theorem rmwDispatch_flatten (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    (op : RMWOp) {d : TileDType} {sh : TileShape}
    (h1 : d ≠ .ptr) (h2 : d ≠ .blockPtr)
    (mem : MemAccess d sh) (inputs : Tile d sh)
    (extraFn : Option (TileIndex sh → TileCarrier d))
    (act : TileIndex sh → Bool) (s : BlockState) {mask : MaskOpt d sh}
    (resultType : Option IntType)
    (hact : rmwActive mask s = some act)
    (hmsmem : mem.SafeAt A.extent s) (hokmem : mem.FlattenOkC)
    (haddr : mem.ActiveAddressSafe A.extent s (mask.Active s))
    (hu : A.UndefShared s) :
    rmwDispatch op (A.flattenAccess mem) inputs extraFn act
        (A.flattenState s) resultType
      = (rmwDispatch op mem inputs extraFn act s resultType).map
        (fun x => (A.flattenState x.1, x.2)) := by
  cases mem with
  | region r off =>
      simp only [MemAccess.SafeAt] at hmsmem
      simp only [MemAccess.FlattenOkC] at hokmem
      simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe]
        at haddr
      simp only [flattenAccess, rmwDispatch]
      rw [evalOp_shiftAdd,
        show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
          rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
            A.trTileFun_data (d := .nat) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases hoffs : evalOp off s with
      | none => rfl
      | some offs =>
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some]
          rw [A.signedLanes_shiftAdd _ off s offs (fun z hz => by
            rw [A.evalOp_flatten hd hcov z.op s (Op.signedOffset?_safeAt hz hmsmem)
                (Op.signedOffset?_flattenOk hz hokmem) hu,
              A.trTileFun_data (d := .int) (by decide) (by decide),
              Option.map_id, id_eq])]
          cases hl : off.signedLanes s offs with
          | none => rfl
          | some lanes =>
          simp only [Option.map_some, Option.bind_some]
          refine Eq.trans
            (congrArg (foldAtomicRMWIndices op _ _ _ extraFn act _
                (A.flattenState s))
              (funext fun i =>
                (A.flattenState_unspecifiedValue hu ⟨h1, h2⟩ (Region.cast r)
                  (z := lanes i) rfl).trans
                  (A.trCarrier_data h1 h2 _)))
            (A.flattenState_foldAtomicRMW hd hcov op h1 h2
            (fun _ => (Region.cast r : RegionName)) (fun i => offs.data i)
            (fun i => inputs.data i) extraFn act
            (TileShape.allIndices sh) s
            (fun i => s.unspecifiedValue d (Region.cast r) (lanes i) resultType)
            (fun i _ hia =>
              haddr offs hoffs i (rmwActive_active hact hia)))
  | ptr p =>
      simp only [MemAccess.SafeAt] at hmsmem
      simp only [MemAccess.FlattenOkC] at hokmem
      simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
        Op.PointerAddressesSafeOn] at haddr
      simp only [flattenAccess, rmwDispatch]
      rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
      cases hps : evalOp p s with
      | none => rfl
      | some ps =>
          have hv : ps.ptrLanesValid act = true :=
            (Tile.ptrLanesValid_iff _ _).2 fun i hi =>
              (haddr.2 ps hps i (rmwActive_active hact hi)).1
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, hv,
            A.ptrLanesValid_trTile ps _ hv, ite_true]
          refine Eq.trans
            (congrArg (foldAtomicRMWIndices op _ _ _ extraFn act _
                (A.flattenState s))
              (funext fun i =>
                (A.flattenState_unspecifiedValue hu ⟨h1, h2⟩ (ps.data i).1
                  (z := (ps.data i).2) rfl).trans (A.trCarrier_data h1 h2 _))) ?_
          refine Eq.trans
            (foldAtomicRMWIndices_congr_active op (fun _ => A.flat) _
              (fun i => A.addr (ps.data i).1 (ps.data i).2.toNat) _ extraFn act
              (fun i hi => A.trTile_ptr_toNat ps i ((Tile.ptrLanesValid_iff _ _).1 hv i hi))
              _ _ _) ?_
          exact A.flattenState_foldAtomicRMW hd hcov op h1 h2
            (fun i => (ps.data i).1) (fun i => (ps.data i).2.toNat)
            (fun i => inputs.data i) extraFn act
            (TileShape.allIndices sh) s
            (fun i => s.unspecifiedValue d (ps.data i).1 (ps.data i).2 resultType)
            (fun i _ hia =>
              (haddr.2 ps hps i (rmwActive_active hact hia)).2)
  | blockPtr p bc =>
      simp only [MemAccess.SafeAt] at hmsmem
      simp only [MemAccess.FlattenOkC] at hokmem
      simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe]
        at haddr
      simp only [flattenAccess, rmwDispatch]
      rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
      cases hps : evalOp p s with
      | none => rfl
      | some ps =>
          have hv : ps.blockLanesValid bc act = true :=
            (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb =>
              (haddr.2 ps hps i (rmwActive_active hact hi) hb).1
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, hv,
            A.blockLanesValid_trTile ps _ _ hv, ite_true]
          refine Eq.trans
            (congrArg (foldAtomicRMWIndices op _ _ _ extraFn _ _
                (A.flattenState s))
              (funext fun i =>
                (A.flattenState_unspecifiedValue hu ⟨h1, h2⟩ (ps.data i).region
                  (A.trCarrier_blockPtr_address _ _)).trans (A.trCarrier_data h1 h2 _))) ?_
          refine Eq.trans
            (foldAtomicRMWIndices_congr_active op (fun _ => A.flat) _
              (fun i => A.addr (ps.data i).region
                ((ps.data i).address (TileShape.indexToList sh i)).toNat) _ extraFn
              (fun i => act i
                && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
              (fun i hi => by
                simp only [Bool.and_eq_true] at hi
                exact A.trCarrier_blockPtr_address_toNat _ _
                  ((Tile.blockLanesValid_iff _ _ _).1 hv i hi.1 hi.2))
              _ _ _) ?_
          exact A.flattenState_foldAtomicRMW hd hcov op h1 h2
            (fun i => (ps.data i).region)
            (fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
            (fun i => inputs.data i) extraFn
            (fun i => act i
              && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
            (TileShape.allIndices sh) s
            (fun i => s.unspecifiedValue d (ps.data i).region
              ((ps.data i).address (TileShape.indexToList sh i)) resultType)
            (fun i _ hia => by
              simp only [Bool.and_eq_true] at hia
              exact (haddr.2 ps hps i (rmwActive_active hact hia.1) hia.2).2)

end FlatAlloc

/-! ## The flattenable statement fragment (B3b)

`store`/`assign`/control flow are covered. The two atomics are deferred:
`atomicAdd` is mechanical to readmit (its `NumericDType` constraint makes the
value translation the identity; only the address shifts), `atomicRMW`
additionally threads an event trace. -/

mutual

/-- Statements covered by the flat-memory bridge. -/
def Stmt.FlattenOk : Stmt → Prop
  | .assign _ _ _ e => e.FlattenOk
  | .store _ _ mem val mask =>
      (match mem with
        | .region _ off => off.FlattenOk
        | .ptr p => p.FlattenOk
        | .blockPtr p _ => p.FlattenOk) ∧
      val.FlattenOk ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOk
        | .maskOther m o => m.FlattenOk ∧ o.FlattenOk)
  | .atomicAdd _ _ mem val mask _ =>
      (match mem with
        | .region _ off => off.FlattenOk
        | .ptr p => p.FlattenOk
        | .blockPtr p _ => p.FlattenOk) ∧
      val.FlattenOk ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOk
        | .maskOther m o => m.FlattenOk ∧ o.FlattenOk)
  | .atomicRMW _ d _ mem input extra mask _ _ =>
      (d ≠ .ptr ∧ d ≠ .blockPtr) ∧
      mem.FlattenOkC ∧ input.FlattenOk ∧
      extra.elim True (·.FlattenOk) ∧ mask.FlattenOkC
  | .forLoop _ _ body => StmtList.FlattenOk body
  | .forRange _ _ _ _ body => StmtList.FlattenOk body
  | .forRangeDyn _ start stop step body =>
      start.FlattenOk ∧ stop.FlattenOk ∧ step.FlattenOk
        ∧ StmtList.FlattenOk body
  | .forRangeInt _ start stop step body =>
      start.FlattenOk ∧ stop.FlattenOk ∧ step.FlattenOk
        ∧ StmtList.FlattenOk body
  | .whileLoop c body => c.FlattenOk ∧ StmtList.FlattenOk body
  | .ifThen c body => c.FlattenOk ∧ StmtList.FlattenOk body
  | .ifThenElse c tb eb =>
      c.FlattenOk ∧ StmtList.FlattenOk tb ∧ StmtList.FlattenOk eb

/-- Statement lists covered by the flat-memory bridge. -/
def StmtList.FlattenOk : List Stmt → Prop
  | [] => True
  | st :: rest => st.FlattenOk ∧ StmtList.FlattenOk rest

end

/-- Kernels covered by the flat-memory bridge. -/
def Kernel.FlattenOk (k : Kernel) : Prop := StmtList.FlattenOk k.body

mutual

/-- Statements covered by the rounding-model flat-memory bridge: identical
to `Stmt.FlattenOk` with `Op.FlattenOkR` at every `Op` leaf. The `atomicRMW`
clause is the exact-side one verbatim (RMW delegates to the exact
semantics). -/
def Stmt.FlattenOkR : Stmt → Prop
  | .assign _ _ _ e => e.FlattenOkR
  | .store _ _ mem val mask =>
      (match mem with
        | .region _ off => off.FlattenOkR
        | .ptr p => p.FlattenOkR
        | .blockPtr p _ => p.FlattenOkR) ∧
      val.FlattenOkR ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOkR
        | .maskOther m o => m.FlattenOkR ∧ o.FlattenOkR)
  | .atomicAdd _ _ mem val mask _ =>
      (match mem with
        | .region _ off => off.FlattenOkR
        | .ptr p => p.FlattenOkR
        | .blockPtr p _ => p.FlattenOkR) ∧
      val.FlattenOkR ∧
      (match mask with
        | .none => True
        | .mask m => m.FlattenOkR
        | .maskOther m o => m.FlattenOkR ∧ o.FlattenOkR)
  | .atomicRMW _ d _ mem input extra mask _ _ =>
      -- RMW delegates to the exact semantics (see `stepStmtR`), so its
      -- fragment membership is the exact-side one, verbatim.
      (d ≠ .ptr ∧ d ≠ .blockPtr) ∧
      mem.FlattenOkC ∧ input.FlattenOk ∧
      extra.elim True (·.FlattenOk) ∧ mask.FlattenOkC
  | .forLoop _ _ body => StmtList.FlattenOkR body
  | .forRange _ _ _ _ body => StmtList.FlattenOkR body
  | .forRangeDyn _ start stop step body =>
      start.FlattenOkR ∧ stop.FlattenOkR ∧ step.FlattenOkR
        ∧ StmtList.FlattenOkR body
  | .forRangeInt _ start stop step body =>
      start.FlattenOkR ∧ stop.FlattenOkR ∧ step.FlattenOkR
        ∧ StmtList.FlattenOkR body
  | .whileLoop c body => c.FlattenOkR ∧ StmtList.FlattenOkR body
  | .ifThen c body => c.FlattenOkR ∧ StmtList.FlattenOkR body
  | .ifThenElse c tb eb =>
      c.FlattenOkR ∧ StmtList.FlattenOkR tb ∧ StmtList.FlattenOkR eb

/-- Statement lists covered by the rounding-model flat-memory bridge. -/
def StmtList.FlattenOkR : List Stmt → Prop
  | [] => True
  | st :: rest => st.FlattenOkR ∧ StmtList.FlattenOkR rest

end

/-- Kernels covered by the rounding-model flat-memory bridge. -/
def Kernel.FlattenOkR (k : Kernel) : Prop := StmtList.FlattenOkR k.body

mutual

/-- The exact-bridge statement fragment sits inside the `R`-bridge one. -/
theorem Stmt.FlattenOk.toR : ∀ (st : Stmt), st.FlattenOk → st.FlattenOkR
  | .assign _ _ _ e, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact h.toR
  | .store _ _ mem val mask, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      obtain ⟨hmem, hval, hmask⟩ := h
      refine ⟨?_, hval.toR, ?_⟩
      · cases mem <;> exact hmem.toR
      · cases mask with
        | none => trivial
        | mask m => exact hmask.toR
        | maskOther m o => exact ⟨hmask.1.toR, hmask.2.toR⟩
  | .atomicAdd _ _ mem val mask _, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      obtain ⟨hmem, hval, hmask⟩ := h
      refine ⟨?_, hval.toR, ?_⟩
      · cases mem <;> exact hmem.toR
      · cases mask with
        | none => trivial
        | mask m => exact hmask.toR
        | maskOther m o => exact ⟨hmask.1.toR, hmask.2.toR⟩
  | .atomicRMW _ _ _ _ _ _ _ _ _, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact h
  | .forLoop _ _ body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact StmtList.FlattenOk.toR body h
  | .forRange _ _ _ _ body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact StmtList.FlattenOk.toR body h
  | .forRangeDyn _ start stop step body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact ⟨h.1.toR, h.2.1.toR, h.2.2.1.toR, StmtList.FlattenOk.toR body h.2.2.2⟩
  | .forRangeInt _ start stop step body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact ⟨h.1.toR, h.2.1.toR, h.2.2.1.toR, StmtList.FlattenOk.toR body h.2.2.2⟩
  | .whileLoop c body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact ⟨h.1.toR, StmtList.FlattenOk.toR body h.2⟩
  | .ifThen c body, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact ⟨h.1.toR, StmtList.FlattenOk.toR body h.2⟩
  | .ifThenElse c tb eb, h => by
      simp only [Stmt.FlattenOk] at h
      simp only [Stmt.FlattenOkR]
      exact ⟨h.1.toR, StmtList.FlattenOk.toR tb h.2.1, StmtList.FlattenOk.toR eb h.2.2⟩

/-- List version of `Stmt.FlattenOk.toR`. -/
theorem StmtList.FlattenOk.toR : ∀ (l : List Stmt),
    StmtList.FlattenOk l → StmtList.FlattenOkR l
  | [], _ => by simp only [StmtList.FlattenOkR]
  | st :: rest, h => by
      simp only [StmtList.FlattenOk] at h
      simp only [StmtList.FlattenOkR]
      exact ⟨Stmt.FlattenOk.toR st h.1, StmtList.FlattenOk.toR rest h.2⟩

end

/-- Kernel version of `Stmt.FlattenOk.toR`. -/
theorem Kernel.FlattenOk.toR {k : Kernel} (h : k.FlattenOk) : k.FlattenOkR :=
  StmtList.FlattenOk.toR k.body h

/-! ## Fold-level write commutation -/

namespace FlatAlloc

variable (A : FlatAlloc)

/-- A guarded `writeMemTyped` fold (the shape of every store) commutes with
flattening, provided every active write is in bounds. The per-lane
`reg`/`off`/`v`/`act` functions cover all three access forms at once. -/
theorem flattenState_foldl_store (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {ι : Type _} {d : TileDType} (l : List ι) (s : BlockState)
    (act : ι → Bool) (reg : ι → RegionName) (off : ι → Nat)
    (v : ι → TileCarrier d)
    (hbound : ∀ i ∈ l, act i = true → off i < A.extent (reg i)) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTyped d (reg i) (off i) (v i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTyped d A.flat (A.addr (reg i) (off i))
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
          ← A.flattenState_writeMemTyped hd s hrj hb d (v j)]
        exact ih _ fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact
      · rw [ite_eq_right hj, ite_eq_right hj]
        exact ih _ fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact

/-- The store bridge for an access through pointer values: on the lanes that
write, the relocated pointer is at the relocated natural address. -/
theorem flattenState_foldl_store_ptr (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {sh : TileShape} {d : TileDType} (l : List (TileIndex sh)) (s : BlockState)
    (act : TileIndex sh → Bool) (ps : Tile .ptr sh) (v : TileIndex sh → TileCarrier d)
    (hvalid : ∀ i, act i = true → 0 ≤ (ps.data i).2)
    (hbound : ∀ i ∈ l, act i = true → (ps.data i).2.toNat < A.extent (ps.data i).1) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTyped d (ps.data i).1 (ps.data i).2.toNat (v i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTyped d ((A.trTile ps).data i).1 ((A.trTile ps).data i).2.toNat
            (A.trCarrier d (v i)) else acc) (A.flattenState s) := by
  rw [A.flattenState_foldl_store hd hcov l s act _ _ v hbound]
  refine congrArg (fun f => List.foldl f (A.flattenState s) l)
    (funext fun acc => funext fun i => ?_)
  by_cases hi : act i = true
  · simp only [hi, ite_true]
    rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (hvalid i hi)]
  · simp only [hi, Bool.false_eq_true, ite_false]


/-- The store bridge for an access through a block pointer: on the lanes that
write, the relocated pointer is at the relocated natural position. -/
theorem flattenState_foldl_store_block (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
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
        then acc.writeMemTyped d (ps.data i).region
          ((ps.data i).address (TileShape.indexToList sh i)).toNat (v i) else acc) s)
      = l.foldl
        (fun acc i =>
          if act i && ((A.trTile ps).data i).inBounds (TileShape.indexToList sh i) bc
          then acc.writeMemTyped d ((A.trTile ps).data i).region
            (((A.trTile ps).data i).address (TileShape.indexToList sh i)).toNat
            (A.trCarrier d (v i)) else acc) (A.flattenState s) := by
  rw [A.flattenState_foldl_store hd hcov l s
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
theorem flattenState_foldl_rmw (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0)
    {ι : Type _} {d : TileDType} (l : List ι) (s : BlockState)
    (act : ι → Bool) (reg : ι → RegionName) (off : ι → Nat)
    (v vf : BlockState → ι → TileCarrier d)
    (hbound : ∀ i ∈ l, act i = true → off i < A.extent (reg i))
    (hv : ∀ acc i, i ∈ l → act i = true →
      vf (A.flattenState acc) i = A.trCarrier d (v acc i)) :
    A.flattenState (l.foldl
      (fun acc i => if act i
        then acc.writeMemTyped d (reg i) (off i) (v acc i) else acc) s)
      = l.foldl
        (fun acc i => if act i
          then acc.writeMemTyped d A.flat (A.addr (reg i) (off i))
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
          ← A.flattenState_writeMemTyped hd s hrj hb d (v s j)]
        exact ih _ (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)
          (fun acc i hi hact => hv acc i (List.mem_cons_of_mem _ hi) hact)
      · rw [ite_eq_right hj, ite_eq_right hj]
        exact ih _ (fun i hi hact => hbound i (List.mem_cons_of_mem _ hi) hact)
          (fun acc i hi hact => hv acc i (List.mem_cons_of_mem _ hi) hact)

end FlatAlloc

/-! ## Execution preserves `undef` on the covered fragment -/

private theorem foldl_guarded_write_undef {ι : Type _} {d : TileDType}
    (l : List ι) (s : BlockState) (act : ι → Bool) (reg : ι → RegionName)
    (off : ι → Nat) (v : BlockState → ι → TileCarrier d) :
    (l.foldl (fun acc i => if act i
      then acc.writeMemTyped d (reg i) (off i) (v acc i) else acc) s).undef
      = s.undef := by
  induction l generalizing s with
  | nil => rfl
  | cons j rest ih =>
      simp only [List.foldl_cons]
      by_cases hj : act j = true
      · rw [ite_eq_left hj, ih]
        funext rr oo
        exact BlockState.writeMemTyped_undef ..
      · rw [ite_eq_right hj]
        exact ih _

mutual

/-- On the covered fragment, stepping a statement never changes `undef`. -/
theorem stepStmt_undef : ∀ (st : Stmt) (s s' : BlockState),
    st.FlattenOk → stepStmt st s = some s' → s'.undef = s.undef
  | .assign d sh n e, s, s', _, h => by
      simp only [stepStmt] at h
      cases hv : evalOp e s with
      | none => rw [hv] at h; exact absurd h (by simp)
      | some v =>
          rw [hv] at h
          replace h : some (s.setReg n d sh v) = some s' := h
          obtain rfl := Option.some_inj.mp h
          rfl
  | .store d sh mem val mask, s, s', _, h => by
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOp off s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOp p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.ptrLanesValid _ = true then some ((TileShape.allIndices sh).foldl _ s) else none)
                    = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hx : evalOp p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.blockLanesValid _ _ = true then
                    some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hv : evalOp val s with
        | none => rw [hv] at h; exact absurd h (by simp)
        | some values =>
            rw [hv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
  | .atomicAdd nd sh mem val mask _, s, s', _, h => by
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOp off s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOp p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.ptrLanesValid _ = true then some ((TileShape.allIndices sh).foldl _ s) else none)
                    = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hx : evalOp p s with
            | none => rw [hx] at h; exact absurd h (by simp)
            | some xs =>
                rw [hx] at h
                replace h : (if xs.blockLanesValid _ _ = true then
                    some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                replace h : some ((TileShape.allIndices sh).foldl _ s)
                    = some s' := h
                obtain rfl := Option.some_inj.mp h
                exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp off s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some] at h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
      · simp only [stepStmt] at h
        cases hvv : evalOp val s with
        | none => rw [hvv] at h; exact absurd h (by simp)
        | some values =>
            rw [hvv] at h
            cases hm : evalOp m s with
            | none => rw [hm] at h; exact absurd h (by simp)
            | some ms =>
                rw [hm] at h
                cases hx : evalOp p s with
                | none => rw [hx] at h; exact absurd h (by simp)
                | some xs =>
                    rw [hx] at h
                    replace h : (if xs.blockLanesValid _ _ = true then
                        some ((TileShape.allIndices sh).foldl _ s) else none) = some s' := h
                    obtain ⟨-, h⟩ := Option.ite_none_right_eq_some.mp h
                    replace h : some ((TileShape.allIndices sh).foldl _ s)
                        = some s' := h
                    obtain rfl := Option.some_inj.mp h
                    exact foldl_guarded_write_undef ..
  | .atomicRMW op d sh mem input extra mask dest resultType, s, s', hok, h => by
      simp only [stepStmt] at h
      unfold stepAtomicRMW at h
      cases hraw : stepAtomicRMWRaw op d sh mem input extra mask dest s resultType with
      | none => rw [hraw] at h; exact absurd h (by simp)
      | some s1 =>
          rw [hraw] at h
          replace h : some { s1 with pids := s.pids } = some s' := h
          obtain rfl := Option.some_inj.mp h
          show s1.undef = s.undef
          exact stepAtomicRMWRaw_undef hraw
  | .forLoop idx n body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      exact stepForLoopAux_undef idx 0 n body s s' hok h
  | .forRange idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      exact stepForRangeAux_undef idx start stop step body s s' hok h
  | .forRangeDyn idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      cases h1 : evalOp start s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some a =>
          rw [h1] at h
          cases h2 : evalOp stop s with
          | none => rw [h2] at h; exact absurd h (by simp)
          | some b =>
              rw [h2] at h
              cases h3 : evalOp step s with
              | none => rw [h3] at h; exact absurd h (by simp)
              | some c =>
                  rw [h3] at h
                  replace h : stepForRangeAux idx (a.data PUnit.unit)
                      (b.data PUnit.unit) (c.data PUnit.unit) body s
                      = some s' := h
                  exact stepForRangeAux_undef idx _ _ _ body s s' hok.2.2.2 h
  | .forRangeInt idx start stop step body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      cases h1 : evalOp start s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some a =>
          rw [h1] at h
          cases h2 : evalOp stop s with
          | none => rw [h2] at h; exact absurd h (by simp)
          | some b =>
              rw [h2] at h
              cases h3 : evalOp step s with
              | none => rw [h3] at h; exact absurd h (by simp)
              | some c =>
                  rw [h3] at h
                  replace h : stepForRangeIntAux idx (a.data PUnit.unit)
                      (b.data PUnit.unit) (c.data PUnit.unit) body s
                      = some s' := h
                  exact stepForRangeIntAux_undef idx _ _ _ body s s' hok.2.2.2 h
  | .whileLoop c body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      obtain ⟨n, h⟩ := exists_of_firstValue h
      exact stepWhileAux_undef c body n s s' hok.2 h
  | .ifThen c body, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      cases hc : evalOp c s with
      | none => rw [hc] at h; exact absurd h (by simp)
      | some vc =>
          rw [hc] at h
          replace h : (if vc.data PUnit.unit = true then stepStmts body s
              else some s) = some s' := h
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at h
            exact stepStmts_undef body s s' hok.2 h
          · rw [ite_eq_right hb] at h
            obtain rfl := Option.some_inj.mp h
            rfl
  | .ifThenElse c tb eb, s, s', hok, h => by
      simp only [Stmt.FlattenOk] at hok
      simp only [stepStmt] at h
      cases hc : evalOp c s with
      | none => rw [hc] at h; exact absurd h (by simp)
      | some vc =>
          rw [hc] at h
          replace h : (if vc.data PUnit.unit = true then stepStmts tb s
              else stepStmts eb s) = some s' := h
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at h
            exact stepStmts_undef tb s s' hok.2.1 h
          · rw [ite_eq_right hb] at h
            exact stepStmts_undef eb s s' hok.2.2 h
  termination_by st _ _ _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- List version of `stepStmt_undef`. -/
theorem stepStmts_undef : ∀ (l : List Stmt) (s s' : BlockState),
    StmtList.FlattenOk l → stepStmts l s = some s' → s'.undef = s.undef
  | [], s, s', _, h => by
      simp only [stepStmts] at h
      obtain rfl := Option.some_inj.mp h
      rfl
  | st :: rest, s, s', hok, h => by
      simp only [StmtList.FlattenOk] at hok
      simp only [stepStmts] at h
      cases h1 : stepStmt st s with
      | none => rw [h1] at h; exact absurd h (by simp)
      | some s1 =>
          rw [h1] at h
          replace h : stepStmts rest s1 = some s' := h
          rw [stepStmts_undef rest s1 s' hok.2 h,
            stepStmt_undef st s s1 hok.1 h1]
  termination_by l _ _ _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- `forLoop` auxiliary version of `stepStmt_undef`. -/
theorem stepForLoopAux_undef : ∀ (idx : RegName) (start n : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOk body →
    stepForLoopAux idx start n body s = some s' → s'.undef = s.undef
  | idx, start, n, body, s, s', hok, h => by
      rw [stepForLoopAux] at h
      dsimp only at h
      split at h
      · cases h1 : stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
        | none => rw [h1] at h; exact absurd h (by simp)
        | some s1 =>
            rw [h1] at h
            replace h : stepForLoopAux idx (start + 1) n body s1 = some s' := h
            rw [stepForLoopAux_undef idx (start + 1) n body s1 s' hok h,
              stepStmts_undef body _ s1 hok h1]
            rfl
      · obtain rfl := Option.some_inj.mp h
        rfl
  termination_by _ start n body _ _ _ _ => (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- `forRange` auxiliary version of `stepStmt_undef`. -/
theorem stepForRangeAux_undef : ∀ (idx : RegName) (cur stop step : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOk body →
    stepForRangeAux idx cur stop step body s = some s' → s'.undef = s.undef
  | idx, cur, stop, step, body, s, s', hok, h => by
      rw [stepForRangeAux] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · cases h1 : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
          | none => rw [h1] at h; exact absurd h (by simp)
          | some s1 =>
              rw [h1] at h
              replace h : stepForRangeAux idx (cur + step) stop step body s1
                  = some s' := h
              rw [stepForRangeAux_undef idx (cur + step) stop step body s1 s'
                  hok h,
                stepStmts_undef body _ s1 hok h1]
              rfl
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

theorem stepForRangeIntAux_undef : ∀ (idx : RegName) (cur stop : Int) (step : Nat)
    (body : List Stmt) (s s' : BlockState),
    StmtList.FlattenOk body →
    stepForRangeIntAux idx cur stop step body s = some s' → s'.undef = s.undef
  | idx, cur, stop, step, body, s, s', hok, h => by
      rw [stepForRangeIntAux] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · cases h1 : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
          | none => rw [h1] at h; exact absurd h (by simp)
          | some s1 =>
              rw [h1] at h
              replace h : stepForRangeIntAux idx (cur + step) stop step body s1
                  = some s' := h
              rw [stepForRangeIntAux_undef idx (cur + step) stop step body s1 s'
                  hok h,
                stepStmts_undef body _ s1 hok h1]
              rfl
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

theorem stepWhileAux_undef (c : Op .bool []) (body : List Stmt)
    (n : Nat) (s s' : BlockState) (hok : StmtList.FlattenOk body)
    (h : stepWhileAux c body n s = some s') : s'.undef = s.undef := by
  match n with
  | 0 => simp [stepWhileAux] at h
  | n + 1 =>
      rw [stepWhileAux] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · split at h
          · rename_i s1 h1
            rw [stepWhileAux_undef c body n s1 s' hok h,
              stepStmts_undef body s s1 hok h1]
          · cases h
        · obtain rfl := Option.some_inj.mp h
          rfl
  termination_by (sizeOf body, n)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end

/-! ## Statement-level bridge (B3c) -/

mutual

/-- **Statement-level bridge**: on the covered fragment, stepping the
translated statement in the flattened state is the flattening of the source
step. -/
theorem FlatAlloc.stepStmt_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ (st : Stmt) (s : BlockState),
      st.TraceSafe A.extent s → st.FlattenOk → A.UndefShared s →
      stepStmt (A.flattenStmt st) (A.flattenState s)
        = (stepStmt st s).map A.flattenState
  | .assign d sh n e, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [A.evalOp_flatten hd hcov e s hms hok hu]
      cases hv : evalOp e s with
      | none => rfl
      | some v =>
          refine congrArg some ?_
          exact (A.flattenState_setReg s n d sh v).symm
  | .store d sh mem val mask, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt]
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
        simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
      -- none.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [evalOp_shiftAdd,
              show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOp off s with
            | none => rfl
            | some offs =>
                refine congrArg some ?_
                rw [A.flattenState_foldl_store hd hcov _ s _ _ _ _
                  (fun i _ _ => haddr offs hoffs i trivial)]
                rfl
      -- none.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
            cases hps : evalOp p s with
            | none => rfl
            | some ps =>
                have hval : ps.ptrLanesValid (fun _ => true) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 fun i _ => (haddr.2 ps hps i trivial).1
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                rw [A.flattenState_foldl_store_ptr hd hcov _ s _ ps _
                  (fun i _ => (haddr.2 ps hps i trivial).1)
                  (fun i _ _ => (haddr.2 ps hps i trivial).2)]
                rfl
      -- none.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
            cases hps : evalOp p s with
            | none => rfl
            | some ps =>
                have hval : ps.blockLanesValid bc (fun _ => true) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i trivial hb).1
                refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                rw [A.flattenState_foldl_store_block hd hcov _ s _ bc ps _
                  (fun i hi hb => (haddr.2 ps hps i trivial hb).1)
                  (fun i _ hi hb => (haddr.2 ps hps i trivial hb).2)]
                rfl
      -- mask.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [evalOp_shiftAdd,
                  show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                    rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOp off s with
                | none => rfl
                | some offs =>
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store hd hcov _ s _ _ _ _
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)]
                    rfl
      -- mask.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store_ptr hd hcov _ s _ ps _
                      (fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1)
                      (fun i _ hact => (haddr.2 ps hps i ⟨ms, hm, hact⟩).2)]
                    rfl
      -- mask.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store_block hd hcov _ s _ bc ps _
                      (fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1)
                      (fun i _ hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).2)]
                    rfl
      -- mask.region
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [evalOp_shiftAdd,
                  show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                    rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOp off s with
                | none => rfl
                | some offs =>
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store hd hcov _ s _ _ _ _
                      (fun i _ hact => haddr offs hoffs i ⟨ms, hm, hact⟩)]
                    rfl
      -- mask.ptr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store_ptr hd hcov _ s _ ps _
                      (fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1)
                      (fun i _ hact => (haddr.2 ps hps i ⟨ms, hm, hact⟩).2)]
                    rfl
      -- mask.blockPtr
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu]
        cases hv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
                    refine Eq.trans (ite_eq_left (A.blockLanesValid_trTile ps _ _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    rw [A.flattenState_foldl_store_block hd hcov _ s _ bc ps _
                      (fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1)
                      (fun i _ hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).2)]
                    rfl
  | .atomicAdd nd sh mem val mask _, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt]
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩ <;>
        simp only [FlatAlloc.flattenAccess, FlatAlloc.flattenMask]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [evalOp_shiftAdd,
              show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                  A.trTileFun_data (d := .nat) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hoffs : evalOp off s with
            | none => rfl
            | some offs =>
                have hfold := A.flattenState_foldl_rmw hd hcov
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
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
            cases hps : evalOp p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldl_rmw hd hcov
                  (TileShape.allIndices sh) s
                  (act := fun _ => true)
                  (reg := fun i => (ps.data i).1)
                  (off := fun i => (ps.data i).2.toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                  (fun i _ _ => (haddr.2 ps hps i trivial).2)
                  (fun acc i _ _ => by
                    have hb2 := (haddr.2 ps hps i trivial).2
                    have hr2 : (ps.data i).1 ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.ptrLanesValid (fun _ => true) = true :=
                  (Tile.ptrLanesValid_iff _ _).2 (fun i _ => (haddr.2 ps hps i trivial).1)
                refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                refine congrArg some ?_
                refine Eq.trans ?_ hfold.symm
                refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                dsimp only
                split_ifs with hi
                all_goals first
                  | rfl
                  | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr.2 ps hps i trivial).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
            cases hps : evalOp p s with
            | none => rfl
            | some ps =>
                have hfold := A.flattenState_foldl_rmw hd hcov
                  (TileShape.allIndices sh) s
                  (act := fun i => true && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  (reg := fun i => (ps.data i).region)
                  (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                  (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                  (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                  (fun i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    exact (haddr.2 ps hps i trivial hact.2).2)
                  (fun acc i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    have hb2 := (haddr.2 ps hps i trivial hact.2).2
                    have hr2 : (ps.data i).region ∈ A.regions := by
                      by_contra hnr
                      rw [hcov _ hnr] at hb2
                      exact absurd hb2 (Nat.not_lt_zero _)
                    rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                        ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                      A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                have hval : ps.blockLanesValid bc (fun _ => true) = true :=
                  (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i trivial hb).1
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
                    exact (haddr.2 ps hps i trivial hi.2).1)]
                · rfl
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [evalOp_shiftAdd,
                  show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                    rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOp off s with
                | none => rfl
                | some offs =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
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
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun i => (ps.data i).1)
                      (off := fun i => (ps.data i).2.toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                      (fun i _ hact => (haddr.2 ps hps i ⟨ms, hm, hact⟩).2)
                      (fun acc i _ hact => by
                        have hb2 := (haddr.2 ps hps i ⟨ms, hm, hact⟩).2
                        have hr2 : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    split_ifs with hi
                    all_goals first
                      | rfl
                      | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr.2 ps hps i ⟨ms, hm, hi⟩).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask hokmask hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      (reg := fun i => (ps.data i).region)
                      (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact (haddr.2 ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                      (fun acc i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        have hb2 := (haddr.2 ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                        have hr2 : (ps.data i).region ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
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
                        exact (haddr.2 ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                    · rfl
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [evalOp_shiftAdd,
                  show evalOp (A.flattenOp off) (A.flattenState s) = evalOp off s from by
                    rw [A.evalOp_flatten hd hcov off s hmsmem hokmem hu,
                      A.trTileFun_data (d := .nat) (by decide) (by decide),
                      Option.map_id, id_eq]]
                cases hoffs : evalOp off s with
                | none => rfl
                | some offs =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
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
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i)
                      (reg := fun i => (ps.data i).1)
                      (off := fun i => (ps.data i).2.toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).1 (ps.data i).2.toNat) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).1 (ps.data i).2.toNat)) (values.data i))
                      (fun i _ hact => (haddr.2 ps hps i ⟨ms, hm, hact⟩).2)
                      (fun acc i _ hact => by
                        have hb2 := (haddr.2 ps hps i ⟨ms, hm, hact⟩).2
                        have hr2 : (ps.data i).1 ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.ptrLanesValid (fun i => ms.data i) = true :=
                      (Tile.ptrLanesValid_iff _ _).2 (fun i hi => (haddr.2 ps hps i ⟨ms, hm, hi⟩).1)
                    refine Eq.trans (ite_eq_left (A.ptrLanesValid_trTile ps _ hval)) ?_
                    refine Eq.trans ?_ (congrArg (Option.map A.flattenState) (ite_eq_left hval).symm)
                    refine congrArg some ?_
                    refine Eq.trans ?_ hfold.symm
                    refine congrArg (fun f => List.foldl f _ _) (funext fun acc => funext fun i => ?_)
                    dsimp only
                    split_ifs with hi
                    all_goals first
                      | rfl
                      | rw [A.trTile_ptr_region, A.trTile_ptr_toNat ps i (haddr.2 ps hps i ⟨ms, hm, hi⟩).1]
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        obtain ⟨hokmem, hokval, hokmask⟩ := hok
        simp only [MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
          Op.PointerAddressesSafeOn] at haddr
        simp only [stepStmt]
        rw [A.evalOp_flatten hd hcov val s hmsval hokval hu,
          A.trTileFun_data nd.ne_ptr nd.ne_blockPtr, Option.map_id, id_eq]
        cases hvv : evalOp val s with
        | none => rfl
        | some values =>
            rw [show evalOp (A.flattenOp m) (A.flattenState s) = evalOp m s from by
                rw [A.evalOp_flatten hd hcov m s hmsmask.1 hokmask.1 hu,
                  A.trTileFun_data (d := .bool) (by decide) (by decide),
                  Option.map_id, id_eq]]
            cases hm : evalOp m s with
            | none => rfl
            | some ms =>
                rw [A.evalOp_flatten hd hcov p s hmsmem hokmem hu]
                cases hps : evalOp p s with
                | none => rfl
                | some ps =>
                    have hfold := A.flattenState_foldl_rmw hd hcov
                      (TileShape.allIndices sh) s
                      (act := fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      (reg := fun i => (ps.data i).region)
                      (off := fun i => ((ps.data i).address (TileShape.indexToList sh i)).toNat)
                      (v := fun acc i => nd.add (acc.readMemValue _ (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat)) (values.data i))
                      (vf := fun acc i => nd.add (acc.readMemValue _ A.flat (A.addr (ps.data i).region (((ps.data i).address (TileShape.indexToList sh i)).toNat))) (values.data i))
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact (haddr.2 ps hps i ⟨ms, hm, hact.1⟩ hact.2).2)
                      (fun acc i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        have hb2 := (haddr.2 ps hps i ⟨ms, hm, hact.1⟩ hact.2).2
                        have hr2 : (ps.data i).region ∈ A.regions := by
                          by_contra hnr
                          rw [hcov _ hnr] at hb2
                          exact absurd hb2 (Nat.not_lt_zero _)
                        rw [A.flattenState_readMemValue hd acc hr2 hb2 _
                            ⟨nd.ne_ptr, nd.ne_blockPtr⟩,
                          A.trCarrier_data nd.ne_ptr nd.ne_blockPtr])
                    have hval : ps.blockLanesValid bc (fun i => ms.data i) = true :=
                      (Tile.blockLanesValid_iff _ _ _).2 fun i hi hb => (haddr.2 ps hps i ⟨ms, hm, hi⟩ hb).1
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
                        exact (haddr.2 ps hps i ⟨ms, hm, hi.1⟩ hi.2).1)]
                    · rfl
  | .atomicRMW op d sh mem input extra mask dest resultType, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      obtain ⟨hdt, hokmem, hokin, hokex, hokmask⟩ := hok
      obtain ⟨hmsmem, hmsin, hmsex, hmsmask, haddr⟩ := hms
      simp only [FlatAlloc.flattenStmt, stepStmt]
      unfold stepAtomicRMW stepAtomicRMWRaw
      rw [show evalOp (A.flattenOp input) (A.flattenState s)
          = evalOp input s from by
          rw [A.evalOp_flatten hd hcov input s hmsin hokin hu,
            A.trTileFun_data hdt.1 hdt.2, Option.map_id, id_eq],
        A.rmwExtras_flatten hd hcov hdt.1 hdt.2 extra s hmsex hokex hu,
        A.rmwActive_flatten hd hcov mask s hmsmask hokmask hu]
      cases hin : evalOp input s with
      | none => rfl
      | some inputs =>
          simp only [Option.bind_eq_bind, Option.bind_some]
          cases hex : rmwExtras extra s with
          | none => rfl
          | some extraFn =>
              simp only [Option.bind_eq_bind, Option.bind_some]
              cases hact : rmwActive mask s with
              | none => rfl
              | some act =>
                  simp only [Option.bind_eq_bind, Option.bind_some]
                  rw [A.rmwDispatch_flatten hd hcov op hdt.1 hdt.2 mem inputs
                    extraFn act s resultType hact hmsmem hokmem haddr hu]
                  cases hdis : rmwDispatch op mem inputs extraFn act s resultType with
                  | none => rfl
                  | some x =>
                      obtain ⟨s1, rets⟩ := x
                      simp only [Option.bind_eq_bind, Option.map_some,
                        Option.bind_some]
                      cases dest with
                      | none =>
                          simp only [rmwCommit, Option.map_some]
                          refine congrArg some ?_
                          rw [A.flattenState_setPids s1 s]
                          rfl
                      | some name =>
                          simp only [rmwCommit, Option.map_some]
                          refine congrArg some ?_
                          rw [A.flattenState_setPids (s1.setReg name d sh rets) s,
                            A.flattenState_setReg s1 name d sh rets,
                            A.trTileFun_data hdt.1 hdt.2, id_eq]
                          rfl
  | .forLoop idx n body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      exact A.stepForLoopAux_flatten hd hcov idx 0 n body s hms hok hu
  | .forRange idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      exact A.stepForRangeAux_flatten hd hcov idx start stop step body s hms hok hu
  | .forRangeDyn idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      obtain ⟨hms1, hms2, hms3, hmsb⟩ := hms
      obtain ⟨hok1, hok2, hok3, hokb⟩ := hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [show evalOp (A.flattenOp start) (A.flattenState s) = evalOp start s from by
          rw [A.evalOp_flatten hd hcov start s hms1 hok1 hu,
            A.trTileFun_data (d := .nat) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOp start s with
      | none => rfl
      | some a =>
          rw [show evalOp (A.flattenOp stop) (A.flattenState s) = evalOp stop s from by
              rw [A.evalOp_flatten hd hcov stop s hms2 hok2 hu,
                A.trTileFun_data (d := .nat) (by decide) (by decide),
                Option.map_id, id_eq]]
          cases h2 : evalOp stop s with
          | none => rfl
          | some b =>
              rw [show evalOp (A.flattenOp step) (A.flattenState s)
                  = evalOp step s from by
                  rw [A.evalOp_flatten hd hcov step s hms3 hok3 hu,
                    A.trTileFun_data (d := .nat) (by decide) (by decide),
                    Option.map_id, id_eq]]
              cases h3 : evalOp step s with
              | none => rfl
              | some c =>
                  rw [h1, h2, h3] at hmsb
                  replace hmsb : Stmt.forRangeTraceSafe A.extent idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s := hmsb
                  exact A.stepForRangeAux_flatten hd hcov idx _ _ _ body s
                    hmsb hokb hu
  | .forRangeInt idx start stop step body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      obtain ⟨hms1, hms2, hms3, hmsb⟩ := hms
      obtain ⟨hok1, hok2, hok3, hokb⟩ := hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [show evalOp (A.flattenOp start) (A.flattenState s) = evalOp start s from by
          rw [A.evalOp_flatten hd hcov start s hms1 hok1 hu,
            A.trTileFun_data (d := .int) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOp start s with
      | none => rfl
      | some a =>
          rw [show evalOp (A.flattenOp stop) (A.flattenState s) = evalOp stop s from by
              rw [A.evalOp_flatten hd hcov stop s hms2 hok2 hu,
                A.trTileFun_data (d := .int) (by decide) (by decide),
                Option.map_id, id_eq]]
          cases h2 : evalOp stop s with
          | none => rfl
          | some b =>
              rw [show evalOp (A.flattenOp step) (A.flattenState s)
                  = evalOp step s from by
                  rw [A.evalOp_flatten hd hcov step s hms3 hok3 hu,
                    A.trTileFun_data (d := .nat) (by decide) (by decide),
                    Option.map_id, id_eq]]
              cases h3 : evalOp step s with
              | none => rfl
              | some c =>
                  rw [h1, h2, h3] at hmsb
                  replace hmsb : Stmt.forRangeIntTraceSafe A.extent idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s := hmsb
                  exact A.stepForRangeIntAux_flatten hd hcov idx _ _ _ body s
                    hmsb hokb hu
  | .whileLoop c body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [← firstValue_map]
      exact congrArg firstValue (funext fun n =>
        A.stepWhileAux_flatten hd hcov c body n s (hms n) hok.1 hok.2 hu)
  | .ifThen c body, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [show evalOp (A.flattenOp c) (A.flattenState s) = evalOp c s from by
          rw [A.evalOp_flatten hd hcov c s hms.1 hok.1 hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases hc : evalOp c s with
      | none => rfl
      | some vc =>
          show (if vc.data PUnit.unit = true
              then stepStmts (A.flattenStmts body) (A.flattenState s)
              else some (A.flattenState s))
            = (if vc.data PUnit.unit = true then stepStmts body s
              else some s).map A.flattenState
          have hbody := hms.2
          rw [hc] at hbody
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb, ite_eq_left hb]
            replace hbody : (if vc.data PUnit.unit = true
                then Stmt.TraceSafeList A.extent body s else True) := hbody
            rw [ite_eq_left hb] at hbody
            exact A.stepStmts_flatten hd hcov body s hbody hok.2 hu
          · rw [ite_eq_right hb, ite_eq_right hb]
            rfl
  | .ifThenElse c tb eb, s, hms, hok, hu => by
      simp only [Stmt.TraceSafe] at hms
      simp only [Stmt.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmt, stepStmt]
      rw [show evalOp (A.flattenOp c) (A.flattenState s) = evalOp c s from by
          rw [A.evalOp_flatten hd hcov c s hms.1 hok.1 hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases hc : evalOp c s with
      | none => rfl
      | some vc =>
          show (if vc.data PUnit.unit = true
              then stepStmts (A.flattenStmts tb) (A.flattenState s)
              else stepStmts (A.flattenStmts eb) (A.flattenState s))
            = (if vc.data PUnit.unit = true then stepStmts tb s
              else stepStmts eb s).map A.flattenState
          have hbody := hms.2
          rw [hc] at hbody
          replace hbody : (if vc.data PUnit.unit = true
              then Stmt.TraceSafeList A.extent tb s
              else Stmt.TraceSafeList A.extent eb s) := hbody
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb, ite_eq_left hb]
            rw [ite_eq_left hb] at hbody
            exact A.stepStmts_flatten hd hcov tb s hbody hok.2.1 hu
          · rw [ite_eq_right hb, ite_eq_right hb]
            rw [ite_eq_right hb] at hbody
            exact A.stepStmts_flatten hd hcov eb s hbody hok.2.2 hu
  termination_by st _ _ _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- List version of the statement bridge. -/
theorem FlatAlloc.stepStmts_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ (l : List Stmt) (s : BlockState),
      Stmt.TraceSafeList A.extent l s → StmtList.FlattenOk l →
      A.UndefShared s →
      stepStmts (A.flattenStmts l) (A.flattenState s)
        = (stepStmts l s).map A.flattenState
  | [], s, _, _, _ => by
      simp only [FlatAlloc.flattenStmts, stepStmts, Option.map_some]
  | st :: rest, s, hms, hok, hu => by
      simp only [Stmt.TraceSafeList] at hms
      simp only [StmtList.FlattenOk] at hok
      simp only [FlatAlloc.flattenStmts, stepStmts]
      rw [A.stepStmt_flatten hd hcov st s hms.1 hok.1 hu]
      cases h1 : stepStmt st s with
      | none => rfl
      | some s1 =>
          have hu1 : A.UndefShared s1 := by
            unfold FlatAlloc.UndefShared
            rw [stepStmt_undef st s s1 hok.1 h1]
            exact hu
          have hrest := hms.2
          rw [h1] at hrest
          replace hrest : Stmt.TraceSafeList A.extent rest s1 := hrest
          exact A.stepStmts_flatten hd hcov rest s1 hrest hok.2 hu1
  termination_by l _ _ _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- `forLoop` auxiliary bridge. -/
theorem FlatAlloc.stepForLoopAux_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ (idx : RegName) (start n : Nat) (body : List Stmt) (s : BlockState),
      Stmt.forLoopTraceSafe A.extent idx start n body s →
      StmtList.FlattenOk body → A.UndefShared s →
      stepForLoopAux idx start n (A.flattenStmts body) (A.flattenState s)
        = (stepForLoopAux idx start n body s).map A.flattenState
  | idx, start, n, body, s, hms, hok, hu => by
      rw [stepForLoopAux, stepForLoopAux]
      rw [Stmt.forLoopTraceSafe] at hms
      split
      next hlt =>
        rw [ite_eq_left hlt] at hms
        obtain ⟨hbody, hnext⟩ := hms
        have hset : (A.flattenState s).setReg idx .nat [] (Tile.scalar start)
            = A.flattenState (s.setReg idx .nat [] (Tile.scalar start)) :=
          (A.flattenState_setReg s idx .nat [] (Tile.scalar start)).symm
        dsimp only
        rw [hset, A.stepStmts_flatten hd hcov body
          (s.setReg idx .nat [] (Tile.scalar start)) hbody hok hu]
        cases h1 : stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s1 =>
            have hu1 : A.UndefShared s1 := by
              unfold FlatAlloc.UndefShared
              rw [stepStmts_undef body _ s1 hok h1]
              exact hu
            rw [h1] at hnext
            replace hnext : Stmt.forLoopTraceSafe A.extent idx (start + 1) n
                body s1 := hnext
            exact A.stepForLoopAux_flatten hd hcov idx (start + 1) n body s1
              hnext hok hu1
      next => rfl
  termination_by _ start n body _ _ _ _ => (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- `forRange` auxiliary bridge. -/
theorem FlatAlloc.stepForRangeAux_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ (idx : RegName) (cur stop step : Nat) (body : List Stmt)
      (s : BlockState),
      Stmt.forRangeTraceSafe A.extent idx cur stop step body s →
      StmtList.FlattenOk body → A.UndefShared s →
      stepForRangeAux idx cur stop step (A.flattenStmts body)
          (A.flattenState s)
        = (stepForRangeAux idx cur stop step body s).map A.flattenState
  | idx, cur, stop, step, body, s, hms, hok, hu => by
      rw [stepForRangeAux, stepForRangeAux]
      rw [Stmt.forRangeTraceSafe] at hms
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
          rw [hset, A.stepStmts_flatten hd hcov body
            (s.setReg idx .nat [] (Tile.scalar cur)) hbody hok hu]
          cases h1 : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
          | none => rfl
          | some s1 =>
              have hu1 : A.UndefShared s1 := by
                unfold FlatAlloc.UndefShared
                rw [stepStmts_undef body _ s1 hok h1]
                exact hu
              rw [h1] at hnext
              replace hnext : Stmt.forRangeTraceSafe A.extent idx (cur + step)
                  stop step body s1 := hnext
              exact A.stepForRangeAux_flatten hd hcov idx (cur + step) stop step
                body s1 hnext hok hu1
        next => rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

theorem FlatAlloc.stepForRangeIntAux_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) :
    ∀ (idx : RegName) (cur stop : Int) (step : Nat) (body : List Stmt)
      (s : BlockState),
      Stmt.forRangeIntTraceSafe A.extent idx cur stop step body s →
      StmtList.FlattenOk body → A.UndefShared s →
      stepForRangeIntAux idx cur stop step (A.flattenStmts body)
          (A.flattenState s)
        = (stepForRangeIntAux idx cur stop step body s).map A.flattenState
  | idx, cur, stop, step, body, s, hms, hok, hu => by
      rw [stepForRangeIntAux, stepForRangeIntAux]
      rw [Stmt.forRangeIntTraceSafe] at hms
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
          rw [hset, A.stepStmts_flatten hd hcov body
            (s.setReg idx .int [] (Tile.scalar cur)) hbody hok hu]
          cases h1 : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
          | none => rfl
          | some s1 =>
              have hu1 : A.UndefShared s1 := by
                unfold FlatAlloc.UndefShared
                rw [stepStmts_undef body _ s1 hok h1]
                exact hu
              rw [h1] at hnext
              replace hnext : Stmt.forRangeIntTraceSafe A.extent idx (cur + step)
                  stop step body s1 := hnext
              exact A.stepForRangeIntAux_flatten hd hcov idx (cur + step) stop step
                body s1 hnext hok hu1
        next => rfl
  termination_by _ cur stop step body _ _ _ _ => (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

theorem FlatAlloc.stepWhileAux_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (c : Op .bool []) (body : List Stmt)
    (n : Nat) (s : BlockState) (hms : Stmt.whileTraceSafe A.extent c body n s)
    (hc : c.FlattenOk) (hok : StmtList.FlattenOk body) (hu : A.UndefShared s) :
    stepWhileAux (A.flattenOp c) (A.flattenStmts body) n (A.flattenState s)
      = (stepWhileAux c body n s).map A.flattenState := by
  match n with
  | 0 => rw [stepWhileAux, stepWhileAux]; rfl
  | n + 1 =>
      rw [stepWhileAux, stepWhileAux]
      dsimp only
      rw [Stmt.whileTraceSafe] at hms
      obtain ⟨hmsc, hms⟩ := hms
      rw [show evalOp (A.flattenOp c) (A.flattenState s) = evalOp c s from by
          rw [A.evalOp_flatten hd hcov c s hmsc hc hu,
            A.trTileFun_data (d := .bool) (by decide) (by decide),
            Option.map_id, id_eq]]
      cases h1 : evalOp c s with
      | none => rfl
      | some vc =>
          simp only [h1] at hms ⊢
          by_cases hb : vc.data PUnit.unit = true
          · rw [ite_eq_left hb] at hms
            rw [ite_eq_left hb, ite_eq_left hb, A.stepStmts_flatten hd hcov body s hms.1 hok hu]
            have hnext := hms.2
            cases h2 : stepStmts body s with
            | none => rfl
            | some s1 =>
                have hu1 : A.UndefShared s1 := by
                  unfold FlatAlloc.UndefShared
                  rw [stepStmts_undef body _ s1 hok h2]
                  exact hu
                simp only [h2] at hnext
                exact A.stepWhileAux_flatten hd hcov c body n s1 hnext hc hok hu1
          · rw [ite_eq_right hb, ite_eq_right hb]
            rfl
  termination_by (sizeOf body, n)
  decreasing_by all_goals (first | omega | (subst_vars; simp_wf; omega))

end


/-! ## Tensor shapes

Flattening relocates memory addresses and keeps every tensor shape, so a
kernel with valid shapes flattens to one with valid shapes. -/

set_option maxHeartbeats 3200000 in
/-- Flattening keeps every tensor shape. -/
theorem FlatAlloc.shapesValid_flattenOp (A : FlatAlloc) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh), e.ShapesValid →
      (A.flattenOp e).ShapesValid
  | _, _, .const x, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .constFloat dt x, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .constNat n, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .constInt n, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .constBool b, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .negInf, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .programId ax, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .numPrograms ax, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ref d sh n, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .arange n, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3, h => by
      have ih_seed := A.shapesValid_flattenOp seed
      have ih_c0 := A.shapesValid_flattenOp c0
      have ih_c1 := A.shapesValid_flattenOp c1
      have ih_c2 := A.shapesValid_flattenOp c2
      have ih_c3 := A.shapesValid_flattenOp c3
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .uniform32 word, h => by
      have ih_word := A.shapesValid_flattenOp word
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .rand cfg seed offsets, h => by
      have ih_seed := A.shapesValid_flattenOp seed
      have ih_offsets := A.shapesValid_flattenOp offsets
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .randTensor cfg seed offsets, h => by
      have ih_seed := A.shapesValid_flattenOp seed
      have ih_offsets := A.shapesValid_flattenOp offsets
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .broadcast e sh, h => by
      have ih_e := A.shapesValid_flattenOp e
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .full sh e, h => by
      have ih_e := A.shapesValid_flattenOp e
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .withPrecision dtype precision a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .castFloat src dst a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .castFloatTowardZero src dst a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .negFloat dtype a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .absFloat dtype a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .floatToInt precision src width a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .floatToNat precision src width a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .castNatToInt a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .castIntToNat a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .castRealToInt8 a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .decodeFloat8E5 dst a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .add nd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sub nd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .mul nd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .div nd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .divRN bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .floorDiv id bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .mod id bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .bitAnd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .bitOr bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .bitXor bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .shiftLeft bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .shiftIn t left bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .shiftRight bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .exp a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceExp a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceLog a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceExpm1 a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceTanh a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceLog1p a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .exp2 a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .log a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .log2 a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sigmoid a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sqrt a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sqrtRN a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .rsqrt a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdeviceRsqrt a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .tanh a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sin a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .cos a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .tan a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .atan a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .cosh a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sinh a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .erf a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .minPosInf a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .lt cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .le cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .eq cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .gt cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ge cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ne cd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .boolAnd bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .boolOr bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .boolNot a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .max2 bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .maximumFloat dtype bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .minimumFloat dtype bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .pow bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .libdevicePowi bc a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .where c a b, h => by
      have ih_c := A.shapesValid_flattenOp c
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ite c a b, h => by
      have ih_c := A.shapesValid_flattenOp c
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .natRequire c a, h => by
      have ih_c := A.shapesValid_flattenOp c
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .intRequire c a, h => by
      have ih_c := A.shapesValid_flattenOp c
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .natFit t a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .intFit t a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceMin ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceMax ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceMaxNat ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceMaxInt ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceSumInt ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceSum ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceSumBool ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceBitNat bitOp ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceSumTyped dtype ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reduceMaxTyped dtype ax kd a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .scan op ax dir a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .scanInt op ax dir a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .argMax ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .argMaxInt ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .argMaxTyped dtype ax a p, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .indexedMaxValue dtype ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .argMin ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sort ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .bitonicMerge descending ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .sortInt ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .bitonicMergeInt descending ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .dot (options := options) a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .dotTyped left right out a b options, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .dotAcc left right out a b acc options, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      have ih_acc := A.shapesValid_flattenOp acc
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .dotInt (options := options) a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .transpose a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .reshape outSh a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .remap outSh f a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .join a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .gather outSh f a b, h => by
      have ih_a := A.shapesValid_flattenOp a
      have ih_b := A.shapesValid_flattenOp b
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .split side a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .expandDim ax a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ptrBase r, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ptrAdd bc p o, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ptrAddInt bc p o, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .ptrSub bc p o, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .makeBlockPtr r bo ps bs strides offs, h => by
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs, h => by
      have ih_bo := A.shapesValid_flattenOp bo
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .advanceBlockPtr p ds, h => by
      have ih_p := A.shapesValid_flattenOp p
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .natToReal a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .intToReal a, h => by
      have ih_a := A.shapesValid_flattenOp a
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs, h => by
      have ih_bo := A.shapesValid_flattenOp bo
      have ih_offs : ∀ o ∈ offs, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs, h => by
      have ih_bo := A.shapesValid_flattenOp bo
      have ih_strides : ∀ o ∈ strides, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      have ih_offs : ∀ o ∈ offs, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .makeBlockPtrDynShape r bo ps bs strides offs, h => by
      have ih_bo := A.shapesValid_flattenOp bo
      have ih_shape : ∀ o ∈ ps, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      have ih_strides : ∀ o ∈ strides, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      have ih_offs : ∀ o ∈ offs, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .advanceBlockPtrDyn p ds, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_ds : ∀ o ∈ ds, o.ShapesValid → (A.flattenOp o).ShapesValid :=
        fun o _ ho => A.shapesValid_flattenOp o ho
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.region r off) (.none) padding, h => by
      have ih_off := A.shapesValid_flattenOp off
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.region r off) (.mask m) padding, h => by
      have ih_off := A.shapesValid_flattenOp off
      have ih_m := A.shapesValid_flattenOp m
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.region r off) (.maskOther m o) padding, h => by
      have ih_off := A.shapesValid_flattenOp off
      have ih_m := A.shapesValid_flattenOp m
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.ptr p) (.none) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.ptr p) (.mask m) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_m := A.shapesValid_flattenOp m
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.ptr p) (.maskOther m o) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_m := A.shapesValid_flattenOp m
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.blockPtr p bc) (.none) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.blockPtr p bc) (.mask m) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_m := A.shapesValid_flattenOp m
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
  | _, _, .load d (.blockPtr p bc) (.maskOther m o) padding, h => by
      have ih_p := A.shapesValid_flattenOp p
      have ih_m := A.shapesValid_flattenOp m
      have ih_o := A.shapesValid_flattenOp o
      simp only [flattenOp, Op.ShapesValid] at h ⊢
      all_goals simp_all
termination_by _ _ e => sizeOf e
decreasing_by
  all_goals
    simp_wf
    try omega
    try
      have hs := List.sizeOf_lt_of_mem (by assumption)
      omega

set_option maxHeartbeats 3200000 in
/-- Flattening leaves a constexpr expression unchanged: it reads no memory. -/
theorem FlatAlloc.flattenOp_of_closed (A : FlatAlloc) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh), e.Closed → A.flattenOp e = e
  | _, _, .const x, h => by
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .constFloat dt x, h => by
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .constNat n, h => by
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .constInt n, h => by
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .constBool b, h => by
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .negInf, h => by simp only [Op.Closed] at h
  | _, _, .programId ax, h => by simp only [Op.Closed] at h
  | _, _, .numPrograms ax, h => by simp only [Op.Closed] at h
  | _, _, .ref d sh n, h => by simp only [Op.Closed] at h
  | _, _, .arange n, h => by simp only [Op.Closed] at h
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3, h => by simp only [Op.Closed] at h
  | _, _, .uniform32 word, h => by simp only [Op.Closed] at h
  | _, _, .rand cfg seed offsets, h => by simp only [Op.Closed] at h
  | _, _, .randTensor cfg seed offsets, h => by simp only [Op.Closed] at h
  | _, _, .broadcast e sh, h => by simp only [Op.Closed] at h
  | _, _, .full sh e, h => by simp only [Op.Closed] at h
  | _, _, .withPrecision dtype precision a, h => by simp only [Op.Closed] at h
  | _, _, .castFloat src dst a, h => by simp only [Op.Closed] at h
  | _, _, .castFloatTowardZero src dst a, h => by simp only [Op.Closed] at h
  | _, _, .negFloat dtype a, h => by simp only [Op.Closed] at h
  | _, _, .absFloat dtype a, h => by simp only [Op.Closed] at h
  | _, _, .floatToInt precision src width a, h => by simp only [Op.Closed] at h
  | _, _, .floatToNat precision src width a, h => by simp only [Op.Closed] at h
  | _, _, .castNatToInt a, h => by
      have ih_a := A.flattenOp_of_closed a
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .castIntToNat a, h => by
      have ih_a := A.flattenOp_of_closed a
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .castRealToInt8 a, h => by simp only [Op.Closed] at h
  | _, _, .decodeFloat8E5 dst a, h => by simp only [Op.Closed] at h
  | _, _, .add nd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .sub nd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .mul nd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .div nd bc a b, h => by simp only [Op.Closed] at h
  | _, _, .divRN bc a b, h => by simp only [Op.Closed] at h
  | _, _, .floorDiv id bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .mod id bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .bitAnd bc a b, h => by simp only [Op.Closed] at h
  | _, _, .bitOr bc a b, h => by simp only [Op.Closed] at h
  | _, _, .bitXor bc a b, h => by simp only [Op.Closed] at h
  | _, _, .shiftLeft bc a b, h => by simp only [Op.Closed] at h
  | _, _, .shiftIn t left bc a b, h => by simp only [Op.Closed] at h
  | _, _, .shiftRight bc a b, h => by simp only [Op.Closed] at h
  | _, _, .exp a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceExp a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceLog a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceExpm1 a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceTanh a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceLog1p a, h => by simp only [Op.Closed] at h
  | _, _, .exp2 a, h => by simp only [Op.Closed] at h
  | _, _, .log a, h => by simp only [Op.Closed] at h
  | _, _, .log2 a, h => by simp only [Op.Closed] at h
  | _, _, .sigmoid a, h => by simp only [Op.Closed] at h
  | _, _, .sqrt a, h => by simp only [Op.Closed] at h
  | _, _, .sqrtRN a, h => by simp only [Op.Closed] at h
  | _, _, .rsqrt a, h => by simp only [Op.Closed] at h
  | _, _, .libdeviceRsqrt a, h => by simp only [Op.Closed] at h
  | _, _, .tanh a, h => by simp only [Op.Closed] at h
  | _, _, .sin a, h => by simp only [Op.Closed] at h
  | _, _, .cos a, h => by simp only [Op.Closed] at h
  | _, _, .tan a, h => by simp only [Op.Closed] at h
  | _, _, .atan a, h => by simp only [Op.Closed] at h
  | _, _, .cosh a, h => by simp only [Op.Closed] at h
  | _, _, .sinh a, h => by simp only [Op.Closed] at h
  | _, _, .erf a, h => by simp only [Op.Closed] at h
  | _, _, .minPosInf a, h => by simp only [Op.Closed] at h
  | _, _, .lt cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .le cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .eq cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .gt cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .ge cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .ne cd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .boolAnd bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .boolOr bc a b, h => by
      have ih_a := A.flattenOp_of_closed a
      have ih_b := A.flattenOp_of_closed b
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .boolNot a, h => by
      have ih_a := A.flattenOp_of_closed a
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .max2 bc a b, h => by simp only [Op.Closed] at h
  | _, _, .maximumFloat dtype bc a b, h => by simp only [Op.Closed] at h
  | _, _, .minimumFloat dtype bc a b, h => by simp only [Op.Closed] at h
  | _, _, .pow bc a b, h => by simp only [Op.Closed] at h
  | _, _, .libdevicePowi bc a b, h => by simp only [Op.Closed] at h
  | _, _, .where c a b, h => by simp only [Op.Closed] at h
  | _, _, .ite c a b, h => by simp only [Op.Closed] at h
  | _, _, .natRequire c a, h => by simp only [Op.Closed] at h
  | _, _, .intRequire c a, h => by simp only [Op.Closed] at h
  | _, _, .intFit t a, h => by
      have ih_a := A.flattenOp_of_closed a
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .natFit t a, h => by
      have ih_a := A.flattenOp_of_closed a
      simp only [Op.Closed] at h
      simp_all [flattenOp]
  | _, _, .reduceMin ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceMax ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceMaxNat ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceMaxInt ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceSumInt ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceSum ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceSumBool ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceBitNat bitOp ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceSumTyped dtype ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .reduceMaxTyped dtype ax kd a, h => by simp only [Op.Closed] at h
  | _, _, .scan op ax dir a, h => by simp only [Op.Closed] at h
  | _, _, .scanInt op ax dir a, h => by simp only [Op.Closed] at h
  | _, _, .argMax ax a, h => by simp only [Op.Closed] at h
  | _, _, .argMaxInt ax a, h => by simp only [Op.Closed] at h
  | _, _, .argMaxTyped dtype ax a p, h => by simp only [Op.Closed] at h
  | _, _, .indexedMaxValue dtype ax a, h => by simp only [Op.Closed] at h
  | _, _, .argMin ax a, h => by simp only [Op.Closed] at h
  | _, _, .sort ax a, h => by simp only [Op.Closed] at h
  | _, _, .bitonicMerge descending ax a, h => by simp only [Op.Closed] at h
  | _, _, .sortInt ax a, h => by simp only [Op.Closed] at h
  | _, _, .bitonicMergeInt descending ax a, h => by simp only [Op.Closed] at h
  | _, _, .dot (options := options) a b, h => by simp only [Op.Closed] at h
  | _, _, .dotTyped left right out a b options, h => by simp only [Op.Closed] at h
  | _, _, .dotAcc left right out a b acc options, h => by simp only [Op.Closed] at h
  | _, _, .dotInt (options := options) a b, h => by simp only [Op.Closed] at h
  | _, _, .transpose a, h => by simp only [Op.Closed] at h
  | _, _, .reshape outSh a, h => by simp only [Op.Closed] at h
  | _, _, .remap outSh f a, h => by simp only [Op.Closed] at h
  | _, _, .join a b, h => by simp only [Op.Closed] at h
  | _, _, .gather outSh f a b, h => by simp only [Op.Closed] at h
  | _, _, .split side a, h => by simp only [Op.Closed] at h
  | _, _, .expandDim ax a, h => by simp only [Op.Closed] at h
  | _, _, .ptrBase r, h => by simp only [Op.Closed] at h
  | _, _, .ptrAdd bc p o, h => by simp only [Op.Closed] at h
  | _, _, .ptrAddInt bc p o, h => by simp only [Op.Closed] at h
  | _, _, .ptrSub bc p o, h => by simp only [Op.Closed] at h
  | _, _, .makeBlockPtr r bo ps bs strides offs, h => by simp only [Op.Closed] at h
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs, h => by simp only [Op.Closed] at h
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs, h => by simp only [Op.Closed] at h
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs, h => by simp only [Op.Closed] at h
  | _, _, .makeBlockPtrDynShape r bo ps bs strides offs, h => by simp only [Op.Closed] at h
  | _, _, .advanceBlockPtr p ds, h => by simp only [Op.Closed] at h
  | _, _, .advanceBlockPtrDyn p ds, h => by simp only [Op.Closed] at h
  | _, _, .load d mem mask padding, h => by simp only [Op.Closed] at h
  | _, _, .natToReal a, h => by simp only [Op.Closed] at h
  | _, _, .intToReal a, h => by simp only [Op.Closed] at h
termination_by _ _ e => sizeOf e

/-- A flattened condition selects an arm only if the source condition does. -/
theorem FlatAlloc.selects_flattenOp (A : FlatAlloc) (c : Op .bool []) (b : Bool)
    (h : (A.flattenOp c).Selects b) : c.Selects b := by
  unfold Op.Selects at h ⊢
  by_cases hc : c.Closed
  · rw [A.flattenOp_of_closed c hc] at h
    exact h
  · exact Or.inl hc

theorem FlatAlloc.shapesValid_flattenAccess (A : FlatAlloc) {d : TileDType} {sh : TileShape}
    (mem : MemAccess d sh) (h : mem.ShapesValid) : (A.flattenAccess mem).ShapesValid := by
  cases mem with
  | region r off =>
      have := A.shapesValid_flattenOp off
      simp only [flattenAccess, MemAccess.ShapesValid, Op.ShapesValid, Op.shapeOf] at h ⊢
      all_goals simp_all
  | ptr p =>
      have := A.shapesValid_flattenOp p
      simp only [flattenAccess, MemAccess.ShapesValid, Op.shapeOf] at h ⊢
      all_goals simp_all
  | blockPtr p bc =>
      have := A.shapesValid_flattenOp p
      simp only [flattenAccess, MemAccess.ShapesValid, Op.shapeOf] at h ⊢
      all_goals simp_all

theorem FlatAlloc.shapesValid_flattenMask (A : FlatAlloc) {d : TileDType} {sh : TileShape}
    (mask : MaskOpt d sh) (h : mask.ShapesValid) : (A.flattenMask mask).ShapesValid := by
  cases mask with
  | none => simp [flattenMask, MaskOpt.ShapesValid]
  | mask m =>
      have := A.shapesValid_flattenOp m
      simp only [flattenMask, MaskOpt.ShapesValid, Op.shapeOf] at h ⊢
      all_goals simp_all
  | maskOther m o =>
      have := A.shapesValid_flattenOp m
      have := A.shapesValid_flattenOp o
      simp only [flattenMask, MaskOpt.ShapesValid, Op.shapeOf] at h ⊢
      all_goals simp_all

mutual

/-- Flattening keeps every tensor shape of a statement. -/
theorem FlatAlloc.shapesValid_flattenStmt (A : FlatAlloc) :
    (st : Stmt) → st.ShapesValid → (A.flattenStmt st).ShapesValid
  | .assign d sh n e, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨h.1, A.shapesValid_flattenOp e h.2⟩
  | .store d sh mem v mask, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨h.1, A.shapesValid_flattenAccess mem h.2.1, A.shapesValid_flattenOp v h.2.2.1,
        A.shapesValid_flattenMask mask h.2.2.2⟩
  | .atomicAdd nd sh mem v mask _, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨h.1, A.shapesValid_flattenAccess mem h.2.1, A.shapesValid_flattenOp v h.2.2.1,
        A.shapesValid_flattenMask mask h.2.2.2⟩
  | .atomicRMW op d sh mem input extra mask dest resultType, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      refine ⟨h.1, A.shapesValid_flattenAccess mem h.2.1, A.shapesValid_flattenOp input h.2.2.1,
        ?_, A.shapesValid_flattenMask mask h.2.2.2.2⟩
      cases extra with
      | none => trivial
      | some x => exact A.shapesValid_flattenOp x h.2.2.2.1
  | .forLoop idx n body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact A.shapesValid_flattenStmts body h
  | .forRange idx start stop step body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact A.shapesValid_flattenStmts body h
  | .forRangeDyn idx start stop step body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨A.shapesValid_flattenOp start h.1, A.shapesValid_flattenOp stop h.2.1,
        A.shapesValid_flattenOp step h.2.2.1, A.shapesValid_flattenStmts body h.2.2.2⟩
  | .forRangeInt idx start stop step body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨A.shapesValid_flattenOp start h.1, A.shapesValid_flattenOp stop h.2.1,
        A.shapesValid_flattenOp step h.2.2.1, A.shapesValid_flattenStmts body h.2.2.2⟩
  | .whileLoop c body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨A.shapesValid_flattenOp c h.1, A.shapesValid_flattenStmts body h.2⟩
  | .ifThen c body, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨A.shapesValid_flattenOp c h.1,
        fun hs => A.shapesValid_flattenStmts body (h.2 (A.selects_flattenOp c _ hs))⟩
  | .ifThenElse c tb eb, h => by
      simp only [flattenStmt, Stmt.ShapesValid] at h ⊢
      exact ⟨A.shapesValid_flattenOp c h.1,
        fun hs => A.shapesValid_flattenStmts tb (h.2.1 (A.selects_flattenOp c _ hs)),
        fun hs => A.shapesValid_flattenStmts eb (h.2.2 (A.selects_flattenOp c _ hs))⟩

/-- Flattening keeps every tensor shape of a statement list. -/
theorem FlatAlloc.shapesValid_flattenStmts (A : FlatAlloc) :
    (body : List Stmt) → Stmt.ShapesValidList body → Stmt.ShapesValidList (A.flattenStmts body)
  | [], _ => by simp [flattenStmts, Stmt.ShapesValidList]
  | st :: rest, h => by
      simp only [flattenStmts, Stmt.ShapesValidList] at h ⊢
      exact ⟨A.shapesValid_flattenStmt st h.1, A.shapesValid_flattenStmts rest h.2⟩

end

/-- **The flat-memory bridge**: on the covered fragment, running the
translated kernel on the flattened state is the flattening of the source
run. Every region-model execution theorem transports along this equation to
a single flat address space. -/
theorem FlatAlloc.exec_flatten (A : FlatAlloc) (hd : A.Disjoint)
    (hcov : ∀ r, r ∉ A.regions → A.extent r = 0) (k : Kernel)
    (s : BlockState) (hms : k.TraceSafe A.extent s) (hok : k.FlattenOk)
    (hu : A.UndefShared s) (hv : k.ShapesValid) :
    exec (A.flattenKernel k) (A.flattenState s)
      = (exec k s).map A.flattenState := by
  have hv' : (A.flattenKernel k).ShapesValid := A.shapesValid_flattenStmts k.body hv
  rw [exec_of_shapesValid hv', exec_of_shapesValid hv]
  exact A.stepStmts_flatten hd hcov k.body s hms hok hu

end VeriTile.Triton
