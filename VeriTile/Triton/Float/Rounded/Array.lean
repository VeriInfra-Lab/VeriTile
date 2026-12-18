import VeriTile.Triton.Float.Rounded.Algorithm
import VeriTile.Triton.Float.ArrayProgramIO

/-! The public IO of a rounded-real pair from the arrays of an existing
`ArrayProgramIO` whose read footprint does not depend on the input values.
Input array `i` with footprint `reads i` becomes one channel of shape
`[(reads i).length]`: its element `j` is the array element at the `j`-th
listed offset. Array elements outside the footprint are not inputs, since no
program reads them. Two arrays on the same buffer (aliased views) stay two
channels on that buffer. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

namespace ArrayIO
variable (inputs : List ArrayIOChannel) (reads : Fin inputs.length → List Nat)

/-- Array `i` restricted to its footprint. -/
def input (i : Fin inputs.length) : IOChannel :=
  ⟨inputs[i].dtype, [(reads i).length], inputs[i].buf⟩

/-- The offset of a channel element in its array. -/
def offset (i : Fin (List.ofFn (input inputs reads)).length)
    (idx : TileIndex ((List.ofFn (input inputs reads))[i]).shape) : Nat :=
  let x : TileIndex [(reads (i.cast List.length_ofFn)).length] :=
    Eq.mp (by rw [Algorithm.get_ofFn]; rfl) idx
  (reads (i.cast List.length_ofFn))[x.1]

/-- Element `j` of the footprint of array `i`. -/
def get (xs : ChannelValues Ext (List.ofFn (input inputs reads))) (i : Fin inputs.length)
    (j : Fin (reads i).length) : Value Ext inputs[i].dtype :=
  let i' : Fin (List.ofFn (input inputs reads)).length := i.cast List.length_ofFn.symm
  Eq.mp (by rw [Algorithm.get_ofFn]; rfl)
    (xs i' (Eq.mpr (by rw [Algorithm.get_ofFn]; rfl) ((j, ⟨⟩) : TileIndex [(reads i).length])))

/-- Array `i` up to the capacity `caps i`: element `j` is the array element at offset `j`.
Used when the read footprint depends on input values (gathers). -/
def whole (caps : Fin inputs.length → Nat) (i : Fin inputs.length) : IOChannel :=
  ⟨inputs[i].dtype, [caps i], inputs[i].buf⟩

/-- The offset of a whole-channel element: its index. -/
def position (caps : Fin inputs.length → Nat) (i : Fin (List.ofFn (whole inputs caps)).length)
    (idx : TileIndex ((List.ofFn (whole inputs caps))[i]).shape) : Nat :=
  let x : TileIndex [caps (i.cast List.length_ofFn)] :=
    Eq.mp (by rw [Algorithm.get_ofFn]; rfl) idx
  x.1.val

/-- The arrays of whole channels; offsets at or beyond the capacity give the default value. -/
def extend (caps : Fin inputs.length → Nat)
    (xs : ChannelValues Ext (List.ofFn (whole inputs caps))) : ArrayValues Ext inputs :=
  fun i off =>
    if h : off < caps i then
      let i' : Fin (List.ofFn (whole inputs caps)).length := i.cast List.length_ofFn.symm
      Eq.mp (by rw [Algorithm.get_ofFn]; rfl)
        (xs i' (Eq.mpr (by rw [Algorithm.get_ofFn]; rfl)
          ((⟨off, h⟩, ⟨⟩) : TileIndex [caps i])))
    else defaultValue _

end ArrayIO

open ArrayIO in
/-- The footprints of `inputs` as input channels, and the given output windows. -/
def ofArray (inputs : List ArrayIOChannel) (reads : Fin inputs.length → List Nat)
    (outputs : List IOChannel) (buffers : List RegionName)
    (write : (o : Fin outputs.length) → TileIndex (outputs[o]).shape → Nat)
    (outputMask : (o : Fin outputs.length) → TileIndex (outputs[o]).shape → Prop :=
      fun _ _ => True) : ProgramIO Ext Ext where
  inputs := List.ofFn (input inputs reads)
  outputs := outputs
  scratch := []
  buffers := buffers
  read := fun i _ idx => offset inputs reads i idx
  inputMask := fun _ _ _ => True
  write := fun o _ => write o
  outputMask := fun o _ => outputMask o
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

open ArrayIO in
/-- Whole arrays up to capacities `caps` as input channels (element `j` read at offset
`j`), and the given output windows, which may depend on the arrays. -/
def ofArrayUpTo (inputs : List ArrayIOChannel) (caps : Fin inputs.length → Nat)
    (outputs : List IOChannel) (buffers : List RegionName)
    (write : (o : Fin outputs.length) → ArrayValues Ext inputs → TileIndex (outputs[o]).shape → Nat)
    (outputMask : (o : Fin outputs.length) → ArrayValues Ext inputs →
      TileIndex (outputs[o]).shape → Prop := fun _ _ _ => True) : ProgramIO Ext Ext where
  inputs := List.ofFn (whole inputs caps)
  outputs := outputs
  scratch := []
  buffers := buffers
  read := fun i _ idx => position inputs caps i idx
  inputMask := fun _ _ _ => True
  write := fun o xs => write o (extend inputs caps xs)
  outputMask := fun o xs => outputMask o (extend inputs caps xs)
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

end
end VeriTile.Bench.RoundedExt
