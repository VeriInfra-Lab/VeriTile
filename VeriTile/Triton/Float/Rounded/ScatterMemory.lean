import VeriTile.Triton.Float.MaskedScatter
import VeriTile.Meta.StatementAudit

/-! The memory left by an unmasked store, as a fold over the cells written. -/

namespace VeriTile.Triton.FP.SiluExpansion
open Structural

/-- Projection erases register differences without erasing any memory writes. -/
theorem scatter_memory {α ι : Type} (xs : List ι) (region : RegionName)
    (offset : ι → Nat) (value : ι → Cell α) (s : State α) :
    (xs.foldl (fun t i => t.write region (offset i) (value i)) s).mem =
      xs.foldl (fun mem i => fun r o =>
        if r = region ∧ o = offset i then value i else mem r o) s.mem := by
  simpa only [ite_true] using
    State.masked_scatter_memory xs (fun _ => True) region offset value s

#axiomsClean scatter_memory

end VeriTile.Triton.FP.SiluExpansion
