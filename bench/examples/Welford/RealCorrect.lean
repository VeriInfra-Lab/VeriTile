import bench.examples.Welford.IO
import bench.examples.Welford.Kernels
import bench.examples.Welford.Proofs.Real
import bench.examples.Welford.Proofs.Domain
import VeriTile.Triton
import VeriTile.Examples.Common
import VeriTile.Meta.StatementAudit

/-! Real correctness of the sources in Kernels.lean.
The explicit uint64 count requires `N < 2^64`; the native Triton tile limit
is smaller. The FP comparison retains its stronger certified count bound.
IO contracts and mathematical formulas are stated below; execution and memory
lemmas are in Proofs/Real.lean. Numerical casts are interpreted over the reals. -/

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)
open scoped VeriTile.Triton.KernelIO₁ₓ₂

/-- The population mean and variance of a nonempty row. The kernel's
quotients divide by the count, which is a genuine division only for `0 < N`
(`welford_domain`); the empty row is the separate program fact below. -/
specification twopass_welford_correct (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (hN : 0 < N) :
    Spec.Real (twopassIO N stride ⊨ fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N))) := by
  have _domain := welford_domain (N := N) hN
  exact twopass_welford_total N stride hBlock hBlock' hWord

/-- The online recurrence computes the same population statistics. -/
specification online_welford_correct (N stride : Nat) (hWord : N < 2^64) (hN : 0 < N) :
    Spec.Real (onlineIO N stride ⊨ fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N))) := by
  have _domain := welford_domain (N := N) hN
  exact online_welford_total N stride hWord

/-- Program behavior on an empty row of the online kernel: it runs, writes
zero to both outputs and keeps every other cell. These zeros are not a mean
or a variance. The two-pass kernel has no empty row: it loads
`tl.arange(0, N)`, which Triton 3.7.1 rejects for `N = 0`. -/
theorem online_welford_empty_row (stride : Nat) :
    onlineIO 0 stride ⊨ fun _ => ((fun _ => 0), (fun _ => 0)) := by
  simpa using online_welford_total 0 stride (by norm_num)

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.WelfordCorrect
