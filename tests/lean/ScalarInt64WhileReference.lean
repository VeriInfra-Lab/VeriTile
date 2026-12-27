import VeriTile.Triton.DSL
namespace VeriTile.Tests.ScalarInt64WhileReference
open VeriTile.Triton
/-- The same loop with the cast of the bound and the types of the constants
written out. The call form under test is not imported. -/
def source : ComputeKernel := lowered_triton (n_rows : i64) {
  tl.call_signature
  n_rows = tl.cast(n_rows, tl.int64)
  row = tl.full([], 0, dtype=tl.int64)
  while row < tl.cast(n_rows, tl.int64) {
    row += tl.full([], 1, dtype=tl.int64)
  }
}
end VeriTile.Tests.ScalarInt64WhileReference
