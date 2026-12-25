import VeriTile.Triton.DSL.PythonInlineSuites

namespace VeriTile.Tests.StaticRangesReference
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("Out",.i32)]
  constexpr := ["HEAD_DIM","KCACHE_X"]

/-- The program written out: the index of a `tl.static_range` loop is a Python
integer, and its product with `KCACHE_X` beside `tl.arange` is an int32. The
offsets are a computed int32 value and are signed; the address is their
natural value. -/
def reference (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  ComputeKernel.mk [] [Out]
    [ComputeStmt.forLoop "split_x" (HEAD_DIM / KCACHE_X)
      [ComputeStmt.assign .int [KCACHE_X] "offsets"
        (ComputeExpr.alg
          (Op.intFit (IntType.i32 : IntCheck)
            (Op.add .int Broadcast.scalarL
              (Op.intFit (IntType.i32 : IntCheck)
                (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "split_x"))
                  (Op.castNatToInt (Op.constNat KCACHE_X))))
              (Op.castNatToInt (Op.arange KCACHE_X))))),
       ComputeStmt.store .int [KCACHE_X]
        (MemAccess.region Out (Op.accessOffset (Op.ref .int [KCACHE_X] "offsets")))
        (ComputeExpr.alg (Op.intToSigned 32 (Op.ref .int [KCACHE_X] "offsets")))
        MaskOpt.none]]
end VeriTile.Tests.StaticRangesReference
