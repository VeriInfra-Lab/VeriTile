import VeriTile.Triton.DSL.PythonInlineSuites

namespace VeriTile.Tests.StaticRangesReference
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("Out",.i32)]
  constexpr := ["HEAD_DIM","KCACHE_X"]

/-- The program written out: the index of a `tl.static_range` loop is a Python
integer, so `split_x * KCACHE_X` is Python arithmetic and `KCACHE_X` carries
no check of its own; the product is an int32 beside `tl.arange`. -/
def reference (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  ComputeKernel.mk [] [Out]
    [ComputeStmt.forLoop "split_x" (HEAD_DIM / KCACHE_X)
      [ComputeStmt.assign .nat [KCACHE_X] "offsets"
        (ComputeExpr.alg
          (Op.natFit (IntType.i32 : IntCheck)
            (Op.add .nat Broadcast.scalarL
              (Op.natFit (IntType.i32 : IntCheck)
                (Op.mul .nat Broadcast.nil (Op.ref .nat [] "split_x") (Op.constNat KCACHE_X)))
              (Op.arange KCACHE_X)))),
       ComputeStmt.store .int [KCACHE_X]
        (MemAccess.region Out (Op.ref .nat [KCACHE_X] "offsets"))
        (ComputeExpr.alg (Op.intToSigned 32 (Op.castNatToInt (Op.ref .nat [KCACHE_X] "offsets"))))
        MaskOpt.none]]
end VeriTile.Tests.StaticRangesReference
