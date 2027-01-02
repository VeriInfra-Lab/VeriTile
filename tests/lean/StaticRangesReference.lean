import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Tests.StaticRangesReference
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("Out",.i32)]
  constexpr := ["HEAD_DIM","KCACHE_X"]

/-- The program written out: the index of a `tl.static_range` loop is a Python
integer, and so is its product with `KCACHE_X`. Beside `tl.arange` the product
must fit int32. The offsets are a computed int32 value and are signed; the address is their
natural value. -/
def reference (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  ComputeKernel.mk [] [Out]
    [.alg (.ifThen (.lt .nat .nil
        (.natRequire (.ne .nat .nil (.constNat KCACHE_X) (.constNat 0)) (.constNat 1)) (.constNat 0)) []),
     ComputeStmt.forLoop "split_x" (HEAD_DIM / KCACHE_X)
      [ComputeStmt.assign .int [KCACHE_X] "offsets"
        (ComputeExpr.alg
          (Op.intFit (IntType.i32 : IntCheck)
            (Op.add .int Broadcast.scalarL
              (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩
                (Op.mul .nat Broadcast.nil (Op.ref .nat [] "split_x") (Op.constNat KCACHE_X))))
              (Op.castNatToInt (Op.arange KCACHE_X))))),
       ComputeStmt.store .int [KCACHE_X]
        (MemAccess.region Out (Op.accessOffset (Op.ref .int [KCACHE_X] "offsets")))
        (ComputeExpr.alg (Op.intToSigned 32 (Op.ref .int [KCACHE_X] "offsets")))
        MaskOpt.none]]
end VeriTile.Tests.StaticRangesReference
