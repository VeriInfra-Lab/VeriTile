import VeriTile.Triton.DSL.Syntax
namespace VeriTile.Triton.DSL.RawBodyControl
open Lean
syntax "tl.full(" "(" tritonExpr,*,? ")" ", " tritonExpr ", " tritonDType ")" : tritonExpr

/-- The tuple shapes of `tl.full`, which the text of a pass may have. -/
partial def normalize (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw := raw.setArgs (← raw.getArgs.mapM normalize)
  match raw with
  | `(tritonExpr| tl.full(($dims:tritonExpr,*), $value:tritonExpr, $dtype:tritonDType)) =>
    let keyword := mkIdent (Name.mkSimple "dtype")
    return (← `(tritonExpr| tl.full([$dims,*], $value, $keyword:ident=$dtype:tritonDType))).raw
  | _ => return raw

end VeriTile.Triton.DSL.RawBodyControl
