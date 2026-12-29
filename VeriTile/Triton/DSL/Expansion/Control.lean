/-
VeriTile.Triton.DSL.Expansion.Control

Control/range-surface expansion helpers.
-/

import VeriTile.Triton.DSL.Expansion.Common

open Lean

namespace VeriTile.Triton.DSL

/-- Triton 3.7.1 rejects a grid axis other than 0, 1 or 2 in
`tl.program_id` and `tl.num_programs`. A literal axis is known here. -/
private def rejectGridAxis (name : String) (e : TSyntax `tritonExpr) : MacroM Unit := do
  if let some value := pythonIntegerLiteralValue? e then
    unless value == 0 || value == 1 || value == 2 do
      Macro.throwErrorAt e (name ++ ": the axis must be 0, 1 or 2 but got " ++ toString value ++
        ": Triton rejects this")

partial def expandProgramId (e : TSyntax `tritonExpr) : MacroM EOut := do
  rejectGridAxis "tl.program_id" e
  let axisTerm ← natDimTerm "tl.program_id(axis)" e
  pure ⟨← `(Op.programId $axisTerm), .nat, SInfo.scalar, none, none⟩

partial def expandNumPrograms (e : TSyntax `tritonExpr) : MacroM EOut := do
  rejectGridAxis "tl.num_programs" e
  let axisTerm ← natDimTerm "tl.num_programs(axis)" e
  pure ⟨← `(Op.numPrograms $axisTerm), .nat, SInfo.scalar, none, none⟩

/-- `tl.arange(s, e)`: the start and the lanes of `Op.arange`. The length is
`e - s`. Where the names of that difference cancel to a sum without a
subtraction, as in `tl.arange(k * B, (k + 1) * B)`, the length is that sum.

The index of a `tl.static_range` loop is a Python integer in Triton and a
register here: it may stand in the bounds where it cancels from the length.
`expandIndexed` lowers such a start. -/
def expandArangeRange (env : Env) (expandIndexed : TSyntax `tritonExpr → MacroM EOut)
    (s e : TSyntax `tritonExpr) : MacroM EOut := do
  for bound in [s, e] do
    for node in bound.raw.topDown do
      let `(tritonExpr| $i:ident) := (⟨node⟩ : TSyntax `tritonExpr) | continue
      unless nameIsPythonInteger env i.getId.toString do
        if i.getId.toString.startsWith "__veritile_load_" then
          Macro.throwErrorAt bound "tl.arange: a loaded value stands here, and both bounds must be constexpr: Triton rejects this"
        Macro.throwErrorAt bound ("tl.arange: `" ++ i.getId.eraseMacroScopes.toString ++
          "` is a variable of the kernel, and both bounds must be constexpr: Triton rejects this")
  let sTerm ← natDimTerm "tl.arange(start, end) start" s
  let eTerm ← natDimTerm "tl.arange(start, end) end" e
  let index := envIsPythonIndex env
  let first := LengthSum.ofTerm sTerm
  -- Both bounds are int32, which a named start may leave.
  let fitted := first.value?.isNone && !first.mentions index
  -- A length whose names cancel is a number, which Triton checks.
  let arange (start length : TSyntax `term) : MacroM EOut := do
    if let some count := lengthValue? length then
      if count == 0 then
        Macro.throwErrorAt e "tl.arange: the end must be greater than the start: Triton rejects this"
      if count &&& (count - 1) != 0 then
        Macro.throwErrorAt e ("tl.arange: the length " ++ toString count ++ " is not a power of 2: Triton rejects this")
      if count > 2 ^ 20 then
        Macro.throwErrorAt e ("tl.arange: " ++ toString count ++
          " elements exceed Triton's maximum of 1048576: Triton rejects this")
    let lanes ← `(Op.add NumericDType.nat Broadcast.scalarL $start (Op.arange $length))
    pure ⟨← if fitted then `(Op.natFit ⟨IntType.i32, FitKind.undefined⟩ $lanes) else pure lanes,
      .nat, SInfo.vec length, none, none⟩
  if let `(tritonExpr| $n:num) := s then
    if n.getNat == 0 then
      return ⟨← `(Op.arange $eTerm), .nat, SInfo.vec eTerm, none, none⟩
  if LengthSum.notAfter eTerm sTerm then
    Macro.throwErrorAt e "tl.arange: the end must be greater than the start: Triton rejects this"
  let start ← if first.mentions index then pure (← expandIndexed s).term else `(Op.constNat $sTerm)
  let written ← `($eTerm - $sTerm)
  if first.value?.isSome && (lengthValue? eTerm).isSome then return ← arange start written
  match (LengthSum.difference? eTerm sTerm).filter (!·.mentions index) with
  | some length => arange start (← length.term)
  | none => arange start written

end VeriTile.Triton.DSL
