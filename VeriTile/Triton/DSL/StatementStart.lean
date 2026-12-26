import Lean

/-! The place where a Python statement may begin. -/

namespace VeriTile.Triton.DSL
open Lean Parser PrettyPrinter

/-- Succeeds first on a line, or after `;`, `{` or `:`. It reads the source
text, since Lean hides the preceding syntax from the parser of a category. -/
def statementStart : Parser where
  fn := fun c s =>
    let lineStart := c.fileMap.lineStart (c.fileMap.toPosition s.pos).line
    let before := (String.Pos.Raw.extract c.fileMap.source lineStart s.pos).toList.reverse
    match before.dropWhile Char.isWhitespace with
    | [] => s
    | previous :: _ =>
        if [';', '{', ':'].contains previous then s
        else s.mkError "a new line or `;` before the statement"

@[combinator_formatter statementStart]
def statementStart.formatter : Formatter := pure ()

@[combinator_parenthesizer statementStart]
def statementStart.parenthesizer : Parenthesizer := pure ()

end VeriTile.Triton.DSL
