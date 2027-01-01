import VeriTile.Triton.DSL.Typing.Position

/-
A comparison of the types that the lowering guesses with those of the walk. It is off unless the
option `triton.typeReport` is set, and it changes no kernel.

The lowering notes each guess with the place in the kernel (`Env.guessed`). At the end of a kernel `write` asks
the walk for the type of the same expression. A line of the report has the module, the declaration, the class, the
kind of the guess, the expression, the guess, and the types of the walk or why it has none.
-/

open Lean

namespace VeriTile.Triton.DSL

/-- Compares the types that the lowering guesses with the walk of the types. -/
register_option triton.typeReport : String := {
  defValue := ""
  descr := "the file to which the comparison of the types in a Triton kernel is appended, or \"messages\"; \
    empty: no comparison"
}

namespace TypeReport
open Types Walk

/-- A type that the lowering found for an expression, `text` for a reader. -/
structure Guess where
  kind : String
  expression : Syntax
  /-- `none`: the lowering has no type. -/
  text : Option String
  /-- Whether the guess is right for a value of this type. -/
  agrees : TTy → Bool
  types : Thunk Position?

abbrev Log := IO.Ref (Array Guess)

private unsafe def notedImpl {α : Type} (log : Option Log) (guess : Unit → Guess) (value : α) : α :=
  match log with
  | none => value
  | some log => unsafeBaseIO do log.modify (·.push (guess ())); return value

/-- `value`, and `guess` goes to the log if there is one. -/
@[implemented_by notedImpl, noinline]
def noted {α : Type} (_log : Option Log) (_guess : Unit → Guess) (value : α) : α := value

private def oneLine (text : String) : String :=
  " ".intercalate ((text.split Char.isWhitespace).toList.map (·.toString) |>.filter (!·.isEmpty))

/-- The class of a guess and what the walk says. -/
def classOf (guess : Guess) : String × String :=
  match (do (← guess.types.get).typeOf ⟨guess.expression⟩ : Position.Answer) with
  | .error reason => (if guess.text.isNone then "neither" else "unanswered", oneLine reason)
  | .ok types =>
      let types := types.results.toList.filterMap fun | .ok type => some type | .error _ => none
      let wrong := types.filter (!guess.agrees ·)
      let class' := if wrong.isEmpty then "agree" else if guess.text.isNone then "no guess"
        else if wrong.length < types.length then "differs in a case" else "differs"
      (class', " | ".intercalate (types.map (oneLine ·.describe)).eraseDups)

/-- The lines of a report: the guesses that differ or have no answer, and the number of guesses of each class. -/
def lines (guesses : Array Guess) : List String := Id.run do
  let mut seen : Std.HashSet String := {}
  let mut counts : Std.TreeMap String Nat := {}
  let mut out : Array String := #[]
  for guess in guesses do
    let (class', walk) := classOf guess
    counts := counts.alter s!"{class'}\t{guess.kind}" fun n => some (n.getD 0 + 1)
    unless ["agree", "neither"].contains class' do
      let expression := oneLine (guess.expression.reprint.getD (toString guess.expression))
      let line := "\t".intercalate [class', guess.kind, expression, guess.text.getD "-", walk]
      unless seen.contains line do
        seen := seen.insert line
        out := out.push line
  return out.toList ++ counts.toList.map fun (kind, n) => s!"count\t{kind}\t{n}"

/-- The log for one kernel, if the option asks for one. -/
def log? : CoreM (Option Log) := do
  if (triton.typeReport.get (← getOptions)).isEmpty then return none
  some <$> IO.mkRef #[]

def write (log : Option Log) : Elab.TermElabM Unit := do
  let some log := log | return
  -- The work of the report does not count for the limit of the kernel.
  let heartbeats ← IO.getNumHeartbeats
  let module ← getMainModule
  let declaration := (← Elab.Term.getDeclName?).getD .anonymous
  let lines := (lines (← log.get)).map fun line => s!"{module}\t{declaration}\t{line}\n"
  let target := triton.typeReport.get (← getOptions)
  if target == "messages" then logInfo (String.join lines)
  else
    let file ← IO.FS.Handle.mk target .append
    file.putStr (String.join lines)
  IO.setNumHeartbeats heartbeats

end TypeReport

end VeriTile.Triton.DSL
