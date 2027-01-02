import VeriTile.Triton
import VeriTile.Triton.DSL.Typing.View
import VeriTile.Triton.DSL.BinaryPowerConstants
import VeriTile.Triton.DSL.BinaryPureJitFunctions
import VeriTile.Triton.DSL.ChainedSourceCasts
import VeriTile.Triton.DSL.ConditionalPointerAdvances
import VeriTile.Triton.DSL.ControlSource
import VeriTile.Triton.DSL.GuardedJitFunctions
import VeriTile.Triton.DSL.InlineAsmWordAdd
import VeriTile.Triton.DSL.IntegerJitControl
import VeriTile.Triton.DSL.LoopJitFunctions
import VeriTile.Triton.DSL.MutableScalarCalls
import VeriTile.Triton.DSL.PastedControlSource
import VeriTile.Triton.DSL.PositionalBlockPointer
import VeriTile.Triton.DSL.PositionalLoadOther
import VeriTile.Triton.DSL.ProcedureJitFunctions
import VeriTile.Triton.DSL.PythonBitcastBooleans
import VeriTile.Triton.DSL.RangeForms
import VeriTile.Triton.DSL.RawBodyControl
import VeriTile.Triton.DSL.RecursiveJitFunctions
import VeriTile.Triton.DSL.RegisterShapeBroadcast
import VeriTile.Triton.DSL.SignedRankOneBlockPointers
import VeriTile.Triton.DSL.StatementJitFunctions
import VeriTile.Triton.DSL.StaticRanges
import VeriTile.Triton.DSL.WelfordCallMetadata

/-!
# Every form of the grammar has a meaning for the typing rules

The first part builds an example of every parser of the categories `tritonExpr` and
`tritonStmt`, with every form of its arguments, and asks for its view. A form
without a view fails the test, and so does a module of the DSL with a new parser
that this file does not import. The second part says what some texts mean.
-/

open Lean Elab Command Parser
open VeriTile.Triton.DSL VeriTile.Triton.DSL.View

namespace VeriTile.Tests.TypingView

/-! ## All parsers -/

/-- The parsers of each category, also the scoped ones. -/
def parsersOf (env : Environment) (category : Name) : Array Name := Id.run do
  let mut found := #[]
  for module in [0:env.header.moduleNames.size] do
    for entry in parserExtension.ext.getModuleEntries env module do
      let entry := match entry with | .global e => e | .scoped _ e => e
      if let .parser c name .. := entry then
        if c == category then found := found.push name
  return found

/-- An example of a form, and examples that differ from it in one place. -/
structure Examples where
  usual : Array Syntax
  others : Array (Array Syntax) := #[]

namespace Examples

def then_ (a b : Examples) : Examples :=
  ⟨a.usual ++ b.usual, a.others.map (· ++ b.usual) ++ b.others.map (a.usual ++ ·)⟩

def orElse (a b : Examples) : Examples := ⟨a.usual, a.others ++ #[b.usual] ++ b.others⟩

def map (f : Array Syntax → Array Syntax) (a : Examples) : Examples := ⟨f a.usual, a.others.map f⟩

def add (a : Examples) (more : Array (Array Syntax)) : Examples := { a with others := a.others ++ more }

end Examples

def ofKind (kind : String) (arg : Syntax) : Syntax := mkNode (.str `VeriTile.Triton.DSL kind) #[arg]
def anExpression : Syntax := ofKind "tritonExpr_" (mkIdent `x)
def aStatement : Syntax := mkNode ``tritonPass #[mkAtom "pass"]

mutual
partial def examplesOf (env : Environment) (options : Options) (within : List Name) : ParserDescr → Except String Examples
  | .const name | .parser name => match name.componentsRev.head? with
      | some `ident => return ⟨#[mkIdent `x], #[]⟩
      | some `num | some `numLit => return ⟨#[Syntax.mkNumLit "1"], #[]⟩
      | some `str | some `strLit => return ⟨#[Syntax.mkStrLit "rtz"], #[]⟩
      | some `scientific | some `scientificLit => return ⟨#[Syntax.mkScientificLit "1.5"], #[]⟩
      | some `noWs | some `ws | some `ppSpace | some `statementStart | some `inlineOnly => return ⟨#[], #[]⟩
      | _ => throw s!"the parser {name}"
  | .symbol s | .nonReservedSymbol s _ => return ⟨#[mkAtom s.trimAscii.toString], #[]⟩
  | .unicodeSymbol s .. => return ⟨#[mkAtom s.trimAscii.toString], #[]⟩
  | .unary name d => do
      let x ← examplesOf env options within d
      let list := x.map fun args => #[mkNullNode args]
      match name with
      | `notFollowedBy | `lookahead => return ⟨#[], #[]⟩
      | `optional => return list.add #[#[mkNullNode]]
      | `many => return list.add #[#[mkNullNode], #[mkNullNode (x.usual ++ x.usual)]]
      | `many1 => return list.add #[#[mkNullNode (x.usual ++ x.usual)]]
      | `group => return x.map fun args => #[mkNode groupKind args]
      | `atomic | `withPosition | `ppGroup | `ppIndent | `ppDedent => return x
      | _ => throw s!"the combinator {name}"
  | .binary name a b => do
      let (a, b) := (← examplesOf env options within a, ← examplesOf env options within b)
      match name with
      | `andthen => return a.then_ b
      | `orelse => return a.orElse b
      | _ => throw s!"the combinator {name}"
  | .node kind _ d | .nodeWithAntiquot _ kind d => return (← examplesOf env options within d).map fun args => #[mkNode kind args]
  | .trailingNode kind _ _ d => return (← examplesOf env options within d).map fun args => #[mkNode kind (#[anExpression] ++ args)]
  | .sepBy d sep _ trailing | .sepBy1 d sep _ trailing => do
      let x ← examplesOf env options within d
      let comma := #[mkAtom sep]
      let list := x.map fun args => #[mkNullNode args]
      return list.add (#[#[mkNullNode (x.usual ++ comma ++ x.usual)]] ++ if trailing then #[#[mkNullNode (x.usual ++ comma)]] else #[])
  | .cat `tritonExpr _ => return ⟨#[anExpression], #[]⟩
  | .cat `tritonStmt _ => return ⟨#[aStatement], #[]⟩
  -- The other dtypes have a test of their own.
  | .cat `tritonDType _ => return ⟨#[mkNode `VeriTile.Triton.DSL.tritonDTypeTl.float32 #[mkAtom "tl.float32"]], #[]⟩
  | .cat `term _ => return ⟨#[mkIdent `x], #[]⟩
  | .cat category _ => do
      -- A category that is a part of itself: its first parser is not.
      let parsers := parsersOf env category
      let parsers := if within.contains category then parsers.take 1 else parsers
      let forms ← parsers.mapM (parserExamples env options · (category :: within))
      let some first := forms[0]? | throw s!"the category {category} has no parser"
      return forms.foldl (start := 1) Examples.orElse first

partial def parserExamples (env : Environment) (options : Options) (name : Name) (within : List Name := []) : Except String Examples := do
  let isTrailing := (env.find? name).any (·.type.isConstOf ``TrailingParserDescr)
  let description ← if isTrailing then unsafe env.evalConst TrailingParserDescr options name
    else unsafe env.evalConst ParserDescr options name
  examplesOf env options within description
end

/-- The example with `names` for the names before `=`, in order, and with the
method `method` for a name between a point and a bracket or before a bracket. -/
partial def rename (method : Option Name) (stx : Syntax) : StateM (List Name) Syntax := do
  let .node info kind args := stx | return stx
  let mut out : Array Syntax := #[]
  for (arg, i) in args.zipIdx do
    let next := match args[i + 1]? with | some (.atom _ text) => text | _ => ""
    if arg.isIdent && next == "=" then
      let name := (← get).headD `x
      modify (·.drop 1)
      out := out.push (mkIdent name)
    else match arg.isIdent && next == "(", method with
      | true, some method =>
          let afterPoint := i > 0 && args[i - 1]? matches some (.atom _ ".")
          out := out.push (mkIdent (if afterPoint then method else `x ++ method))
      | _, _ => out := out.push (← rename method arg)
  return .node info kind out

def textOf (stx : Syntax) : String :=
  String.ofList ((stx.reprint.getD "").toList.filter (!·.isWhitespace))

/-- The parameters of the function that the example calls. -/
def parametersOf (stx : Syntax) : List String :=
  match functions.find? fun f => f.names.any fun name => (textOf stx).startsWith (name ++ "(") with
  | some f => f.params
  | none => ["pointer", "value", "mask", "boundary_check", "cache_modifier", "eviction_policy"]

/-- The example with names for its keyword arguments, in every order that the
function may have, and with some methods. -/
def withNames (stx : Syntax) : List Syntax :=
  let params := (parametersOf stx).map (·.toName)
  let orders := (List.range params.length).map (params.drop ·) ++ [params.reverse, [`mask, `other], [`dtype, `value]]
  let renamed (method : Option Name) (names : List Name) := ((rename method stx).run names).1
  stx :: orders.map (renamed none) ++
    [`to, `sum, `max, `reshape, `trans, `ravel, `store, `atomic_add, `dtype.is_fp64].flatMap fun method =>
      [[], [`dtype], [`mask], [`axis]].map (renamed (some method))

/-- Forms that Triton 3.7.1 rejects whatever the arguments are. -/
def rejectedForms : List String := ["tl.async_copy(x,x,x=tl.float32)", "tl.async_wait()", "tl.arange(x)"]

/-- Forms that `Walk.pythonNames` writes after the walk. No walk sees them. -/
def laterForms : List String := ["tl.__python", "tl.__python_signed", "tl.__python_range"]

def isLater (stx : Syntax) : Bool := match stx with
  | .node _ _ args => args[0]?.any fun | .atom _ text => laterForms.contains text.trimAscii.toString | _ => false
  | _ => false

def outcome {α} (view : Except Types.Reject α) : Option Types.Reject := match view with
  | .ok _ => none
  | .error r => some r

def viewOf (category : Name) (stx : Syntax) : Option Types.Reject :=
  if category == `tritonExpr then outcome (viewExpr ⟨stx⟩) else outcome (viewStmt ⟨stx⟩)

run_cmd do
  let env ← getEnv
  for (category, least) in [(`tritonExpr, 270), (`tritonStmt, 120)] do
    let mut wrong : Array String := #[]
    let parsers := parsersOf env category
    for name in parsers do
      match parserExamples env (← getOptions) name with
      | .error e => wrong := wrong.push s!"{name}: no example, because of {e}"
      | .ok examples =>
          if examples.usual[0]?.any isLater then continue
          let mut accepted := false
          let mut last := ""
          for example_ in #[examples.usual] ++ examples.others do
            let stx := example_[0]!
            let text := textOf stx
            for named in withNames stx do
              match viewOf category named with
              | none =>
                  accepted := true
                  break
              | some r =>
                  if isMissing r then wrong := wrong.push s!"{name}: {r.message}; the example is {text}"
                  last := s!"{text}: {r.message}"
          unless accepted || rejectedForms.contains (textOf examples.usual[0]!) do
            wrong := wrong.push s!"{name}: no example has a view. {last}"
    unless wrong.isEmpty do
      throwError "{wrong.size} forms of {category}:\n{"\n".intercalate (wrong.toList.eraseDups.take 60)}"
    if parsers.size < least then throwError "only {parsers.size} parsers of {category}"

-- This file imports every module of the DSL with a parser of the two categories.
run_cmd do
  let up (path : System.FilePath) : System.FilePath := path.parent.getD "."
  let folder := up (up (up (← getFileName)))
  let imported := (← getEnv).header.moduleNames
  let has (text part : String) : Bool := (text.splitOn part).length > 1
  for file in ← (folder / "VeriTile" / "Triton" / "DSL").walkDir do
    if file.extension == some "lean" then
      let text ← IO.FS.readFile file
      if has text "syntax" && (has text ": tritonExpr\n" || has text ": tritonStmt\n") then
        let name := file.fileStem.getD ""
        unless imported.any fun module => module.getString! == name do
          throwError "{file} has a parser that this test does not see; import it here"

-- Every dtype, as the type of a cast.
run_cmd do
  let env ← getEnv
  let types := parsersOf env `tritonDType
  if types.size < 20 then throwError "only {types.size} dtypes"
  for name in types do
    let .ok type := parserExamples env (← getOptions) name | throwError "{name}: no example"
    let cast := mkNode `cast #[mkAtom "tl.cast(", anExpression, mkAtom ", ", type.usual[0]!, mkAtom ")"]
    if let some r := viewOf `tritonExpr cast then throwError "{name}: {r.message}"

/-! ## What some texts mean -/

def show_ (e : Node) : String := textOf e.raw
def showOption (e : Option Node) : String := (e.map show_).getD "-"
def showType (t : TypeRef) : String := match t with
  | .elem e => e.name
  | .named n => s!"named {n}"
  | .ofName n => s!"type of {n}"
  | .elementOf n => s!"element of {n}"
  | .elementOfType n => s!"element of the type of {n}"
  | .typeOf n => s!"the type of {n}"
  | .ofValue e => s!"type of the expression {show_ e}"
  | .elementOfValue e => s!"element of the expression {show_ e}"
  | .value e => s!"the expression {show_ e}"
  | .naturalView => "natural view"
def showTypeOption (t : Option TypeRef) : String := (t.map showType).getD "-"
def list (parts : List String) : String := " | ".intercalate parts
def nodes (l : List Node) : String := s!"[{", ".intercalate (l.map show_)}]"

/-- The meaning as text. -/
partial def describe (view : ExprView) : String := match view with
  | .number n => n.describe
  | .string t => t.quote
  | .none => "None"
  | .dtype t => s!"dtype {showType t}"
  | .name n => s!"name {n}"
  | .member n m => s!"member {n} {m}"
  | .lean t => match leanValue t with
      | .constant kind t => s!"constant {repr kind} {t.reprint.getD ""}"
      | .argument e => s!"argument {e}"
      | .integerArgument natural => s!"integer argument {natural}"
      | .untyped _ => "untyped"
  | .pythonFloat negated x => s!"float {negated} {textOf x}"
  | .same x => s!"same {show_ x}"
  | .compileTime parts view => s!"{describe view}; compile time {nodes parts}"
  | .tuple parts => s!"tuple {nodes parts}"
  | .component t i => list ["component", show_ t, show_ i]
  | .binary op a b => list [op.symbol, show_ a, show_ b]
  | .compare op a b => list [op.symbol, show_ a, show_ b]
  | .sameDType n equal t => list ["dtype test", toString n, toString equal, showType t]
  | .boolOp isAnd a rest => list ((if isAnd then "and" else "or") :: (a :: rest).map show_)
  | .not x => s!"not {show_ x}"
  | .neg x => s!"neg {show_ x}"
  | .invert x => s!"invert {show_ x}"
  | .conditional c a b => list ["conditional", show_ c, show_ a, show_ b]
  | .isNone n equal => s!"is None {show_ n} {equal}"
  | .tensorBinary op a b => list ["tl", op.symbol, show_ a, show_ b]
  | .pythonExtremum largest a b => list ["python extremum", toString largest, show_ a, show_ b]
  | .extremum largest a b => list ["extremum", toString largest, show_ a, show_ b]
  | .fdiv a b => list ["fdiv", show_ a, show_ b]
  | .divRn a b => list ["div_rn", show_ a, show_ b]
  | .umulhi a b => list ["umulhi", show_ a, show_ b]
  | .cdiv a b => list ["cdiv", show_ a, show_ b]
  | .hostCdiv a b => list ["host cdiv", show_ a, show_ b]
  | .clamp x a b => list ["clamp", show_ x, show_ a, show_ b]
  | .fma x y z => list ["fma", show_ x, show_ y, show_ z]
  | .where_ c a b => list ["where", show_ c, show_ a, show_ b]
  | .libdevicePow a b => list ["pow", show_ a, show_ b]
  | .wordAdd a b t => list ["word add", show_ a, show_ b, showType t]
  | .math f x => list ["math", f.name, show_ x]
  | .libdevice f x => list ["libdevice", f, show_ x]
  | .sigmoid x => s!"sigmoid {show_ x}"
  | .abs x => s!"abs {show_ x}"
  | .toTensor x => s!"to_tensor {show_ x}"
  | .wordOperand x => s!"word {show_ x}"
  | .cast x t r => list ["cast", show_ x, showType t, toString (repr r)]
  | .castMethod x t r => list ["method cast", show_ x, showType t, toString (repr r)]
  | .bitcast x t => list ["bitcast", show_ x, showType t]
  | .storeCast x t => list ["store cast", show_ x, showType t]
  | .integerAs x t => list ["integer", show_ x, showType t]
  | .launchIndex => "launch index"
  | .arange a b => list ["arange", show_ a, show_ b]
  | .full v t => list ["full", show_ v, showTypeOption t]
  | .zerosLike x => s!"zeros_like {show_ x}"
  | .moved _ x => s!"moved {show_ x}"
  | .joined f a b => list ["joined", f, show_ a, show_ b]
  | .split x => s!"split {show_ x}"
  | .splitPart x => s!"split part {show_ x}"
  | .broadcast a b => list ["broadcast", show_ a, show_ b]
  | .gather x i => list ["gather", show_ x, show_ i]
  | .swizzle2d i j a b c => list ("swizzle2d" :: [i, j, a, b, c].map show_)
  | .rank n => s!"rank {n}"
  | .reduce kind x t => list ["reduce", kind.name, show_ x, showTypeOption t]
  | .topk x k => list ["topk", show_ x, show_ k]
  | .histogram x m => list ["histogram", show_ x, showOption m]
  | .associativeScan x f => list ["scan", show_ x, toString f]
  | .dot a b acc t => list ["dot", show_ a, show_ b, showOption acc, showTypeOption t]
  | .welford args => s!"welford {nodes args}"
  | .load p m o t volatile => list (["load", show_ p, showOption m, showOption o, showTypeOption t] ++ if volatile then ["volatile"] else [])
  | .atomic op p v m => list ["atomic", op.name, show_ p, show_ v, showOption m]
  | .atomicCas p c v => list ["cas", show_ p, show_ c, show_ v]
  | .blockPtr b sh st off => list ["block pointer", show_ b, nodes sh, nodes st, nodes off]
  | .advance p off => list ["advance", show_ p, nodes off]
  | .descriptor b sh st => list ["descriptor", show_ b, nodes sh, nodes st]
  | .descriptorRead v r => list ["descriptor read", show_ v, showOption r]
  | .descriptorCall d m args => list ["descriptor call", toString d, m, nodes args]
  | .random f args => list ["random", toString (repr f), nodes args]
  | .call f args => list ["call", toString f, nodes args.positional, toString (args.named.map (·.1))]
  | .isFp64 n => s!"is_fp64 {n}"
  | .finiteHelper x => s!"finite helper {show_ x}"

def bodySize (b : Body) : String := s!"{b.size} statements"

partial def describeStatement (view : StmtView) : String := match view with
  | .nothing => "nothing"
  | .compileTime parts view => s!"{describeStatement view}; compile time {nodes parts}"
  | .assign (.name n) v => list ["assign", toString n, show_ v]
  | .assign (.tuple l) v => list ["assign", toString l, show_ v]
  | .assignConstexpr n v => list ["constexpr", toString n, show_ v]
  | .update n op v => list ["update", toString n, op.symbol, show_ v]
  | .evaluate v => s!"evaluate {show_ v}"
  | .store p v m => list ["store", show_ p, show_ v, showOption m]
  | .descriptorWrite m p mask v r => list ["descriptor write", m, show_ p, show_ mask, show_ v, showOption r]
  | .branch arms no => list ("branch" :: arms.map (fun (test, body) => s!"{show_ test}: {bodySize body}") ++ [bodySize no])
  | .while_ test body => list ["while", show_ test, bodySize body]
  | .for_ i a b c body => list ["for", toString i, showOption a, showOption b, showOption c, bodySize body]
  | .staticFor i a b c body => list ["static for", toString i, showOption a, showOption b, showOption c, bodySize body]
  | .staticAssert t => s!"static_assert {show_ t}"
  | .deviceAssert t m => list ["device_assert", show_ t, showOption m]
  | .assume t => s!"assume {show_ t}"
  | .print device l => s!"{if device then "device print" else "print"} {nodes l}"
  | .return_ l => s!"return {nodes l}"
  | .pointers l => list ("pointers" :: l.map fun (n, t) => s!"{n}: {showType t}")
  | .argument n t => s!"argument {n}: {showType t}"
  | .helper f x v => list ["helper", toString f, toString x, show_ v]
  | .helperAlias n f => s!"helper {n} is {f}"

def textIs (category : Name) (cases : List (String × String)) : CommandElabM Unit := do
  let env ← getEnv
  let mut wrong : List String := []
  for (text, wanted) in cases do
    let found ← match runParserCategory env category text with
      | .error e => pure s!"no syntax: {e}"
      | .ok stx => pure <| if category == `tritonExpr then
          match viewExpr ⟨stx⟩ [`d] with | .ok view => describe view | .error r => r.message
        else match viewStmt ⟨stx⟩ [`d] with | .ok view => describeStatement view | .error r => r.message
    if found != wanted then wrong := wrong ++ [s!"{text}\n  is     {found}\n  not    {wanted}"]
  unless wrong.isEmpty do throwError "{"\n".intercalate wrong}"

def expressions : List (String × String) := [
  ("3", "the Python integer 3"), ("1.5", "the Python float 1.5"), ("True", "True"), ("false", "False"),
  ("None", "None"), ("x", "name x"), ("x.T", "moved x"), ("x.shape", "member x shape"), ("x.dtype", "dtype type of x"),
  ("x.dtype.element_ty", "dtype element of x"), ("tl.float16", "dtype fp16"), ("(x + 1)", "same x+1"),
  ("$((n : Nat))", "constant VeriTile.Triton.DSL.ConstantKind.natural n "), ("$(n)", "untyped"),
  ("$((VeriTile.Triton.DSL.CallValue.integer64 A : Int))", "argument int64"),
  ("$((VeriTile.Triton.DSL.CallValue.fp32 A : ℝ))", "argument fp32"),
  ("$((VeriTile.Triton.DSL.CallValue.integer A : Int))", "integer argument false"),
  ("float(\"inf\")", "float false \"inf\""), ("-float(\"inf\")", "neg float(\"inf\")"),
  -- Operators
  ("a + b * c", "+ | a | b*c"), ("a - b - c", "- | a-b | c"), ("a // b", "// | a | b"), ("a ** b", "** | a | b"),
  ("a >> 2", ">> | a | 2"), ("a <= b", "<= | a | b"), ("x == tl.int8", "dtype test | x | true | int8"),
  ("x.dtype != tl.int8", "dtype test | x.dtype | false | int8"), ("-x", "neg x"), ("-3", "neg 3"), ("~x", "invert x"),
  ("not x", "not x"), ("a and b and c", "and | a | b | c"), ("(a and b) and c", "and | (aandb) | c"),
  ("a and b or c", "or | aandb | c"), ("a if c else b", "conditional | c | a | b"),
  ("(a if c else b)", "same aifcelseb"), ("x is None", "is None x true"), ("x is not None", "is None x false"),
  -- Calls
  ("tl.add(a, b)", "tl | + | a | b"), ("max(a, b)", "python extremum | true | a | b"),
  ("tl.minimum(a, b)", "extremum | false | a | b"), ("tl.where(c, a, b)", "where | c | a | b"),
  ("tl.sqrt(x)", "math | sqrt | x"), ("libdevice.llrint(x)", "libdevice | llrint | x"), ("tl.clamp(x, 0, 1)", "clamp | x | 0 | 1"),
  ("tl.cast(x, tl.int8)", "cast | x | int8 | none"),
  ("tl.cast(x, tl.float16, fp_downcast_rounding=\"rtz\")", "cast | x | fp16 | some (VeriTile.Triton.DSL.Types.Rounding.towardZero)"),
  ("tl.cast(x, tl.int32, bitcast=True)", "bitcast | x | int32"), ("x.to(tl.int8)", "method cast | x | int8 | none"),
  ("x.to(y.dtype)", "method cast | x | type of y | none"), ("x.to(p.dtype.element_ty)", "method cast | x | element of p | none"),
  ("(a + b).to(tl.int8)", "method cast | (a+b) | int8 | none"), ("x.to(tl.int32, bitcast=True)", "bitcast | x | int32"),
  ("x.to(dtype=tl.int32)", "method cast | x | int32 | none"),
  ("x.to(E)", "method cast | x | named E | none"),
  ("tl.full([4], 0, tl.int8)", "full | 0 | int8"), ("tl.full([4], value=0, dtype=p.dtype.element_ty)", "full | 0 | element of p"),
  ("tl.zeros([4, 4], dtype=tl.float32)", "full | 0 | fp32"), ("tl.zeros([4])", "full | 0 | -"),
  ("tl.arange(0, n)", "arange | 0 | n"), ("tl.program_id(axis=0)", "launch index"),
  ("tl.sum(x, axis=0)", "reduce | tl.sum | x | -"), ("tl.sum(x, 0, dtype=tl.float32)", "reduce | tl.sum | x | fp32"),
  ("x.sum(0)", "reduce | tl.sum | x | -"), ("tl.exp(x).sum(axis=1)", "reduce | tl.sum | tl.exp(x) | -"),
  ("tl.max(x, axis=0, return_indices=True)", "reduce | tl.max with indices | x | -"),
  ("x.max(axis=0, return_indices=False)", "reduce | tl.max | x | -"), ("tl.topk(x, 4)", "topk | x | 4"),
  ("tl.histogram(x, 16, mask=m)", "histogram | x | m"), ("tl.dot(a, b, acc)", "dot | a | b | acc | -"),
  ("tl.dot(a, b, out_dtype=tl.float16)", "dot | a | b | - | fp16"),
  ("tl.associative_scan(x, f, axis=0)", "scan | x | f"), ("tl.reshape(x, [2, 4])", "moved x"), ("x.reshape(2, 4)", "moved x"),
  ("x.trans(1, 0)", "moved x"), ("x[:, None]", "moved x"), ("t[1]", "component | t | 1"), ("t[-1]", "component | t | -1"),
  ("tl.multiple_of(x, 8)", "moved x"), ("tl.cat(a, b, dim=1)", "joined | cat | a | b"), ("tl.gather(x, i, 0)", "gather | x | i"),
  -- Memory
  ("tl.load(p + i)", "load | p+i | - | - | -"), ("tl.load(p, m, 0.0)", "load | p | m | 0.0 | -"),
  ("tl.load(p, mask=m, other=0)", "load | p | m | 0 | -"), ("tl.load(p, mask=None)", "load | p | - | - | -"),
  ("tl.load(p, volatile=True)", "load | p | - | - | - | volatile"),
  ("tl.load(p, boundary_check=(0, 1))", "load | p | - | - | -"), ("tl.load(p, mask=m).to(tl.int8)", "method cast | tl.load(p,mask=m) | int8 | none"),
  ("tl.atomic_add(p, 1, mask=m)", "atomic | add | p | 1 | m"), ("tl.atomic_cas(p, 0, 1)", "cas | p | 0 | 1"),
  ("tl.make_block_ptr(base=p, shape=(M, N), strides=(N, 1), offsets=(i, 0), block_shape=(4, 8), order=(1, 0))",
    "block pointer | p | [M, N] | [N, 1] | [i, 0]"),
  ("tl.advance(p, (0, 8))", "advance | p | [0, 8]"), ("tl.advance(p, offsets=(0, 8))", "advance | p | [0, 8]"),
  -- A descriptor and a tensor have methods of the same name.
  ("d.load([i, 0])", "descriptor call | d | load | [[i,0]]"), ("d.gather(i, 0)", "descriptor call | d | gather | [i, 0]"),
  ("x.gather(i, 0)", "gather | x | i"),
  ("tl.load_tensor_descriptor(d, [0, i])", "descriptor call | d | load | [[0,i]]"),
  ("tl.store_tensor_descriptor(d, [0, i], x)", "descriptor call | d | store | [[0,i], x]"),
  -- Others
  ("tl.randint(seed, offs)", "random | VeriTile.Triton.DSL.View.RandomFunction.randint | [seed, offs]"),
  ("f(x)", "call | f | [x] | []"), ("f(x, k=2)", "call | f | [x] | [k]"),
  -- Errors, as Python has them
  ("tl.arange(8)", "Triton rejects tl.arange: the argument `end` is missing"),
  ("tl.sum(x, foo=1)", "Triton rejects tl.sum: it has no argument `foo`"),
  ("tl.dot(a, b, acc, acc=c)", "Triton rejects tl.dot: the argument `acc` is given twice"),
  ("x.dtype.is_fp32()", "`.dtype.is_fp32()` is not supported: compare the element type of a pointer, as in `X.dtype.element_ty == tl.float32`"),
  ("x.foo(1)", "Triton rejects `.foo`: a tensor has no such method")]

def statements : List (String × String) := [
  ("pass", "nothing"), ("x = a + b", "assign | x | a+b"), ("x := a", "assign | x | a"), ("x : tl.constexpr = 3", "constexpr | x | 3"),
  ("x : tl.int32 = 3", "assign | x | 3"), ("x += a", "update | x | + | a"), ("x //= a", "update | x | // | a"),
  ("x <<= 2", "update | x | << | 2"), ("x >>= 2", "update | x | >> | 2"), ("a, b = x, y", "assign | [a, b] | x,y"),
  ("a, b = tl.split(x)", "assign | [a, b] | tl.split(x)"), ("(a, b) = (x, y)", "assign | [a, b] | (x,y)"),
  ("t = (x, y)", "assign | t | (x,y)"), ("t = x, y", "assign | t | x,y"), ("t = (x,)", "assign | t | (x,)"),
  ("a, _ = tl.split(x)", "assign | [a, _] | tl.split(x)"),
  ("a, i = tl.max(x, axis=0, return_indices=True)", "assign | [a, i] | tl.max(x,axis=0,return_indices=True)"),
  ("a, b = f(x, y)", "assign | [a, b] | f(x,y)"), ("a, b, c, e = tl.philox(s, w, x, y, z)", "assign | [a, b, c, e] | tl.philox(s,w,x,y,z)"),
  ("tl.store(p, x)", "store | p | x | -"), ("tl.store(p, x, mask=m)", "store | p | x | m"), ("tl.store(p, x, m)", "store | p | x | m"),
  ("p.store(x)", "store | p | x | -"), ("d.store([i, 0], x)", "evaluate d.store([i,0],x)"),
  ("tl.atomic_add(p, 1)", "evaluate tl.atomic_add(p,1)"), ("tl.exp(x)", "evaluate tl.exp(x)"),
  -- What a pass leaves of `x: tl.constexpr = 1 // 0` if nothing reads `x`.
  ("tl.evaluated 1 // 0", "evaluate 1//0"),
  ("if c { pass }", "branch | c: 1 statements | 0 statements"),
  ("if c { pass } elif a > 0 { pass } else { pass }", "branch | c: 1 statements | a>0: 1 statements | 1 statements"),
  ("while i < n { i += 1 }", "while | i<n | 1 statements"), ("for i in range(n) { pass }", "for | i | - | n | - | 1 statements"),
  ("for i in tl.range(a, b, 2, num_stages=3) { }", "for | i | a | b | 2 | 0 statements"),
  ("for i in tl.static_range(0, n, 2) { pass }", "static for | i | 0 | n | 2 | 1 statements"),
  ("tl.for i in 4 { pass }", "for | i | - | 4 | - | 1 statements"),
  ("tl.static_range i in descending $(a), $(b), $(c) { pass }", "static for | i | $(a) | $(b) | -$(c) | 1 statements"),
  ("tl.static_assert(n > 0, \"text\")", "static_assert n>0"), ("tl.assume(n > 0)", "assume n>0"),
  ("tl.device_assert(c, \"text\", mask=m)", "device_assert | c | m"), ("tl.device_print(\"text\", x)", "device print [\"text\", x]"),
  ("return", "return []"), ("return None", "return []"), ("return x, y", "return [x, y]"),
  ("tl.region X = tl.float32, Y = tl.int8", "pointers | X: fp32 | Y: int8"), ("tl.param a : tl.int64", "argument a: int64"),
  ("tl.source_helper u = tl.uint_to_uniform_float", "helper u is tl.uint_to_uniform_float"),
  ("tl.async_wait()", "Triton rejects `tl.async_wait`: Triton 3.7.1 has no such function")]

run_cmd do
  textIs `tritonExpr expressions
  textIs `tritonStmt statements

end VeriTile.Tests.TypingView
