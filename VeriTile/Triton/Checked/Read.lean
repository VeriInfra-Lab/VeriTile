import VeriTile.Triton.Checked.Kernel
import VeriTile.Triton.DSL.Typing.Walk
import VeriTile.Triton.DSL.SourceBinding
import Mathlib.Data.Real.Basic

/-
The data of a kernel, from the text that `triton` elaborates.

The views of the statements and the constants are those of the walk, so there is no second
reading of the text. An error is the reason why the data has no form for the kernel.
-/

open Lean Meta

namespace VeriTile.Triton.DSL.Checked
open Types View Walk

/-- What the walk reads of a kernel. -/
structure Reading where
  slots : List (Name × Family VeriTile.Triton.DSL.Slot)
  terms : Std.HashMap String (Except String (Family VeriTile.Triton.DSL.Slot))
  constants : NameMap Expr
  statements : Array (TSyntax `tritonStmt)
  /-- Use the same test as the source walk. A loop that permutes names
  should not enumerate their values if only their types are needed. -/
  trackIntegerLocals : Bool := statements.any (needsIntegerLocals ·.raw)
  repeated : Array (List Node) := if trackIntegerLocals then repeatedTests statements.toList else #[]
  /-- The parts of the kernel that Triton visits for the constants for which it does not reject the kernel. -/
  visited : Std.HashSet Visited := {}

/-- What the reader has given numbers to. -/
structure Numbers where
  names : Array Name := #[]
  constants : Array (Name × ConstantKind) := #[]
  dtypes : Array Name := #[]
  loops : Nat := 0
  /-- Numbers for the values of tuples. -/
  tuples : Nat := 0
  /-- The names in a number that a pass computed from constants. -/
  inNumbers : List Name := []
  /-- Names with a value that the data cannot hold, and why. -/
  unreadable : List (Name × String) := []

abbrev ReadM := StateT Numbers (Except String)

private def position {α} [BEq α] (xs : Array α) (x : α) : Nat × Array α := match xs.idxOf? x with
  | some i => (i, xs)
  | none => (xs.size, xs.push x)

private def name (n : Name) : ReadM Var := modifyGet fun s => let (i, xs) := position s.names n; (i, { s with names := xs })
private def dtypeNumber (n : Name) : ReadM Nat := modifyGet fun s => let (i, xs) := position s.dtypes n; (i, { s with dtypes := xs })

/-- The constants of the walk have names, and those of the data have numbers. -/
private def number : PyExpr → ReadM PyExpr
  | .name n k => do
      let s ← get
      match s.constants.findIdx? (·.1 == n) with
      | some i => return constant i k
      | none =>
          set { s with constants := s.constants.push (n, k) }
          return constant s.constants.size k
  | .index .. => throw "an index of the walk"
  | .binary o a b => return .binary o (← number a) (← number b)
  | .compare o a b => return .compare o (← number a) (← number b)
  | .extremum l a b => return .extremum l (← number a) (← number b)
  | .neg a => return .neg (← number a)
  | .invert a => return .invert (← number a)
  | .not a => return .not (← number a)
  | .toFloat a => return .toFloat (← number a)
  | e => return e

private def numbered {α} : PyValue α → ReadM (PyValue α)
  | .known a => return .known a
  | .unknown e => return .unknown (← number e)

private def type : TTy → ReadM TTy
  | .py (.bool b) => return .py (.bool (← numbered b))
  | .py (.int n) => return .py (.int (← numbered n))
  | .py (.float (.known x)) => return .py (.float (.unknown (.float x.toBits)))
  | .py (.float x) => return .py (.float (← numbered x))
  | .string s => return .string (← numbered s)
  | t => return t

/-- What the text means that has a value before the kernel starts. -/
private def given (slot : Family VeriTile.Triton.DSL.Slot) : ReadM Start := do
  match slot.only? with
  | some (.held h _) => return .value (← type h.type)
  | some _ => throw "a name without a value"
  | none =>
      let some node := slot.nodes[0]? | throw "a value with several cases"
      let .dtype p := node.question | throw "a value with several cases"
      if slot.results.all fun | .held { type := .dtype _, .. } _ => Bool.true | _ => Bool.false then return .dtype (← dtypeNumber p)
      if slot.results.all fun | .held { type := .ptr _, .. } _ => Bool.true | _ => Bool.false then return .ptr (← dtypeNumber p)
      throw "a value with several cases"

variable (reading : Reading)

/-- A number of the text, also in brackets or with its type: `(4 : Nat)`. -/
private partial def literal? (stx : Syntax) : Option Nat :=
  if stx.isOfKind ``Lean.Parser.Term.paren || stx.isOfKind ``Lean.Parser.Term.typeAscription || stx.getKind == choiceKind || stx.isOfKind nullKind then
    stx.getArgs.findSome? literal?
  else stx.isNatLit?

/-- The first part of a number that a pass computed, for which Triton may reject the kernel although the number has a value:
a division by zero. A divisor that the text has as a number is known. -/
private partial def division? (stx : Syntax) : Option String :=
  let here := match stx with
    | .node _ _ #[_, .atom _ op, b] => if (op == "/" || op == "%") && (literal? b).all (· == 0) then some "the division" else none
    | .node _ ``Lean.Parser.Term.app args =>
        let f := args[0]?.getD Syntax.missing
        if f.isIdent && [`min, `max].contains f.getId.eraseMacroScopes then none else some "the function"
    | _ => none
  here.or (stx.getArgs.findSome? division?)

private partial def idents (stx : Syntax) : List Name :=
  if stx.isIdent then [stx.getId.eraseMacroScopes] else stx.getArgs.toList.flatMap idents

private def term (kind : ConstantKind) (stx : Syntax) (text : String) : ReadM KExpr := do
  -- The name of a constant has its value of this place: the kernel may assign it.
  if stx.isIdent then
    let n := stx.getId.eraseMacroScopes
    if (← get).names.contains n then return .name (← name n)
  else if let some part := division? stx then throw s!"{part} in `{text}`, a number that Triton computes"
  else modify fun s => { s with inNumbers := idents stx ++ s.inNumbers }
  match reading.terms.get? text with
  | none =>
      return .value (← type (constantType kind text))
  | some (.error reason) => throw reason
  | some (.ok slot) => match ← given slot with
      | .value t => return .value t
      | _ => throw "a dtype in a term"

private def lean (stx : Syntax) : ReadM KExpr := match leanValue stx with
  | .argument e => return .value (.tensor e)
  | .integerArgument _ => return .value (.tensor .int32)
  | .constant kind stx' => term reading kind stx' (termText stx)
  | .untyped stx' => term reading .natural stx' (termText stx)

private def floatValue (x : Float) : KExpr := .value (.py (.float (.unknown (.float x.toBits))))

private def pythonFloat (stx : Syntax) : ReadM KExpr := do
  if let some text := stx.isStrLit? then
    match text.trimAscii.toString.toLower with
    | "inf" | "infinity" => return floatValue (1.0 / 0.0)
    | "-inf" | "-infinity" => return floatValue (-1.0 / 0.0)
    | "nan" => return floatValue (0.0 / 0.0)
    | _ => throw "`float` of a string"
  if let some n := stx.isNatLit? then return floatValue (Float.ofNat n)
  if let some (d, s, e) := stx.isScientificLit? then return floatValue (Float.ofScientific d s e)
  match ← lean reading stx with
  | .value (.py (.float x)) => return .value (.py (.float x))
  | .value (.py (.int (.known n))) => return floatValue (Float.ofInt n)
  | .value (.py n) => return .value (.py (.float (.unknown (.toFloat n.expr))))
  | _ => throw "`float` of a value of the kernel"

private def none_ : KExpr := .value .none

/-- The value of a name. -/
private def held (n : Name) : ReadM KExpr := do
  if let some r := (← get).unreadable.lookup n then throw s!"the name `{n}`: {r}"
  return .name (← name n)

mutual
private partial def dtype : TypeRef → ReadM KExpr
  | .elem e => return .value (.dtype e)
  | .named n => held n
  | .ofName n => return .op .dtypeOf [← held n]
  | .elementOf n => return .op .elementOf [← held n]
  | .elementOfValue e => return .op .elementOf [← expr e]
  | .value e => expr e
  | .elementOfType n => throw s!"`{n}.type.element_ty` depends on the shape"
  | .typeOf n => throw s!"`{n}.type` depends on the shape"
  | .ofValue e => return .op .dtypeOf [← expr e]
  | .naturalView => return .value (.dtype .int32)
private partial def exprs (es : List Node) : ReadM (List KExpr) := es.mapM expr
private partial def option (e : Option Node) : ReadM KExpr := match e with
  | none => return none_
  | some e => expr e
private partial def expr (e : Node) : ReadM KExpr := do
  match viewExpr e with
  | .error r => throw r.message
  | .ok v => view v e
/-- The numbers of a shape. -/
private partial def needed (e : Node) : ReadM (List KExpr) := match viewExpr e with
  | .ok (.tuple parts) => return (← parts.mapM needed).flatten
  | _ => return [← expr e]
private partial def view (v : ExprView) (e : Node) : ReadM KExpr := do
  let op (o : Op) (es : List Node) : ReadM KExpr := return .op o (← exprs es)
  match v with
  | .number n => return .value (← type (.py n))
  | .string s => return .value (.string (.known s))
  | .none => return none_
  | .tuple parts => op (.tuple reading.trackIntegerLocals) parts
  | .component t i => op .component [t, i]
  | .dtype t => dtype t
  | .name n => held n
  | .member base field =>
      -- A field of a Lean structure is a constant of its own.
      if reading.slots.any (·.1 == .str base field) then held (.str base field)
      else throw s!"the data has no form for `{ErrorText.shown e.raw}`"
  | .lean t => lean reading t
  | .pythonFloat Bool.false t => pythonFloat reading t
  | .pythonFloat Bool.true t => return .op .neg [← pythonFloat reading t]
  | .same e => expr e
  | .compileTime parts v => return .op .compileTime ((← parts.mapM needed).flatten ++ [← view v e])
  | .binary o a b => op (.binary o) [a, b]
  | .compare o a b => op (.compare o) [a, b]
  | .sameDType n equal t => do
      let t ← dtype t
      let compare : ReadM KExpr := return .op (.compare (if equal then .eq else .ne)) [← held n, t]
      match n with
      | .str (.str base "dtype") "element_ty" => return .op (.isDType Bool.true equal) [← held base, t]
      | .str (.str _ "type") "element_ty" => throw s!"`{n}` depends on the shape"
      | .str base "dtype" => return .op (.isDType Bool.false equal) [← held base, t]
      | .str _ "type" => if reading.slots.any (·.1 == n) then compare else throw s!"`{n}` depends on the shape"
      | _ => compare
  | .boolOp isAnd a rest => return .boolOp isAnd (← exprs (a :: rest))
  | .not x => op .not [x]
  | .neg x => op .neg [x]
  | .invert x => op .invert [x]
  | .conditional c a b => return .conditional (← expr c) (← expr a) (← expr b)
  | .pythonExtremum l a b => op (.pythonExtremum l) [a, b]
  | .extremum l a b => op (.extremum l) [a, b]
  | .fdiv a b => op .fdiv [a, b]
  | .cdiv a b => op .cdiv [a, b]
  | .clamp x a b => op .clamp [x, a, b]
  | .where_ c a b => op .where_ [c, a, b]
  | .math f x => op (.math f) [x]
  | .libdevice f x => op (.libdevice f) [x]
  | .sigmoid x => op .sigmoid [x]
  | .abs x => op .abs [x]
  | .toTensor x => op .toTensor [x]
  | .cast x t none | .storeCast x t | .integerAs x t => return .op .cast [← expr x, ← dtype t]
  | .castMethod x t none => return .op .castMethod [← expr x, ← dtype t]
  | .launchIndex => return .value (.tensor .int32)
  | .arange a b => op .arange [a, b]
  | .full x (some t) => return .op .full [← expr x, ← dtype t]
  | .zerosLike x => op .zerosLike [x]
  | .moved _ x => op .moved [x]
  | .reduce k x none => op (.reduce k) [x]
  | .dot a b acc t => return .op .dot [← expr a, ← expr b, ← option acc, ← (t.map dtype).getD (return .value (.dtype .fp32))]
  | .load p m o _ Bool.false => return .op .load [← expr p, ← option m, ← option o]
  | .atomic o p x m => return .op (.atomic o) [← expr p, ← expr x, ← option m]
  | _ => throw s!"the data has no form for `{ErrorText.shown e.raw}`"
end

private partial def stmts (inLoop : Bool) (body : List (TSyntax `tritonStmt)) : ReadM (List KStmt) :=
  return (← body.mapM stmt).flatten
where
  leftOut (gone : Bool) (body : List KStmt) : List KStmt := if gone && !body.isEmpty then [.leftOut body] else body
  bound (e : Option Node) (usual : Int) : ReadM KExpr := match e with
    | none => return .value (.py (.int (.known usual)))
    | some e => expr reading e
  stmt (st : TSyntax `tritonStmt) : ReadM (List KStmt) := do
    let expr := expr reading
    match viewStmt st with
    | .error r => throw r.message
    | .ok v => match v with
      | .nothing => return []
      | .assign (.name n) e =>
          let e' ← expr e
          let x ← name n
          return [if isPythonIndexLiteral e.raw then .index x e' else .assign x e']
      | .assign (.tuple ns) e => do
          let e ← expr e
          let whole ← modifyGet fun s => (s.tuples, { s with tuples := s.tuples + 1 })
          return [.assignTuple (← name (.num `tuple whole)) (← ns.mapM name) e]
      | .assignConstexpr n e => do
          let e ← expr e
          return [.constexpr (← name n) e]
      | .update n o e => do
          let x ← name n
          return [.assign x (.op (.binary o) [.name x, ← expr e])]
      | .evaluate e => return [.eval (← expr e)]
      | .store p x m => return [.store (← expr p) (← expr x) (← option reading m)]
      | .branch arms otherwise => do
          let no ← stmts inLoop otherwise.toList
          arms.foldrM (init := no) fun (t, yes) no => do
            let arm (truth : Bool) (body : List KStmt) : List KStmt := leftOut (Visited.leavesArm reading.visited t truth) body
            return [.branch (← expr t) (arm Bool.true (← stmts inLoop yes.toList)) (arm Bool.false no)
              (repeatedTest? reading.repeated t)]
      | .while_ t body => return [.while_ (← expr t) (← stmts Bool.true body.toList)]
      | .for_ i a b c body => do
          let (a, b, c) := (← bound a 0, ← bound b 0, ← bound c 1)
          return [.forRange (← name i) a b c (← stmts Bool.true body.toList)]
      | .staticFor i a b c body => do
          let (a, b, c) := (← bound a 0, ← bound b 0, ← bound c 1)
          let j ← modifyGet fun s => (s.loops, { s with loops := s.loops + 1 })
          return [.staticFor (← name i) j a b c (leftOut (Visited.leavesBody reading.visited st.raw) (← stmts inLoop body.toList))]
      | .staticAssert e => return [.staticAssert (← expr e)]
      | .return_ [] => if inLoop then throw "a `return` in a loop" else return [.ret]
      | _ => throw s!"the data has no form for `{ErrorText.shown st.raw}`"

/-- The types that the call gives, before the first statement. -/
private def argumentTypes (body : List (TSyntax `tritonStmt)) : ReadM (List (Var × Start) × List (TSyntax `tritonStmt)) := do
  let mut found := []
  let mut rest := []
  let start (t : TypeRef) (isPointer : Bool) : ReadM Start := do
    let of (e : Elem) : Start := .value (if isPointer then .ptr e else .tensor e)
    -- What `storage_dtype` gives for a dtype is the dtype.
    let named (n : Name) : ReadM Start := do
      let some slot := reading.slots.lookup n | throw s!"the dtype `{n}`"
      match ← given slot with
      | .value (.dtype e) => return of e
      | .dtype p => if isPointer then return .ptr p else throw s!"an argument of the dtype `{n}`"
      | _ => throw s!"the dtype `{n}`"
    match t with
    | .elem e => return of e
    | .named n | .elementOf n => named n
    | _ => throw "the dtype of an argument"
  for st in body do
    match viewStmt st with
    | .ok (.pointers types) => for (n, t) in types do found := (← name n, ← start t Bool.true) :: found
    | .ok (.argument n t) => found := (← name n, ← start t Bool.false) :: found
    | _ => rest := st :: rest
  return (found, rest.reverse)

/-- `x = $(x (argument))`, which a pass writes in front of a kernel that assigns its parameter.
The name begins with what the call gives, so this is no statement of the kernel. -/
private def isParameter (st : TSyntax `tritonStmt) : Bool := match viewStmt st with
  | .ok (.assign (.name n) e) => match viewExpr e with
      | .ok (.lean t) => (idents t).any (·.eraseMacroScopes == VeriTile.Triton.DSL.SourceBinding.argumentName n)
      | _ => Bool.false
  | _ => Bool.false

private partial def targets (body : List KStmt) : List Var := body.flatMap fun
  | .assign x _ | .constexpr x _ | .index x _ => [x]
  | .assignTuple x xs _ => x :: xs
  | .branch _ a b _ => targets a ++ targets b
  | .while_ _ a | .leftOut a => targets a
  | .forRange x _ _ _ a | .staticFor x _ _ _ _ a => x :: targets a
  | _ => []

private partial def writeValue (value : Var → Option TTy) : KExpr → KExpr
  | .name x => ((value x).map KExpr.value).getD (.name x)
  | .value t => .value t
  | .op o args => .op o (args.map (writeValue value))
  | .boolOp isAnd args => .boolOp isAnd (args.map (writeValue value))
  | .conditional c a b => .conditional (writeValue value c) (writeValue value a) (writeValue value b)

private partial def writeValues (value : Var → Option TTy) (st : KStmt) : KStmt :=
  let expr := writeValue value
  let body (ss : List KStmt) := ss.map (writeValues value)
  match st with
  | .assign x e => .assign x (expr e)
  | .assignTuple whole xs e => .assignTuple whole xs (expr e)
  | .constexpr x e => .constexpr x (expr e)
  | .index x e => .index x (expr e)
  | .eval e => .eval (expr e)
  | .store p x m => .store (expr p) (expr x) (expr m)
  | .staticAssert e => .staticAssert (expr e)
  | .leftOut b => .leftOut (body b)
  | .branch t yes no repeated => .branch (expr t) (body yes) (body no) repeated
  | .while_ t b => .while_ (expr t) (body b)
  | .forRange x a b c s => .forRange x (expr a) (expr b) (expr c) (body s)
  | .staticFor x j a b c s => .staticFor x j (expr a) (expr b) (expr c) (body s)
  | .ret => .ret

/-- The kernel as data. -/
def kernel : ReadM Kernel := do
  let (types, body) ← argumentTypes reading (Walk.parameters reading.statements.toList)
  let body := body.filter (!isParameter ·)
  let start ← reading.slots.filterMapM fun (n, slot) => do
    let x ← name n
    if types.any (·.1 == x) then return none
    -- A name that cannot be read is a problem only where the kernel reads it.
    try return some (x, ← given slot) catch e =>
      modify fun s => { s with unreadable := (n, e) :: s.unreadable }
      return none
  let body ← stmts reading Bool.false body
  let s ← get
  let targets := targets body
  let assigned := targets.filterMap (s.names[·]?)
  if let some n := s.inNumbers.find? assigned.contains then
    throw s!"a number that Triton computes from `{ErrorText.nameText n}`, which the kernel assigns"
  -- A name that the kernel does not assign has its value in the place of each read.
  let (fixed, start) := (types.reverse ++ start).partition fun (x, s) => s matches .value _ && !targets.contains x
  let value (x : Var) : Option TTy := (fixed.lookup x).bind fun | .value t => some t | _ => none
  -- A call signature makes a new name for the dtype of a pointer in each try.
  let shown (n : Name) : String := if "veritile_storage_".isPrefixOf n.toString then "dtype" else n.toString
  return { names := s.names.toList.map shown, constants := s.constants.toList.map (·.2), start, body := body.map (writeValues value) }

/-! ## The constants -/

/-- The Lean values of the constants of a kernel, and those of its dtype parameters. -/
structure Values where
  constants : List (ConstantKind × Expr)
  dtypes : List Expr

def values (s : Numbers) : MetaM Values := do
  let value (n : Name) : MetaM Expr := do
    let some e := reading.constants.find? n | throwError "the constant `{n}` has no Lean value"
    instantiateMVars e
  return { constants := ← s.constants.toList.mapM fun (n, k) => return (k, ← value n), dtypes := ← s.dtypes.toList.mapM value }

/-- The type of the numbers. Only real constants need the real numbers, and the rational ones run. -/
def Values.numbers (values : Values) : Expr := mkConst (if values.constants.any (·.1 == .float) then ``Real else ``Rat)

/-- `Env.of [.int n, …] [d, …]`. -/
def Values.env (values : Values) : MetaM Expr := do
  let numbers := values.numbers
  let constants ← values.constants.mapM fun (k, e) => do
    let con (c : Name) (e : Expr) : Expr := mkApp2 (mkConst c) numbers e
    match k with
    | .natural | .integer =>
        let isNat := (← whnfR (← inferType e)).isConstOf ``Nat
        return con ``Const.int (← if isNat then mkAppOptM ``Nat.cast #[mkConst ``Int, none, e] else pure e)
    | .bool => return con ``Const.bool e
    | .float => return con ``Const.real e
    | .string => return con ``Const.string e
  return mkApp3 (mkConst ``Env.of) numbers (← mkListLit (mkApp (mkConst ``Const) numbers) constants) (← mkListLit (mkConst ``FloatDType) values.dtypes)

end VeriTile.Triton.DSL.Checked
