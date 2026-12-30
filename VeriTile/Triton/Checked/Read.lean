import VeriTile.Triton.Checked.Form
import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-
The data of a kernel, from the text that `triton` elaborates.

`typed_kernel foo (n : Nat) := triton { … }` defines `foo` as `def` does. It also gives
`foo.typed : Kernel`, the data, and `foo.consts n : Env ℝ`, the constants. If the DSL has no
term for the kernel, only `foo` is missing. Both come from the views and the constants that the
walk reads (`Walk.reader`), so there is no second reading of the text.
-/

open Lean Meta Elab Term Command

namespace VeriTile.Triton.DSL.Checked
open Types View Walk

/-! ## Data as terms -/

deriving instance ToExpr for ConstantKind
deriving instance ToExpr for BinaryOp
deriving instance ToExpr for CompareOp
deriving instance ToExpr for PyExpr
deriving instance ToExpr for PyValue
deriving instance ToExpr for FloatDType
deriving instance ToExpr for Width
deriving instance ToExpr for Elem
deriving instance ToExpr for MathFunction
deriving instance ToExpr for Reduction
deriving instance ToExpr for AtomicOp
deriving instance ToExpr for Op
deriving instance ToExpr for Condition
deriving instance ToExpr for StaticRange
deriving instance ToExpr for Form

private def floatBits : PyValue Float → PyExpr
  | .known x => .float x.toBits
  | .unknown e => e

private def numExpr : PyNum → Expr
  | .bool b => mkApp (mkConst ``PyNum.bool) (toExpr b)
  | .int n => mkApp (mkConst ``PyNum.int) (toExpr n)
  | .float x => mkApp (mkConst ``PyNum.float) (mkApp2 (mkConst ``PyValue.unknown) (mkConst ``Float) (toExpr (floatBits x)))

partial def typeExpr : TTy → Expr
  | .tensor e => mkApp (mkConst ``TTy.tensor) (toExpr e)
  | .ptr e => mkApp (mkConst ``TTy.ptr) (toExpr e)
  | .blockPtr e => mkApp (mkConst ``TTy.blockPtr) (toExpr e)
  | .descriptor e => mkApp (mkConst ``TTy.descriptor) (toExpr e)
  | .dtype e => mkApp (mkConst ``TTy.dtype) (toExpr e)
  | .py n => mkApp (mkConst ``TTy.py) (numExpr n)
  | .none => mkConst ``TTy.none
  | .string s => mkApp (mkConst ``TTy.string) (toExpr s)
  | .tuple ts => mkApp (mkConst ``TTy.tuple) (list (ts.map typeExpr))
where
  list (xs : List Expr) : Expr :=
    xs.foldr (fun x all => mkApp3 (mkConst ``List.cons [.zero]) (mkConst ``TTy) x all) (mkApp (mkConst ``List.nil [.zero]) (mkConst ``TTy))

private def listExpr (type : Name) (xs : List Expr) : Expr :=
  xs.foldr (fun x all => mkApp3 (mkConst ``List.cons [.zero]) (mkConst type) x all) (mkApp (mkConst ``List.nil [.zero]) (mkConst type))

partial def exprExpr : KExpr → Expr
  | .value t => mkApp (mkConst ``KExpr.value) (typeExpr t)
  | .name x => mkApp (mkConst ``KExpr.name) (toExpr x)
  | .op o args => mkApp2 (mkConst ``KExpr.op) (toExpr o) (listExpr ``KExpr (args.map exprExpr))
  | .boolOp b args => mkApp2 (mkConst ``KExpr.boolOp) (toExpr b) (listExpr ``KExpr (args.map exprExpr))
  | .conditional c a b => mkApp3 (mkConst ``KExpr.conditional) (exprExpr c) (exprExpr a) (exprExpr b)

partial def stmtExpr : KStmt → Expr
  | .assign x e => mkApp2 (mkConst ``KStmt.assign) (toExpr x) (exprExpr e)
  | .assignTuple w xs e => mkApp3 (mkConst ``KStmt.assignTuple) (toExpr w) (toExpr xs) (exprExpr e)
  | .constexpr x e => mkApp2 (mkConst ``KStmt.constexpr) (toExpr x) (exprExpr e)
  | .index x e => mkApp2 (mkConst ``KStmt.index) (toExpr x) (exprExpr e)
  | .eval e => mkApp (mkConst ``KStmt.eval) (exprExpr e)
  | .store p x m => mkApp3 (mkConst ``KStmt.store) (exprExpr p) (exprExpr x) (exprExpr m)
  | .staticAssert e => mkApp (mkConst ``KStmt.staticAssert) (exprExpr e)
  | .branch t yes no => mkApp3 (mkConst ``KStmt.branch) (exprExpr t) (body yes) (body no)
  | .while_ t b => mkApp2 (mkConst ``KStmt.while_) (exprExpr t) (body b)
  | .forRange x a b c s => mkApp5 (mkConst ``KStmt.forRange) (toExpr x) (exprExpr a) (exprExpr b) (exprExpr c) (body s)
  | .staticFor x j a b c s => mkApp6 (mkConst ``KStmt.staticFor) (toExpr x) (toExpr j) (exprExpr a) (exprExpr b) (exprExpr c) (body s)
  | .ret => mkConst ``KStmt.ret
where body (ss : List KStmt) : Expr := listExpr ``KStmt (ss.map stmtExpr)

private def kernelExpr (k : Kernel) : MetaM Expr := do
  let start ← k.start.mapM fun (x, s) => do
    let s := match s with 
      | .value t => mkApp (mkConst ``Start.value) (typeExpr t)
      | .dtype p => mkApp (mkConst ``Start.dtype) (toExpr p)
      | .ptr p => mkApp (mkConst ``Start.ptr) (toExpr p)
    mkAppM ``Prod.mk #[toExpr x, s]
  let pair ← mkAppM ``Prod #[mkConst ``Nat, mkConst ``Start]
  let start ← mkListLit pair start
  return mkApp4 (mkConst ``Kernel.mk) (toExpr k.names) (toExpr k.constants) start (listExpr ``KStmt (k.body.map stmtExpr))

/-! ## The text -/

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

/-- A divisor that is not a number of the text. Triton rejects the kernel if it is zero, which
the number that a pass computed no longer shows. -/
private partial def hasDivisor (stx : Syntax) : Bool :=
  let zero := match stx with
    | .node _ _ #[_, .atom _ op, b] => (op == "/" || op == "%") && b.isNatLit?.all (· == 0)
    | .node _ ``Lean.Parser.Term.app _ => Bool.true
    | _ => Bool.false
  zero || stx.getArgs.any hasDivisor

private partial def idents (stx : Syntax) : List Name :=
  if stx.isIdent then [stx.getId.eraseMacroScopes] else stx.getArgs.toList.flatMap idents

private def term (kind : ConstantKind) (stx : Syntax) (text : String) : ReadM KExpr := do
  -- The name of a constant has its value of this place: the kernel may assign it.
  if stx.isIdent then
    let n := stx.getId.eraseMacroScopes
    if (← get).names.contains n then return .name (← name n)
  else if hasDivisor stx then throw s!"the division in `{text}`, a number that Triton computes"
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

mutual
private partial def dtype : TypeRef → ReadM KExpr
  | .elem e => return .value (.dtype e)
  | .named n => return .name (← name n)
  | .ofName n => return .op .dtypeOf [.name (← name n)]
  | .elementOf n => return .op .elementOf [.name (← name n)]
  | .elementOfValue e => return .op .elementOf [← expr e]
  | .value e => expr e
  | _ => throw "this way to write a dtype"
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
  | .dtype t => dtype t
  | .name n => return .name (← name n)
  | .lean t => lean reading t
  | .pythonFloat Bool.false t => pythonFloat reading t
  | .pythonFloat Bool.true t => return .op .neg [← pythonFloat reading t]
  | .same e => expr e
  | .compileTime parts v => return .op .compileTime ((← parts.mapM needed).flatten ++ [← view v e])
  | .binary o a b => op (.binary o) [a, b]
  | .compare o a b => op (.compare o) [a, b]
  | .sameDType n equal t => return .op (.compare (if equal then .eq else .ne)) [.name (← name n), ← dtype t]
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
          arms.foldrM (init := no) fun (t, yes) no => return [.branch (← expr t) (← stmts inLoop yes.toList) no]
      | .while_ t body => return [.while_ (← expr t) (← stmts Bool.true body.toList)]
      | .for_ i a b c body => do
          let (a, b, c) := (← bound a 0, ← bound b 0, ← bound c 1)
          return [.forRange (← name i) a b c (← stmts Bool.true body.toList)]
      | .staticFor i a b c body => do
          let (a, b, c) := (← bound a 0, ← bound b 0, ← bound c 1)
          let j ← modifyGet fun s => (s.loops, { s with loops := s.loops + 1 })
          return [.staticFor (← name i) j a b c (← stmts inLoop body.toList)]
      | .staticAssert e => return [.staticAssert (← expr e)]
      | .return_ [] => if inLoop then throw "a `return` in a loop" else return [.ret]
      | _ => throw s!"the data has no form for `{ErrorText.shown st.raw}`"

/-- The types that the call gives, before the first statement. -/
private def argumentTypes (body : List (TSyntax `tritonStmt)) : ReadM (List (Var × Start) × List (TSyntax `tritonStmt)) := do
  let mut found := []
  let mut rest := []
  let start (t : TypeRef) (f : Elem → TTy) : ReadM Start := do match t with
    | .elem e => return .value (f e)
    | .named n => match (reading.slots.lookup n).map given with
        | some s => match ← s with
            | .dtype p => return .ptr p
            | .value (.dtype e) => return .value (f e)
            | _ => throw "this way to write a dtype"
        | none => throw s!"the dtype `{n}`"
    | _ => throw "this way to write a dtype"
  for st in body do
    match viewStmt st with
    | .ok (.pointers types) => for (n, t) in types do found := (← name n, ← start t .ptr) :: found
    | .ok (.argument n t) => found := (← name n, ← start t .tensor) :: found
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
  | .branch _ a b => targets a ++ targets b
  | .while_ _ a => targets a
  | .forRange x _ _ _ a | .staticFor x _ _ _ _ a => x :: targets a
  | _ => []

private def kernel : ReadM Kernel := do
  let (types, body) ← argumentTypes reading reading.statements.toList
  let body := body.filter (!isParameter ·)
  let start ← reading.slots.filterMapM fun (n, slot) => do
    let x ← name n
    if types.any (·.1 == x) then return none
    -- A name that cannot be read is a problem only where the kernel reads it.
    try return some (x, ← given slot) catch _ => return none
  let body ← stmts reading Bool.false body
  let s ← get
  let assigned := (targets body).filterMap (s.names[·]?)
  if let some n := s.inNumbers.find? assigned.contains then
    throw s!"a number that Triton computes from `{ErrorText.nameText n}`, which the kernel assigns"
  return { names := s.names.toList.map toString, constants := s.constants.toList.map (·.2), start := types.reverse ++ start, body }

/-! ## The command -/

structure Data where
  kernel : Expr
  constants : Expr

/-- `Env.of [.int n, …] [d, …]`, over the variables of the definition. -/
private def constantsExpr (s : Numbers) : TermElabM Expr := do
  let real := Lean.mkConst ``Real
  let constants ← s.constants.toList.mapM fun (n, k) => do
    let some e := reading.constants.find? n | throwError "the constant `{n}` has no Lean value"
    let con (c : Name) (e : Expr) : Expr := mkApp2 (mkConst c) real e
    match k with
    | .natural => return con ``Const.int (← mkAppOptM ``Nat.cast #[mkConst ``Int, none, e])
    | .integer => return con ``Const.int (← if (← whnfR (← inferType e)).isConstOf ``Nat then mkAppOptM ``Nat.cast #[mkConst ``Int, none, e] else pure e)
    | .bool => return con ``Const.bool e
    | .float => return con ``Const.real e
    | .string => return con ``Const.string e
  let dtypes ← s.dtypes.toList.mapM fun n => do
    let some e := reading.constants.find? n | throwError "the dtype `{n}` has no Lean value"
    return e
  let env := mkApp3 (mkConst ``Env.of) real (← mkListLit (mkApp (mkConst ``Const) real) constants) (← mkListLit (mkConst ``FloatDType) dtypes)
  let parameters := (← getLCtx).decls.toList.filterMap fun
    | some d => if d.isAuxDecl || d.isImplementationDetail || d.isLet then none else some d.toExpr
    | none => none
  instantiateMVars (← mkLambdaFVars parameters.toArray (← zetaReduce env))

private def read (found : IO.Ref (Option (Except String Data))) (reading : Reading) : TermElabM Unit := do
  match (kernel reading).run {} with
  | .error e => found.set (some (.error e))
  | .ok (k, s) => found.set (some (.ok { kernel := ← kernelExpr k, constants := ← constantsExpr reading s }))

syntax (name := typedKernel) (docComment)? "typed_kernel " ident bracketedBinder* " := " term : command

@[command_elab typedKernel] def elabTypedKernel : CommandElab
  | `($[$doc:docComment]? typed_kernel $id:ident $bs:bracketedBinder* := $body) => do
      let found ← IO.mkRef none
      let before := (← get).messages
      modify ({ · with messages := {} })
      Walk.reader.set (some (read found))
      try
        withScope (fun s => { s with opts := Elab.async.set s.opts Bool.false }) do
          elabCommand (← `($[$doc:docComment]? def $id $bs* : ComputeKernel := $body))
      finally Walk.reader.set none
      let messages := (← get).messages
      let errors := messages.toList.filter (·.severity == .error)
      match ← found.get with
      | none => modify ({ · with messages := before ++ messages }); throwErrorAt id "no kernel was read"
      | some (.error e) => modify ({ · with messages := before ++ messages }); throwErrorAt id "no data: {e}"
      | some (.ok data) =>
          modify ({ · with messages := before ++ if errors.isEmpty then messages else {} })
          unless errors.isEmpty do
            logInfoAt id m!"`{id.getId}` has data only. The DSL has no term for it: {MessageData.joinSep (errors.map (·.data)) "; "}"
          let base := (← getCurrNamespace) ++ id.getId
          liftTermElabM do
            for (part, value) in [(`typed, data.kernel), (`consts, data.constants)] do
              let type ← inferType value
              let decl := { name := base ++ part, levelParams := [], type, value, hints := .abbrev, safety := .safe }
              if part == `typed then addAndCompile (.defnDecl decl) else addDecl (.defnDecl decl)
              enableRealizationsForConst (base ++ part)
  | _ => throwUnsupportedSyntax

/-! ## The formula of a kernel -/

private unsafe def residueUnsafe (k : Expr) : TermElabM (Option Form) :=
  evalExpr (Option Form) (mkApp (mkConst ``Option [.zero]) (mkConst ``Form)) (mkApp (mkConst ``residue) k)
@[implemented_by residueUnsafe] private opaque residueOf (k : Expr) : TermElabM (Option Form)

/-- The formula of `residue k`, as a term without `k`. -/
elab "residue% " k:term : term => do
  let k ← instantiateMVars (← elabTermEnsuringType k (mkConst ``Kernel))
  let some φ ← residueOf k | throwError "the loops of the kernel do not come to rest"
  return toExpr φ

end VeriTile.Triton.DSL.Checked
