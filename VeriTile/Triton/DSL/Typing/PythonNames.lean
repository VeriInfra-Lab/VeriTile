import VeriTile.Triton.DSL.Typing.Required
import VeriTile.Triton.DSL.SourceBinding

/-
The index names of a kernel in which a loop reuses the index name of a loop around it.

For Triton such a name is one Python variable: `tl.static_range` gives it a number in each iteration,
an inner loop leaves its last number in it, and a loop without iterations leaves it alone. So the kernel
that is lowered has a register `__py_h` for the number of `h`, which each of these loops writes, and the
execution says what it holds. No last index is computed here. What is assigned to `h` is a tensor in
the register `h`. After an `if`, a `while` or a `range` loop at run time Triton gives a number from
before back, so the register is saved and written back.

This file finds out which of the two a name may be at each place (`Held`). Where it may be both, `__kind_h`
says which one it is, and the statement that reads it is written once for each. What a name may
hold must have every case: where a rule is not sure, it adds one or rejects the kernel.

The mark `tl.__python_indices` says which kernels come here (`SourceBinding.markReusedIndices`). In all
others `Typing/LastIndex.lean` writes the number in the place of the read.
-/

open Lean

namespace VeriTile.Triton.DSL.Walk
open Types View

namespace PythonNames

/-- What a name may be at a place, for some constants and in some iteration. -/
structure Kind where
  /-- It has no value. -/
  missing : Bool := Bool.false
  /-- A Python integer, in the register `__py_h`. -/
  python : Bool := Bool.false
  /-- In the register `h`. -/
  tensor : Bool := Bool.false
  /-- The index of a `range` loop that has ended: a tensor that Triton leaves undefined. -/
  ended : Bool := Bool.false
  deriving BEq, Inhabited

def Kind.join (a b : Kind) : Kind := ⟨a.missing || b.missing, a.python || b.python, a.tensor || b.tensor, a.ended || b.ended⟩
def Kind.count (a : Kind) : Nat := [a.missing, a.python, a.tensor, a.ended].count Bool.true

private def isMissing : Kind := { missing := Bool.true }
private def isPython : Kind := { python := Bool.true }
private def isTensor : Kind := { tensor := Bool.true }

structure Held where
  kind : Kind := isMissing
  /-- The number, if it is one number wherever the name is a Python integer. -/
  const : Option Int := none
  /-- Whether the arm or the loop body around the place has assigned the name: on every way, on none, or not known.
  This is `local_defs` of Triton, in which the index of `tl.static_range` is not. -/
  written : Option Bool := some Bool.false
  /-- Whether the last tensor that the arm or the body has assigned may be the index of a `range` loop that has
  ended. A later loop over the name does not change this. -/
  lost : Bool := Bool.false
  deriving BEq, Inhabited

def Held.join (a b : Held) : Held :=
  { kind := a.kind.join b.kind
    const := if !a.kind.python then b.const else if !b.kind.python || a.const == b.const then a.const else none
    written := if a.written == b.written then a.written else none
    lost := a.lost || b.lost }

abbrev Stmts := Array (TSyntax `tritonStmt)

structure Config where
  context : Context
  tracked : List Name
  /-- Those whose number may be negative. The others have a register of natural numbers. -/
  signed : List Name
  /-- Constexprs of the kernel. The tensor that such a name becomes has a register with another name. -/
  constants : List Name
  /-- The names of which a read needs to know what they are when the kernel runs. -/
  flags : List Name
  /-- Whether a variable may hold None. -/
  hasNone : Bool

structure State where
  held : NameMap Held := {}
  /-- What Triton knows of the other names. -/
  known : TypeState := {}
  next : Nat := 0
  /-- The names that `Config.flags` must have. -/
  split : List Name := []
  /-- What the names may hold is complete. Before the body of a loop has been visited often enough it is not. -/
  final : Bool := Bool.false
  visits : Nat := 0

abbrev Pass := ReaderT Config (StateT State MacroM)

private def reject {α} (name : Name) (place : Syntax) (why : String) : Pass α :=
  Macro.throwErrorAt place s!"`{name}` is the index of a loop inside another loop with the same index name, and {why}; \
    use another name for one of the indices"

private def largestCopies : Nat := 32
private def largestVisits : Nat := 20000

private def held (name : Name) : Pass Held := return ((← get).held.find? name).getD {}
private def setHeld (name : Name) (h : Held) : Pass Unit := modify fun s => { s with held := s.held.insert name h }
private def isTracked (name : Name) : Pass Bool := return (← read).tracked.contains name

private def joined (tracked : List Name) (a b : NameMap Held) : NameMap Held :=
  tracked.foldl (init := a) fun all name => all.insert name (((a.find? name).getD {}).join ((b.find? name).getD {}))

private def joinWith (other : NameMap Held) : Pass Unit := do
  let tracked := (← read).tracked
  modify fun s => { s with held := joined tracked s.held other }

/-- An arm or a loop body begins. -/
private def enter : Pass Unit :=
  modify fun s => { s with held := s.held.foldl (fun all name h => all.insert name { h with written := some Bool.false, lost := Bool.false }) {} }

/-! ## Registers -/

private def numberRegister (name : Name) : Name := .mkSimple ("__py_" ++ name.toString)
private def kindRegister (name : Name) : Name := .mkSimple ("__kind_" ++ name.toString)
private def tensorRegister (c : Config) (name : Name) : Name :=
  if c.constants.contains name then .mkSimple ("__tensor_" ++ name.toString) else name

private def fresh : Pass Name := do
  let n := (← get).next
  modify ({ · with next := n + 1 })
  return .mkSimple s!"__python_{n}"

private def nameSyntax (name : Name) : Pass Node := let i := mkIdent name; `(tritonExpr| $i:ident)

private def setNumber (register : Name) (value : Node) (signed : Bool := Bool.false) : Pass (TSyntax `tritonStmt) :=
  let i := mkIdent register
  if signed then `(tritonStmt| tl.__python_signed $i:ident = $value) else `(tritonStmt| tl.__python $i:ident = $value)

private def missingKind : Nat := 0
private def pythonKind : Nat := 1
private def tensorKind : Nat := 2
private def endedKind : Nat := 3

private def setKind (name : Name) (kind : Nat) : Pass Stmts := do
  unless (← read).flags.contains name do return #[]
  let n := Syntax.mkNumLit (toString kind)
  return #[← setNumber (kindRegister name) (← `(tritonExpr| $n:num))]

/-- The name is assigned. -/
private def assign (name : Name) : Pass Stmts := do
  setHeld name { kind := isTensor, written := some Bool.true }
  setKind name tensorKind

/-- The name may be the index of a `range` loop that has ended, for which Triton has no defined value. -/
private def lose (name : Name) (written : Option Bool) : Pass Stmts := do
  setHeld name { kind := { ended := Bool.true }, written, lost := Bool.true }
  setKind name endedKind

/-- The registers of the names at a run-time `if` or loop, saved, and the statements that write them back. `numbers` are
the names that a `tl.static_range` loop inside gives a number. -/
private def saving (names numbers : List Name) : Pass (Stmts × Stmts) := do
  let c ← read
  let mut (save, back) : Stmts × Stmts := (#[], #[])
  let copy (register : Name) (signed : Bool) : Pass (TSyntax `tritonStmt × TSyntax `tritonStmt) := do
    let t ← fresh
    return (← setNumber t (← nameSyntax register) signed, ← setNumber register (← nameSyntax t) signed)
  for name in names do
    if numbers.contains name && (← held name).kind.python then
      let (s, b) ← copy (numberRegister name) (c.signed.contains name)
      save := save.push s; back := back.push b
    if c.flags.contains name then
      let (s, b) ← copy (kindRegister name) Bool.false
      save := save.push s; back := back.push b
  return (save, back)

/-! ## The names that a statement gives a value -/

private def isBlock (st : Syntax) (i : Nat) : Bool := i > 0 && st[i - 1].isAtom && st[i - 1].getAtomVal.trimAscii.toString == "{"

/-- The statement is a part of the condition that `requiring` writes in front of the kernel. -/
private def isCondition : StmtView → Bool
  | .staticFor index .. => index.eraseMacroScopes.toString.startsWith "__required_index_"
  | _ => Bool.false

/-- The names that are the index of a loop. -/
private partial def loopIndices (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) := body.toList.flatMap loopIndices
  match viewStmt st with
  | .ok (.for_ index _ _ _ body) => index :: all body
  | .ok view => match view with
      | .staticFor index _ _ _ body => if isCondition view then [] else index :: all body
      | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
      | .while_ _ body => all body
      | .assign (.name name) value => if isPythonIndexLiteral value.raw then [name] else []
      | _ => []
  | .error _ => []

/-- The names that the statement gives a value outside its blocks, and whether it is a number of a
`tl.static_range` loop. -/
private def assigned : StmtView → List (Name × Bool)
  | .assign (.name n) value => [(n, isPythonIndexLiteral value.raw)]
  | .assign (.tuple names) _ => names.map (·, Bool.false)
  | .assignConstexpr n _ | .update n .. | .argument n _ | .for_ n .. => [(n, Bool.false)]
  | .staticFor n .. => [(n, Bool.true)]
  | .pointers names => names.map (·.1, Bool.false)
  | .compileTime _ view => assigned view
  | _ => []

/-- The same with the blocks. -/
private partial def bindings (st : TSyntax `tritonStmt) : List (Name × Bool) :=
  let all (body : Body) := body.toList.flatMap bindings
  match viewStmt st with
  | .error _ => []
  | .ok view => if isCondition view then [] else assigned view ++ match view with
      | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
      | .while_ _ body | .for_ _ _ _ _ body | .staticFor _ _ _ _ body => all body
      | _ => []

/-- How many parts of the statement stand before what it reads, and whether it is an update such as `h += 1`. -/
private def targets (st : Syntax) : Nat × Bool :=
  match SourceBinding.assignment? st.getArgs with
  | some (equal, operator) => (equal, operator != "")
  | none =>
      let isLoop := (SourceBinding.loopIndex? st).isSome || (viewStmt ⟨st⟩) matches .ok (.staticFor ..)
      (if isLoop then 2 else 0, Bool.false)

/-! ## Reads -/

/-- The parts of the statement that read names. -/
private def readParts (st : Syntax) : List Syntax :=
  let (skip, isUpdate) := targets st
  st.getArgs.toList.zipIdx.filterMap fun (arg, i) => if i < skip && !isUpdate || isBlock st i then none else some arg

/-- Whether `args[i]` is a keyword or a term of Lean, in which a name is that of a constant. -/
private def isNoRead (args : Array Syntax) (i : Nat) : Bool := Constants.isLabel args i || isLeanTerm args i

private partial def mentions (name : Name) : Syntax → Bool
  | .ident _ _ x _ => x.eraseMacroScopes == name
  | .node _ _ args => args.zipIdx.any fun (arg, i) => !isLeanTerm args i && mentions name arg
  | _ => Bool.false

private partial def readsName : Syntax → Bool
  | .ident .. => Bool.true
  | .node _ _ args => args.zipIdx.any fun (arg, i) => !isLeanTerm args i && readsName arg
  | _ => Bool.false

/-- A name in `part` that is not one thing here. -/
private partial def mixed? (part : Syntax) : Pass (Option Name) := do
  match part with
  | .ident _ _ x _ =>
      let x := x.eraseMacroScopes.getRoot
      let kind := (← held x).kind
      return if (← isTracked x) && kind != isPython && kind != isTensor then some x else none
  | .node _ _ args => args.zipIdx.toList.findSomeM? fun (arg, i) => do
      if isNoRead args i then return none
      mixed? arg
  | _ => return none

/-- `part` with the register of each name in the place of its reads. -/
private partial def substituted (part : Syntax) : Pass Syntax := do
  if let `(tritonExpr| $x:ident) := (⟨part⟩ : Node) then
    let x := x.getId.eraseMacroScopes
    if ← isTracked x then
      let h ← held x
      if h.kind == isPython then
        if let some n := h.const then return (← integerSyntax n).raw
        return (← nameSyntax (numberRegister x)).raw
      if h.kind == isTensor then
        let register := tensorRegister (← read) x
        if register == x then return part
        return (← nameSyntax register).raw
      if (← get).final then reject x part "it has no value here"
      return part
  match part with
  | .ident _ _ x _ =>
      -- A name with a member, or a constant that the DSL needs when it reads the kernel, such as a length.
      let root := x.eraseMacroScopes.getRoot
      unless ← isTracked root do return part
      let h ← held root
      if h.kind == isTensor then return (mkIdentFrom part (x.eraseMacroScopes.replacePrefix root (tensorRegister (← read) root))).raw
      if let (Bool.true, some n) := (x.eraseMacroScopes.isAtomic && h.kind == isPython, h.const) then
        if n ≥ 0 then return (Syntax.mkNumLit (toString n)).raw
      reject root part "the DSL needs its number here when it reads the kernel, which is not one number for all constants and iterations"
  | .node info kind args => return .node info kind (← args.mapIdxM fun i arg => if isNoRead args i then pure arg else substituted arg)
  | _ => return part

/-- The same, with the arithmetic of the numbers done as the reader does it for those of the text. -/
private def registers (part : Syntax) : Pass Syntax := do
  let new ← substituted part
  if new == part then return part else foldPythonLiterals new

/-- `part` with the tensor registers for the names. -/
private def target (c : Config) (part : Syntax) : Syntax := Id.run <| part.replaceM fun n => pure <|
  if n.isIdent && c.constants.contains n.getId.eraseMacroScopes && c.tracked.contains n.getId.eraseMacroScopes then
    some (mkIdentFrom n (tensorRegister c n.getId.eraseMacroScopes)).raw else none

/-- The statement with `registers` outside its blocks, and the tensor registers as its targets. -/
private def outside (st : Syntax) : Pass Syntax := do
  let c ← read
  return st.setArgs (← st.getArgs.mapIdxM fun i arg =>
    if i < (targets st).1 then pure (target c arg) else if isBlock st i then pure arg else registers arg)

private def withBody (st : Syntax) (body : Stmts) : TSyntax `tritonStmt :=
  ⟨st.setArgs (st.getArgs.mapIdx fun i arg => if isBlock st i then arg.setArgs (body.map (·.raw)) else arg)⟩

/-- `e` with a copy of each register of a number or a kind, and the statements that make the copies. The lowering
takes two conditions with one text for one condition, and these registers change. -/
private partial def copied (e : Syntax) : Pass (Stmts × Syntax) := do
  match e with
  | .ident _ _ x _ =>
      let c ← read
      let some name := c.tracked.find? fun name => numberRegister name == x || kindRegister name == x | return (#[], e)
      let t ← fresh
      return (#[← setNumber t (← nameSyntax x) (numberRegister name == x && c.signed.contains name)], mkIdentFrom e t)
  | .node info kind args =>
      let mut (first, new) : Stmts × Array Syntax := (#[], #[])
      for arg in args do
        let (more, arg) ← copied arg
        first := first ++ more; new := new.push arg
      return (first, .node info kind new)
  | _ => return (#[], e)

/-! ## What Triton knows of an expression -/

/-- What a variable that is no index may be. -/
private def otherTypes : Pass (List TTy) := return if (← read).hasNone then [.tensor .int32, .none] else [.tensor .int32]

/-- The type of the expression, if a name that is no index and no constexpr has the type `other`. -/
private def typeWith (other : TTy) (e : Node) : Pass (Result Typed) := do
  let c ← read
  let s ← get
  let slot (type : TTy) : Family Slot := .one (.held { type })
  let names := s.known.names.foldl (init := ({} : NameMap (Family Slot))) fun all name x =>
    all.insert name (if x.only? matches some (.held { type := .none, .. } _) then slot other else x)
  let names := c.tracked.foldl (init := names) fun names name =>
    let h := (s.held.find? name).getD {}
    names.insert name <| slot <| if h.kind.tensor || h.kind.ended then .tensor .int32 else
      .py (.int (match h.const with | some n => .known n | none => .unknown (.name (numberRegister name) .integer)))
  return typeExpr c.context { s.known with names } [] e

/-- Whether Triton knows the condition when it compiles the kernel: for all constants, for none, or not known here. -/
private def isKnown (test : Node) : Pass (Option Bool) := do
  let answers ← (← otherTypes).mapM fun other => return (← typeWith other test).map fun
    | .ok x => (pythonTruth x.type).isSome
    | .error _ => Bool.false
  return if answers.all (·.all id) then some Bool.true else if answers.any (·.any id) then none else some Bool.false

/-- The answer of a condition that Triton knows, if it is one for all constants. -/
private def truth? (test : Node) : Pass (Option Bool) := do
  let answers ← (← otherTypes).mapM fun other => return ((← typeWith other test).map fun
    | .ok x => (match pythonTruth x.type with | some (.known b) => some b | _ => none)
    | .error _ => none).only?.join
  return match answers with
    | first :: rest => if rest.all (· == first) then first else none
    | [] => none

/-- The one number that a bound of a loop is. -/
private def number? (e : Option Node) (usual : Int) : Pass (Option Int) := do
  let some e := e | return some usual
  let some (.ok { type := .py n, .. }) := (← typeWith (.tensor .int32) e).only? | return none
  let some (.known n) := n.toInt? | return none
  return some n

/-- When a read in `e` finds no value, in the order in which Python comes to the reads. -/
private partial def undefined (e : Syntax) : Pass (Option Node) := do
  let either (a b : Option Node) : Pass (Option Node) := match a, b with
    | some a, some b => some <$> `(tritonExpr| ($a or $b))
    | a, b => pure (a <|> b)
  let under (test : Node) (truth : Bool) (b : Option Node) : Pass (Option Node) := do
    let some b := b | return none
    -- After a tensor Triton visits the other operand too.
    if (← isKnown test) == some Bool.false then return some b
    if truth then `(tritonExpr| ($test and $b)) else `(tritonExpr| (not ($test) and $b))
  match (⟨e⟩ : Node) with
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => either (← undefined a) (← under a Bool.true (← undefined b))
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => either (← undefined a) (← under a Bool.false (← undefined b))
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      either (← undefined c) (← either (← under c Bool.true (← undefined a)) (← under c Bool.false (← undefined b)))
  | _ =>
      if let .ident _ _ x _ := e then
        let name := x.eraseMacroScopes.getRoot
        let kind := (← held name).kind
        unless (← isTracked name) && (kind.missing || kind.ended) do return none
        let register ← nameSyntax (kindRegister name)
        let is (kind : Nat) : Pass Node := let n := Syntax.mkNumLit (toString kind); `(tritonExpr| $register == $n:num)
        if kind.missing && kind.ended then
          let (missing, ended) := (← is missingKind, ← is endedKind)
          return ← `(tritonExpr| ($missing or $ended))
        return ← is (if kind.missing then missingKind else endedKind)
      let args := e.getArgs
      args.zipIdx.foldlM (init := none) fun all (arg, i) => do if isNoRead args i then pure all else either all (← undefined arg)

private def binary (op : BinaryOp) (a b : Node) (place : Syntax) : Pass Node := match op with
  | .add => `(tritonExpr| $a + ($b)) | .sub => `(tritonExpr| $a - ($b)) | .mul => `(tritonExpr| $a * ($b))
  | .truediv => `(tritonExpr| $a / ($b)) | .floordiv => `(tritonExpr| $a // ($b)) | .mod => `(tritonExpr| $a % ($b))
  | .and => `(tritonExpr| $a & ($b)) | .or => `(tritonExpr| $a | ($b)) | .xor => `(tritonExpr| $a ^ ($b))
  | .shl => `(tritonExpr| $a << ($b)) | .shr => `(tritonExpr| $a >> ($b))
  | .pow => Macro.throwErrorAt place "Triton has no `**=`"

/-! ## The pass -/

mutual
private partial def block (statements : List (TSyntax `tritonStmt)) : Pass Stmts :=
  return (← statements.toArray.mapM (one 1)).flatten

/-- The statement. It may be written once for each thing that a name may be. `copies` bounds how often. -/
private partial def one (copies : Nat) (st : TSyntax `tritonStmt) : Pass Stmts := withRef st do
  modify fun s => { s with visits := s.visits + 1 }
  if (← get).visits > largestVisits then
    Macro.throwErrorAt st "this kernel reuses index names in so many loops around each other that the DSL does not follow them; \
      use other names for the indices"
  let view := viewStmt st
  -- The condition of the kernel is about its constants (`Typing/Required.lean`).
  if let .ok own := view then if isCondition own then return #[st]
  -- Triton comes to the test of an `elif` only if the ones before do not hold.
  if let .ok (.branch (arm :: next :: rest) otherwise) := view then
    let (test, body) := arm
    let last ← oneIf (next :: rest) otherwise
    return ← one copies (← `(tritonStmt| if $test:tritonExpr { $body* } else { $last }))
  if let some name ← (readParts st).findSomeM? mixed? then return ← perKind copies name st
  let c ← read
  match view with
  | .error _ => return #[⟨← outside st⟩]
  | .ok .nothing => return #[st]
  | .ok (.argument name _) => return #[⟨target c st⟩] ++ (← if c.tracked.contains name then assign name else pure #[])
  | .ok (.staticFor index start stop step body) => staticLoop st index start stop step body
  | .ok (.branch ((test, body) :: _) otherwise) => branch test body otherwise
  | .ok (.while_ ..) | .ok (.for_ ..) => runtimeLoop st
  | .ok view =>
      let own := (assigned view).filter fun (name, _) => c.tracked.contains name
      match view, own with
      | .assign (.name name) value, [(_, Bool.true)] =>
          setHeld name { ← held name with kind := isPython, const := literalInteger? value }
          return #[← setNumber (numberRegister name) value (c.signed.contains name)] ++ (← setKind name pythonKind)
      | .assignConstexpr name _, [_] => reject name st "this annotation makes it a constexpr"
      | .update name op value, [_] =>
          if (← held name).kind == isPython then
            let value ← binary op (← nameSyntax name) value st
            let i := mkIdent (tensorRegister c name)
            let value : Node := ⟨← registers value⟩
            let new ← `(tritonStmt| $i:ident = $value:tritonExpr)
            return #[new] ++ (← assign name)
      | _, _ => pure ()
      let new ← outside st
      let isChoice := (new.find? fun n => n.isAtom && ["if", "and", "or", "not"].contains n.getAtomVal.trimAscii.toString).isSome
      let (first, new) ← if isChoice then copied new else pure (#[], new)
      let mut out := first.push ⟨new⟩
      for (name, _) in own do out := out ++ (← assign name)
      if let .assignConstexpr name value := view then
        let type ← typeWith (.tensor .int32) value
        modify fun s => { s with known := { s.known with names := s.known.names.insert name (type.map fun
          | .ok x => .held { type := x.type, constexpr := Bool.true }
          | .error _ => .unbound) } }
      return out

/-- The statement for each thing that `name` may be. -/
private partial def perKind (copies : Nat) (name : Name) (st : TSyntax `tritonStmt) : Pass Stmts := do
  if copies > largestCopies then
    reject name st "it may be a Python integer, a tensor or nothing here, for so many names that the DSL does not write each case down"
  let needsKind (name : Name) : Pass Unit := modify fun s => { s with split := name :: s.split.filter (· != name) }
  let c ← read
  let h ← held name
  unless h.kind.missing || h.kind.ended do
    needsKind name
    let t ← fresh
    let first ← setNumber t (← nameSyntax (kindRegister name))
    let before := (← get).held
    setHeld name { h with kind := isPython }
    let yes ← one (2 * copies) st
    let afterYes := (← get).held
    modify ({ · with held := before })
    setHeld name { h with kind := isTensor }
    let no ← one (2 * copies) st
    joinWith afterYes
    let i := mkIdent t
    return #[first, ← `(tritonStmt| if $i:ident == 1 { $yes* } else { $no* })]
  if h.kind.count ≤ 1 && (← get).final then
    reject name st (if h.kind.ended then "it was the index of a `range` loop that has ended; Triton leaves it undefined after the loop"
      else "it has no value here")
  let mut whole : Option Node := none
  for part in readParts st do
    whole ← match whole, ← undefined part with
      | some a, some b => some <$> `(tritonExpr| ($a or $b))
      | a, b => pure (a <|> b)
  let some test := whole | reject name st "the DSL cannot tell whether it has a value here"
  let before := (← get).held
  let read := c.tracked.filter fun name => (readParts st).any (mentionsRoot name)
  for name in read do
    let h ← held name
    unless h.kind.missing || h.kind.ended do continue
    needsKind name
    let left := { h.kind with missing := Bool.false, ended := Bool.false }
    setHeld name { h with kind := if left.count == 0 then isPython else left }
  if let some other ← mixed? test then
    reject other st "it may be a Python integer or a tensor in a condition that decides whether another index has a value"
  let (first, test) ← copied (← registers test)
  let test : Node := ⟨test⟩
  let guard ← `(tritonStmt| if $test:tritonExpr { tl.__required(0) })
  let new ← one (2 * copies) st
  -- A name that the statement gives no value is as before.
  let given := (bindings st).map (·.1)
  for name in read do
    unless given.contains name do if let some h := before.find? name then setHeld name h
  return first ++ #[guard] ++ new
where
  mentionsRoot (name : Name) : Syntax → Bool
    | .ident _ _ x _ => x.eraseMacroScopes.getRoot == name
    | .node _ _ args => args.zipIdx.any fun (arg, i) => !isLeanTerm args i && mentionsRoot name arg
    | _ => Bool.false

private partial def staticLoop (st : TSyntax `tritonStmt) (index : Name) (start stop step : Option Node) (body : Body) : Pass Stmts := do
  let c ← read
  let bounds := start.toList ++ stop.toList ++ step.toList
  let isSigned := c.signed.contains index
  let counter ← fresh
  let i := mkIdent counter
  for name in c.tracked do
    if (← held name).kind == isTensor && bounds.any (mentions name ·.raw) then
      reject name st "a count of `tl.static_range` reads it where it is a tensor; Triton rejects the kernel for all constants for which this is so"
  let ranges := (← number? start 0, ← number? stop 0, ← number? step 1)
  -- A range that reads such a name is computed when the kernel runs. `RangeForms.rewrite` has left each of them as it was.
  let first ← fresh
  let (setStart, loop, value) ← if !bounds.any (readsName ·.raw) then do
      let new ← outside st
      pure (#[], new.setArg 1 (mkIdentFrom new[1] counter), ← nameSyntax counter)
    else do
      let some step := (match step with | none => some 1 | some e => literalInteger? e)
        | reject index st "the step of its loop is no written number"
      if step == 0 then Macro.throwErrorAt st "tl.static_range: the step must not be zero (Python rejects range() with a zero step)"
      let zero ← `(tritonExpr| 0)
      let (start, stop) : Node × Node := (⟨← registers (start.getD zero)⟩, ⟨← registers (stop.getD zero)⟩)
      -- The body may change the start, and the counter goes up from 0.
      let size := Syntax.mkNumLit (toString step.natAbs)
      let s := mkIdent first
      let length ← if step < 0 then `(tritonExpr| ($s:ident - ($stop))) else `(tritonExpr| ($stop - $s:ident))
      let new ← `(tritonStmt| tl.__python_range $i:ident in ($length, $size) { $body* })
      pure (#[← setNumber first start isSigned], new.raw, ← if step < 0 then `(tritonExpr| $s:ident - $i:ident) else `(tritonExpr| $s:ident + $i:ident))
  let before := (← get).held
  let run (entry : NameMap Held) (const : Option Int) : Pass Stmts := do
    modify ({ · with held := entry })
    setHeld index { (entry.find? index).getD {} with kind := isPython, const }
    return #[← setNumber (numberRegister index) value isSigned] ++ (← setKind index pythonKind) ++ (← block body.toList)
  let final := (← get).final
  -- The number of iterations and the last index, if they are one for all constants.
  let range := match ranges with
    | (some a, some b, some d) => if d == 0 then none else some (RangeForms.literalCount a b d, a + d * ((RangeForms.literalCount a b d : Int) - 1))
    | _ => none
  if range.any (·.1 == 0) then return #[]
  if let some (1, last) := range then return setStart.push (withBody loop (← run before (some last)))
  -- What the names may hold at the start of an iteration.
  let mut entry := before
  let mut isComplete := Bool.false
  modify ({ · with final := Bool.false })
  for _ in [0:6 * c.tracked.length + 2] do
    discard <| run entry none
    let next := joined c.tracked entry (← get).held
    if c.tracked.all fun name => next.find? name == entry.find? name then
      isComplete := Bool.true
      break
    entry := next
  modify ({ · with final })
  unless isComplete do reject index st "the DSL cannot tell what it holds in each iteration"
  let out ← run entry none
  match range with
  | some (_, last) =>
      modify ({ · with final := Bool.false })
      discard <| run entry (some last)
      modify ({ · with final })
  | none => joinWith before
  return setStart.push (withBody loop out)

/-- A `range` or a `while` loop. -/
private partial def runtimeLoop (st : TSyntax `tritonStmt) : Pass Stmts := do
  let c ← read
  let index := ((SourceBinding.loopIndex? st).map (·.eraseMacroScopes)).filter c.tracked.contains
  let given := (bindings st).filter fun (name, _) => c.tracked.contains name && some name != index
  let names := (given.map (·.1)).eraseDups
  let numbers := ((given.filter (·.2)).map (·.1)).eraseDups
  let (first, header) ← copied (← outside st)
  let before := (← get).held
  let (save, back) ← saving names numbers
  enter
  -- The register of the name keeps what the loop leaves in it, so the counter of the loop has its own.
  let mut (loop, start) : Syntax × Stmts := (header, #[])
  if let some name := index then
    let counter := mkIdent (← fresh)
    let register := mkIdent (tensorRegister c name)
    loop := loop.setArg 1 counter
    start := #[← `(tritonStmt| $register:ident = $counter:ident)] ++ (← assign name)
  let out ← block ((st.raw.getArgs.toList.zipIdx.filter fun (_, i) => isBlock st i).flatMap fun (body, _) => body.getArgs.toList.map (⟨·⟩))
  if (← get).final then
    for name in names do
      let (old, new) := ((before.find? name).getD {}, ← held name)
      let isNumber := old.kind.python && new.kind.tensor
      let isLost := (old.kind.tensor || old.kind.ended) && (new.kind.python || new.kind.missing)
      if isNumber then
        reject name st "an iteration makes a tensor of the Python integer from before the loop; Triton rejects the kernel for all constants for which this is so"
      if isLost then
        reject name st "an iteration leaves a Python integer in the place of the tensor from before the loop; Triton rejects the kernel for all constants for which this is so"
  let after := (← get).held
  modify ({ · with held := before })
  -- The next iteration, and what follows the loop, may find no defined value in such a name.
  let losing := names.filter fun name =>
    let old := (before.find? name).getD {}
    old.kind.tensor && ((after.find? name).getD {}).lost
  unless losing.isEmpty do
    let mut set := #[]
    for name in losing do set := set ++ (← lose name (if (← held name).written == some Bool.true then some Bool.true else none))
    return set ++ (← runtimeLoop st)
  for name in names do
    -- Triton counts a tensor that the loop changes as assigned here, but not one that it assigns to itself.
    let old := (before.find? name).getD {}
    if (old.kind.tensor || old.kind.ended) && ((after.find? name).getD {}).written != some Bool.false && old.written != some Bool.true then
      setHeld name { old with written := none }
  let mut last := #[]
  if let some name := index then
    last ← lose name (some Bool.true)
  return first ++ save ++ #[withBody loop (start ++ out ++ back)] ++ last

private partial def branch (test : Node) (body otherwise : Body) : Pass Stmts := withRef test do
  let c ← read
  let write (test : Syntax) (yes no : Stmts) : Pass (TSyntax `tritonStmt) :=
    let test : Node := ⟨test⟩
    if no.isEmpty then `(tritonStmt| if $test:tritonExpr { $yes* }) else `(tritonStmt| if $test:tritonExpr { $yes* } else { $no* })
  let before := (← get).held
  let known? ← isKnown test
  if known? == some Bool.true then
    if let some b ← truth? test then return ← if b then block body.toList else block otherwise.toList
    let (first, new) ← copied (← registers test)
    let yes ← block body.toList
    let afterYes := (← get).held
    modify ({ · with held := before })
    let no ← block otherwise.toList
    joinWith afterYes
    return first.push (← write new yes no)
  let given := (body ++ otherwise).toList.flatMap bindings |>.filter fun (name, _) => c.tracked.contains name
  let names := (given.map (·.1)).eraseDups
  if known?.isNone && !names.isEmpty then
    -- A part of the condition decides whether Triton knows it.
    let whole (test : Node) : Pass Body := return #[← `(tritonStmt| if $test:tritonExpr { $body* } else { $otherwise* })]
    match test with
    | `(tritonExpr| ($test:tritonExpr)) => return ← branch test body otherwise
    | `(tritonExpr| not $test:tritonExpr) => return ← branch test otherwise body
    | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
        if (← isKnown a) == some Bool.true then return ← branch a (← whole b) otherwise
        if (← isKnown b) == some Bool.true then return ← branch b (← whole a) otherwise
    | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
        if (← isKnown a) == some Bool.true then return ← branch a body (← whole b)
        if (← isKnown b) == some Bool.true then return ← branch b body (← whole a)
    | _ => pure ()
    reject (names.headD .anonymous) test "Triton knows this condition for some constants only"
  let (first, new) ← copied (← registers test)
  let (save, back) ← saving names ((given.filter (·.2)).map (·.1)).eraseDups
  enter
  let yes ← block body.toList
  let afterYes := (← get).held
  modify ({ · with held := before })
  enter
  let no ← block otherwise.toList
  let afterNo := (← get).held
  modify ({ · with held := before })
  let mut last := #[]
  for name in names do
    let (a, b, old) := ((afterYes.find? name).getD {}, (afterNo.find? name).getD {}, (before.find? name).getD {})
    let isAssigned := a.written == some Bool.true && b.written == some Bool.true
    let isUnassigned := a.written == some Bool.false && b.written == some Bool.false
    let hadTensor := old.kind.tensor || old.kind.ended
    let hadNone := old.kind.python || old.kind.missing
    if (← get).final then
      if hadTensor && (a.kind.python || b.kind.python) then
        -- A tensor from before must be one in both arms, or in none.
        unless a.kind == isPython && b.kind == isPython do
          reject name test "one path of this `if` leaves a Python integer in it, and the other one a tensor; Triton rejects the kernel for all constants for which this is so"
        unless isAssigned || isUnassigned do
          reject name test "both paths of this `if` end with a loop over it after one of them has assigned it"
      -- A number from before must be one in both arms, or both have the same tensor, which the walk has checked.
      else if old.kind.python && (a.kind.tensor && b.kind.python || a.kind.python && b.kind.tensor) then
        reject name test "one path of this `if` makes it a tensor, and the other one leaves a Python integer in it; Triton rejects the kernel for all constants for which this is so"
      if hadNone && !isAssigned && a.written != some Bool.false && b.written != some Bool.false then
        reject name test "a path of this `if` assigns it for some constants only"
    if (a.lost || b.lost) && (isAssigned || hadTensor) then
      last := last ++ (← lose name (if isAssigned || old.written == some Bool.true then some Bool.true else none))
    else if isAssigned then last := last ++ (← assign name)
    -- For a name that was no tensor, Triton does not count what one path alone assigns.
    else if hadTensor && !isUnassigned && !(a.kind == isPython && b.kind == isPython) then
      setHeld name { old with written := if old.written == some Bool.true then old.written else none }
  return first ++ save ++ #[← write new yes no] ++ back ++ last

private partial def oneIf (arms : List (Node × Body)) (otherwise : Body) : Pass (TSyntax `tritonStmt) := do
  let (test, body) :: rest := arms | `(tritonStmt| if true { })
  if rest.isEmpty then return ← `(tritonStmt| if $test:tritonExpr { $body* } else { $otherwise* })
  let last ← oneIf rest otherwise
  `(tritonStmt| if $test:tritonExpr { $body* } else { $last })
end

/-! ## The kernel -/

/-- Whether an expression of numbers is certainly not negative. `isNatural` says it of a name. -/
private partial def isNatural (names : Name → Bool) (e : Node) : Bool :=
  let sub (e : Node) : Bool := isNatural names e
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => sub e
  | `(tritonExpr| $_:num) => Bool.true
  | `(tritonExpr| $x:ident) => names x.getId.eraseMacroScopes
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr * $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => sub a && sub b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => sub a || sub b
  | _ => Bool.false

/-- The indices that may be negative, if the names for which `isNatural` holds are not. -/
private partial def negativeIndices (names : Name → Bool) (tracked : List Name) (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) := body.toList.flatMap (negativeIndices names tracked)
  match viewStmt st with
  | .ok (.staticFor index start stop step body) =>
      let inRegister := (start.toList ++ stop.toList ++ step.toList).any fun e => tracked.any (mentions · e)
      -- The reader has written the direction of a loop with numbers of other names.
      let isSigned := if inRegister then !(step.all fun e => (literalInteger? e).any (0 < ·)) || !(start.all (isNatural names))
        else st.raw.getArgs.any fun arg => arg.isAtom && ["ascending", "descending"].contains arg.getAtomVal.trimAscii.toString
      (if isSigned then [index] else []) ++ all body
  | .ok (.branch arms otherwise) => arms.flatMap (all ·.2) ++ all otherwise
  | .ok (.while_ _ body) | .ok (.for_ _ _ _ _ body) => all body
  | .ok (.assign (.name name) value) => if isPythonIndexLiteral value.raw && (literalInteger? value).any (· < 0) then [name] else []
  | _ => []

end PythonNames

open PythonNames in
/-- The kernel in which each index name has a register for its Python integer. `slots` are the types of the
constants, and `names` gives their syntax. -/
def pythonNames (context : Context) (slots : List (Name × Family Slot)) (names : Name → Option Node)
    (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  let statements := statements.filter (!RangeForms.isMark ·.raw)
  let given := statements.toList.flatMap bindings
  let tracked := (statements.toList.flatMap loopIndices).eraseDups
  let mut start : NameMap PythonNames.Held := {}
  let mut known : TypeState := {}
  let mut constants := []
  let mut naturals := []
  -- The first value of each number register, and what the name is before the kernel.
  let mut first : NameMap (Node × Nat) := {}
  for (name, slot) in slots do
    -- A constexpr that the kernel gives another value has another name in the text.
    known := { known with names := known.names.insert (.mkSimple ((SourceBinding.argumentName name).toString (escape := Bool.false))) slot }
    let isNumber := !slot.any fun | .held { type := .py _, .. } _ => Bool.false | _ => Bool.true
    unless tracked.contains name do
      unless given.any (·.1 == name) do known := { known with names := known.names.insert name slot }
      continue
    unless isNumber do
      start := start.insert name { kind := isTensor }
      first := first.insert name (← `(tritonExpr| 0), tensorKind)
      continue
    let kind? := match slot.only? with
      | some (.held { type := .py (.int n), .. } _) => some n.expr
      | _ => none
    let (some e, some number) := (names name, kind?)
      | Macro.throwError s!"`{name}` is a constexpr and the index of a loop inside another loop with the same index name, and it is no \
          integer before the loop; use another name for the index"
    start := start.insert name { kind := isPython }
    first := first.insert name (e, pythonKind)
    constants := name :: constants
    if number.kind == .natural then naturals := name :: naturals
  -- The other names are tensors, or None.
  for (name, _) in given do
    unless tracked.contains name || (known.names.find? name).isSome do
      known := { known with names := known.names.insert name (.one (.held { type := .none })) }
  let mut signed := constants.filter (!naturals.contains ·)
  for _ in tracked do
    let own := signed
    let isNatural (name : Name) : Bool :=
      if tracked.contains name then !own.contains name else
        (slots.lookup name).any fun slot => match slot.only? with
          | some (.held { type := .py (.int n), .. } _) => n.expr.kind == .natural
          | _ => Bool.false
    signed := (signed ++ statements.toList.flatMap (negativeIndices isNatural tracked)).eraseDups
  let isSigned := signed
  let act : Pass Stmts := do
    let c ← read
    let mut out : Stmts := #[]
    for name in tracked do
      let (value, kind) := (first.find? name).getD (← `(tritonExpr| 0), missingKind)
      -- The index of `range` loops only is no Python integer.
      if given.contains (name, Bool.true) || kind == pythonKind then
        out := out.push (← setNumber (numberRegister name) value (isSigned.contains name))
      out := out ++ (← setKind name kind)
      -- The lowering has a type for a name that only one of two paths assigns.
      if given.contains (name, Bool.false) && !((start.find? name).getD {}).kind.tensor then
        let register := mkIdent (tensorRegister c name)
        out := out.push (← `(tritonStmt| $register:ident = 0))
    return out ++ (← block statements.toList)
  let isNone (slot : Slot) : Bool := slot matches .held { type := .none, .. } _
  let hasNone := slots.any (·.2.any isNone) ||
    statements.any fun st => (st.raw.find? fun n => n.isAtom && n.getAtomVal.trimAscii.toString == "None").isSome
  let run (flags : List Name) (final : Bool) : MacroM (Stmts × State) :=
    (act.run { context, tracked, signed := isSigned, flags, constants, hasNone }).run { held := start, known, final }
  let (_, state) ← run [] Bool.false
  return (← run state.split Bool.true).1

end VeriTile.Triton.DSL.Walk
