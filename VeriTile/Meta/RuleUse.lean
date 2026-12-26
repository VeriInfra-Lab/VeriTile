/-
VeriTile.Meta.RuleUse

Which rows of the rule table a proof of `p ≡[M, R] q` uses.

The table reaches such a proof as one hypothesis on the rounding: `Admits r`
for the scalar rules, `FmaContract r` and `MmaAddZero r` for the other two. A
row is used where that hypothesis is applied, a scalar rule by naming its atom:
`admits .addCommute …`. This file visits every declaration the proof reaches
and collects these applications.

A lemma may take the atom as a parameter: `helper h .addCommute`. Its proof is
then visited once for each atom it is called with, with that atom in place.

It reports the rows reached by the proof, not a smallest set that would suffice.
A step whose row cannot be read off (an atom that is still a variable, a hypothesis
rewritten by a general lemma, an unproved premise, a `sorry`) is reported as unresolved;
it is never dropped.
-/
import Lean

open Lean Meta

namespace VeriTile.Meta.RuleUse

private def admits : Name := `VeriTile.Bench.RoundedExt.Admits
private def fma : Name := `VeriTile.Bench.RoundedExt.FmaContract
private def mma : Name := `VeriTile.Bench.RoundedExt.MmaAddZero
private def atomType : Name := `VeriTile.Triton.FP.ScalarArithmetic.Atom

/-- The hypotheses that state rules, one by one or together. -/
private def laws : List Name :=
  [admits, fma, mma, `VeriTile.Bench.RoundedExt.AdmitsTable,
    `VeriTile.Bench.RoundedKernelPair.AdmitsRules]

/-- The lemma that reads the table `R` as the hypothesis `AdmitsTable`. It
passes on every row and uses none, so it is not visited. -/
private def tableReading : Name := `VeriTile.Bench.RoundedKernelPair.admitsRules_iff

/-- Library lemmas that hand a hypothesis on without using it. -/
private def carriesOn (n : Name) : Bool :=
  n.getPrefix ∈ [``And, ``Iff, ``Exists, ``Eq] && n ∉ [``Eq.mp, ``Eq.mpr] || n == ``id

/-- A declaration and the atoms given to its parameters of type `Atom`; `none`
for an atom that is a variable at the call. -/
abbrev Instance := Name × Array (Option Expr)

structure State where
  /-- Rows used, by their identifiers in the published table. -/
  rows : Array String := #[]
  unresolved : Array MessageData := #[]
  seen : Std.HashSet Expr := {}
  /-- Calls of declarations that take an atom, and those still to visit. -/
  instances : Std.HashSet Instance := {}
  pending : Array Instance := #[]

private abbrev M := StateRefT State MetaM

private def addRow (id : String) : M Unit := do
  unless (← get).rows.contains id do modify fun s => { s with rows := s.rows.push id }

private def addUnresolved (e : Expr) : M Unit := do
  let msg ← addMessageContext m!"{← ppExpr e}"
  modify fun s => { s with unresolved := s.unresolved.push msg }

private def addInstance (i : Instance) : M Unit := do
  unless (← get).instances.contains i do
    modify fun s => { s with instances := s.instances.insert i, pending := s.pending.push i }

/-- The law a proposition states, looking through beta-redexes only. -/
private def lawOf? (type : Expr) : MetaM (Option Name) := do
  match (← instantiateMVars type).headBeta.getAppFn with
  | .const n _ => return if laws.contains n then some n else none
  | _ => return none

private def addAtom (atom : Expr) : M Unit := do
  let id ← withTransparency .all <| whnf (mkApp (mkConst (atomType ++ `ruleID)) atom)
  match id with
  | .lit (.strVal id) => addRow id
  | _ => addUnresolved atom

/-- An atom as a constructor, if it is one. -/
private def closedAtom? (atom : Expr) : MetaM (Option Expr) := do
  let atom ← withTransparency .all <| whnf atom
  return if atom.isConst && !atom.hasLevelParam then some atom else none

/-- Collect the uses in one proof term. `relevant` holds the constants through
which a term can mention a law and `generic` the declarations that take an atom,
with the positions of these parameters; a term without them and without a
hypothesis that states a law (`tracked`) contains no use. `expected` is the proposition
the context asks for: where it no longer mentions a law, the hypothesis has been
unfolded there, which is a use. -/
private partial def visit (project : Name → Bool) (relevant : NameSet)
    (generic : NameMap (Array Nat))
    (e : Expr) (tracked : FVarIdSet) (expected : Option Expr) : M Unit := do
  let mentions (e : Expr) := (e.find? fun
    | .const n _ => relevant.contains n
    | _ => false).isSome
  let calls (e : Expr) := (e.find? fun
    | .const n _ => generic.contains n
    | _ => false).isSome
  unless e.hasAnyFVar tracked.contains || mentions e || calls e do return
  let go := visit project relevant generic
  if let .mdata _ e := e then return ← go e tracked expected
  -- Checked before `seen`: one term can occur in several contexts.
  unless e.isLambda || e.isLet do
    if let some expected := expected then
      unless mentions expected do
        if let some law ← lawOf? (← inferType e) then
          if law == mma then addRow "MMA-ADD-ZERO"
          else if law == fma then addRow "FMA-CONTRACT"
          else addUnresolved e
  if (← get).seen.contains e then return
  modify fun s => { s with seen := s.seen.insert e }
  let track (x type : Expr) : FVarIdSet :=
    if mentions type || type.hasAnyFVar tracked.contains then tracked.insert x.fvarId! else tracked
  match e with
  | .const n _ =>
      -- Mentioned without its arguments, so its atoms are unknown.
      if let some positions := generic.find? n then addInstance (n, positions.map fun _ => none)
  | .lam n t b bi =>
      withLocalDecl n bi t fun x => do
        let result ← expected.mapM fun type => do
          match ← whnf type with
          | .forallE _ _ body _ => return body.instantiate1 x
          | type => throwError "unexpected type of a function{indentExpr type}"
        go (b.instantiate1 x) (track x t) (result.map (·.headBeta))
  | .letE n t v b _ =>
      go v tracked (some t)
      withLetDecl n t v fun x => do
        let tracked := track x t
        let tracked := if v.hasAnyFVar tracked.contains then tracked.insert x.fvarId! else tracked
        go (b.instantiate1 x) tracked expected
  | .proj _ _ b =>
      if (← lawOf? (← inferType b)) == some mma then addRow "MMA-ADD-ZERO"
      go b tracked none
  | .app .. =>
      let head := e.getAppFn
      let args := e.getAppArgs
      -- A choice between proofs made by a known atom is made here.
      if let .const n _ := head then
        if n == atomType ++ `casesOn || n == atomType ++ `rec || (← isMatcher n) then
          let chosen ← whnfCore e
          if chosen != e then return ← go chosen tracked expected
      if let some positions := head.constName?.bind generic.find? then
        let atoms ← positions.mapM fun i => do
          match args[i]? with
          | some atom => closedAtom? atom
          | none => return none
        addInstance (head.constName!, atoms)
      else go head tracked none
      let mut fn := head
      let mut type ← inferType head
      for arg in args do
        -- Applying a law is a use of its row.
        if let some law ← lawOf? type then
          if law == admits then addAtom arg
          else if law == fma then addRow "FMA-CONTRACT"
          else if law == mma then addRow "MMA-ADD-ZERO"
          else addUnresolved fn
        let .forallE _ domain body _ ← whnf type | throwError "ill-formed application{indentExpr e}"
        -- A hypothesis over all atoms that no longer has the form `Admits r`.
        if domain.isConstOf atomType && !head.isConst && (← lawOf? type).isNone then
          if ← isProp type then addAtom arg
        -- A law passed to a declaration of the project is followed there.
        if let .const n _ := head then
          unless project n || carriesOn n do
            if ← isProof arg then
              if (← lawOf? (← inferType arg)).isSome then addUnresolved arg
        go arg tracked (some domain.headBeta)
        fn := mkApp fn arg
        type := (body.instantiate1 arg).headBeta
  | _ => return

/-- The declarations a term reaches, and those through which a law can be
mentioned: the laws, and every definition or type that mentions one. -/
private partial def closure (project : Name → Bool) (env : Environment) :
    List Name → NameMap (Array Name) → NameMap (Array Name)
  | [], found => found
  | n :: rest, found =>
    if found.contains n || !project n || n == tableReading then closure project env rest found
    else match env.find? n with
      | none => closure project env rest found
      | some info =>
        let used := info.type.getUsedConstants ++
          (info.value? (allowOpaque := true)).elim #[] (·.getUsedConstants) ++
          (match info with | .inductInfo i => i.ctors.toArray | _ => #[])
        closure project env (used.toList ++ rest) (found.insert n used)

private partial def mentionLaws (env : Environment) (found : NameMap (Array Name))
    (known : NameSet) : NameSet :=
  let next := found.foldl (init := known) fun known n used =>
    let isProof := match env.find? n with
      | some (.thmInfo _) => true
      | _ => false
    if !isProof && !known.contains n && used.any known.contains then known.insert n else known
  if next.size == known.size then known else mentionLaws env found next

/-- The positions of the parameters of type `Atom`. -/
private def atomPositions (type : Expr) (i : Nat := 0) : Array Nat :=
  match type with
  | .forallE _ t b _ => (if t.isConstOf atomType then #[i] else #[]) ++ atomPositions b (i + 1)
  | .mdata _ t => atomPositions t i
  | _ => #[]

/-- The declarations that take an atom and mention a law, themselves or through
another such declaration. -/
private partial def genericDeclarations (env : Environment) (found : NameMap (Array Name))
    (relevant : NameSet) (known : NameMap (Array Nat)) : NameMap (Array Nat) :=
  let next := found.foldl (init := known) fun known n used =>
    match env.find? n with
    | some info =>
      let positions := atomPositions info.type
      if !known.contains n && !positions.isEmpty && (info.value? (allowOpaque := true)).isSome &&
          used.any fun c => relevant.contains c || known.contains c then
        known.insert n positions
      else known
    | none => known
  if next.size == known.size then known else genericDeclarations env found relevant next

/-- The proof of a declaration and its statement, with atoms in place. -/
private def instantiateAtoms (type value : Expr) (positions : Array Nat)
    (atoms : Array (Option Expr)) : MetaM (Expr × Expr) := do
  let arity := positions.foldl (fun n i => max n (i + 1)) 0
  forallBoundedTelescope type (some arity) fun xs body => do
    let mut vars := #[]
    let mut values := #[]
    for i in positions, atom in atoms do
      if let some atom := atom then
        vars := vars.push xs[i]!
        values := values.push atom
    let rest := xs.filter (!vars.contains ·)
    return ((← mkForallFVars rest body).replaceFVars vars values,
      (← mkLambdaFVars rest (value.beta xs)).replaceFVars vars values)

/-- The rows used by the proof of `name`, whose premises are `params`, and the
steps whose row could not be determined. -/
def rowsUsed (project : Name → Bool) (name : Name) (params : Array Expr) :
    MetaM (Array String × Array MessageData) := do
  let env ← getEnv
  for law in laws ++ [atomType, tableReading] do
    unless env.contains law do throwError "the rule table's declaration {law} is not available"
  let found := closure project env [name] {}
  let relevant := mentionLaws env found (laws.foldl (·.insert ·) {})
  let generic := genericDeclarations env found relevant {}
  let mentions (e : Expr) := (e.find? fun
    | .const n _ => relevant.contains n || generic.contains n
    | _ => false).isSome
  let visitBody (type value : Expr) : M Unit := do
    modify fun s => { s with seen := {} }
    visit project relevant generic value {} (some type)
  let rec visitInstances : Nat → M Unit
    | 0 => throwError "rule inspection exceeded its limit on calls with an atom"
    | fuel + 1 => do
      let some (n, atoms) := (← get).pending.back? | return
      modify fun s => { s with pending := s.pending.pop }
      let info ← getConstInfo n
      if let some value := info.value? (allowOpaque := true) then
        let (type, value) ← instantiateAtoms info.type value ((generic.find? n).getD #[]) atoms
        visitBody type value
      visitInstances fuel
  let run : M Unit := do
    for p in params do
      if ← isProof p then
        if mentions (← inferType p) then addUnresolved p
    for (n, used) in found do
      let info ← getConstInfo n
      if used.contains ``sorryAx then
        let step := m!"{.ofConstName n} (contains sorry)"
        modify fun s => { s with unresolved := s.unresolved.push step }
      match info.value? (allowOpaque := true) with
      | some value =>
        -- One that takes an atom is visited where it is called.
        if !generic.contains n && (mentions value || mentions info.type) then
          visitBody info.type value
      | none =>
        if info matches .axiomInfo _ then
          if mentions info.type then addUnresolved (mkConst n (info.levelParams.map Level.param))
    visitInstances 100000
    -- The headline itself, or a declaration whose calls were not seen.
    for (n, positions) in generic do
      unless (← get).instances.any (·.1 == n) do addInstance (n, positions.map fun _ => none)
    visitInstances 100000
  let (_, state) ← run.run {}
  -- The order of the table: the scalar rules as declared, then the other two.
  let some (.inductInfo atoms) := env.find? atomType | throwError "{atomType} is not a type"
  let mut order := #[]
  for atom in atoms.ctors do
    let id ← withTransparency .all <| whnf (mkApp (mkConst (atomType ++ `ruleID)) (mkConst atom))
    if let .lit (.strVal id) := id then order := order.push id
  order := order ++ #["FMA-CONTRACT", "MMA-ADD-ZERO"]
  return (order.filter state.rows.contains, state.unresolved)

end VeriTile.Meta.RuleUse
