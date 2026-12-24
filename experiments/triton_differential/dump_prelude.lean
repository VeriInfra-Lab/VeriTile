namespace Dump
open Lean Meta Elab Command

partial def sx (e : Expr) : MetaM String := do
  let e := e.consumeMData
  if let some n := e.rawNatLit? then return toString n
  match e with
  | .lit (.natVal n) => return toString n
  | .lit (.strVal s) => return "\"" ++ s ++ "\""
  | .fvar _ => return "$" ++ toString (← e.fvarId!.getUserName)
  | .sort _ | .forallE .. => return "_"
  | .lam .. => lambdaTelescope e fun xs b => do
      let ns ← xs.mapM fun x => do pure (toString (← x.fvarId!.getUserName))
      return "(fun (" ++ " ".intercalate ns.toList ++ ") " ++ (← sx b) ++ ")"
  | .letE n t v b _ => do
      let vs ← sx v
      withLocalDeclD n t fun x => do
        let name := toString (← x.fvarId!.getUserName)
        return "(let $" ++ name ++ " " ++ vs ++ " " ++ (← sx (b.instantiate1 x)) ++ ")"
  | .proj _ i s => return "(proj " ++ toString i ++ " " ++ (← sx s) ++ ")"
  | _ =>
    if (← (do let t ← inferType e; isProp t) <|> pure Bool.false) then return "_"
    let f := e.getAppFn
    let args := e.getAppArgs
    match f with
    | .const n _ =>
        if args.isEmpty then return toString n
        let info ← getFunInfoNArgs f args.size
        let mut out := #[]
        for h : i in [0:args.size] do
          let explicit := match info.paramInfo[i]? with
            | some p => p.binderInfo.isExplicit
            | none => Bool.true
          if explicit then out := out.push (← sx args[i])
        if n == ``OfNat.ofNat then return (← sx args[1]!)
        return "(" ++ toString n ++ (if out.isEmpty then "" else " " ++ " ".intercalate out.toList) ++ ")"
    | _ =>
        let fs ← sx f
        let as ← args.mapM sx
        return "(app " ++ fs ++ " " ++ " ".intercalate as.toList ++ ")"

def unfoldVeri (e : Expr) : MetaM Expr :=
  Meta.transform e (pre := fun e => do
    if let .const n _ := e.getAppFn then
      if (`VeriTile).isPrefixOf n then
        if (← isReducible n) && !(← isConstructorApp e) then
          if let some e' ← delta? e then return .visit e'.headBeta
          if let some e' ← unfoldDefinition? e then return .visit e'.headBeta
        if (← isMatcherApp e) then
          let e' ← whnfCore e
          if e' != e then return .visit e'
    return .continue)

elab "#dump " id:ident : command => liftTermElabM do
  let c ← realizeGlobalConstNoOverload id
  let v := (← getConstInfo c).value!
  lambdaTelescope v fun _ body => do
    let body ← unfoldVeri body
    logInfo m!"DUMP {c} {← sx body}"
end Dump
