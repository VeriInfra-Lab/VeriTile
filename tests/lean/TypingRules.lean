import Lean.Elab.Command
import VeriTile.Triton.DSL.Types
import tests.lean.TypingRulesData

/-!
# The typing rules against Triton

`TypingRulesData` holds what Triton 3.7.1 answers for every pair of operand
types and every operation. This file asks the rules the same questions, writes
their answers in the same form, and fails on any difference.
-/

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Triton.DSL.Types

namespace VeriTile.Tests.TypingRules

/-! ## Reading the operands -/

def elements : List Elem :=
  [.int1, .fp8e4nv, .fp8e5, .fp16, .bf16, .fp32, .fp64] ++
  [true, false].flatMap fun signed => [Width.w8, .w16, .w32, .w64].map (.int signed)

def readElem (s : String) : Except String Elem :=
  match elements.find? (·.name == s) with
  | some e => .ok e
  | none => .error s!"unknown element type {s}"

def readBits (s : String) : UInt64 :=
  s.foldl (fun n c => n * 16 + (if c.isDigit then c.toNat - '0'.toNat else c.toNat - 'a'.toNat + 10).toUInt64) 0

/-- The parts of a label at its commas outside parentheses. -/
def parts (s : String) : List String :=
  let (_, done, last) := s.foldl (init := (0, #[], "")) fun (depth, done, last) c =>
    if c == ',' && depth == 0 then (depth, done.push last, "")
    else (if c == '(' then depth + 1 else if c == ')' then depth - 1 else depth, done, last.push c)
  (done.push last).toList

def after (s : String) (n : Nat) : String := String.ofList (s.toList.drop n)

partial def readType (s : String) : Except String TTy := do
  if (parts s).length > 1 then return .tuple (← (parts s).mapM readType)
  if s == "none" then return .none
  if s == "dtype" then return .dtype .fp32
  if s.startsWith "dtype:" then return .dtype (← readElem (after s 6))
  if s.startsWith "str:" then return .string (.known (after s 4))
  if s == "()" then return .tuple []
  if s.startsWith "bool:" then return .py (.bool (.known (s == "bool:1")))
  if s.startsWith "int:" then
    let some n := (after s 4).toInt? | throw s!"unknown number {s}"
    return .py (.int (.known n))
  if s.startsWith "float:" then return .py (.float (.known (Float.ofBits (readBits (after s 6)))))
  if s.startsWith "*" then return .ptr (← readElem (after s 1))
  if s.startsWith "&" then return .blockPtr (← readElem (after s 1))
  if s.startsWith "(" then return .tuple (← (parts ((after s 1).dropEnd 1).toString).mapM readType)
  return .tensor (← readElem s)

/-! ## Writing the answers as Triton's IR does -/

def irType : Elem → String
  | .fp8e4nv => "f8E4M3FN" | .fp8e5 => "f8E5M2" | .fp16 => "f16" | .bf16 => "bf16"
  | .fp32 => "f32" | .fp64 => "f64"
  | e => s!"i{e.bits}"

def hex (x : UInt64) : String :=
  let digits := String.ofList (Nat.toDigits 16 x.toNat)
  "".pushn '0' (16 - digits.length) ++ digits

partial def showType : TTy → String
  | .tensor e => e.name
  | .ptr e => s!"*{e}"
  | .blockPtr e => s!"&{e}"
  | .descriptor e => s!"desc {e}"
  | .py (.bool (.known b)) => s!"K bool:{if b then 1 else 0}"
  | .py (.int (.known n)) =>
      -- A long number is named by its length and its last 64 bits.
      let size := if n == 0 then 0 else n.natAbs.log2 + 1
      if size ≤ 256 then s!"K int:{n}" else
      s!"K long:{if n < 0 then "-" else ""}{size}:{String.ofList (Nat.toDigits 16 (n % 2 ^ 64).toNat)}"
  | .py (.float (.known x)) => s!"K float:{if x.isNaN then "7ff8000000000000" else hex x.toBits}"
  | .py _ => "K unknown"
  | .none => "none"
  | .dtype e => s!"dtype:{e}"
  | .string (.known text) => s!"K str:{text}"
  | .string _ => "K unknown"
  | .tuple ts => "(" ++ ", ".intercalate (ts.map showType) ++ ")"

/-- An integer extension or truncation; `signed` chooses the extension. -/
def resize (a b : Elem) (signed : Bool) : List String :=
  if a.bits == b.bits then [] else
  [s!"{if b.bits < a.bits then "trunci" else if signed then "extsi" else "extui"} {irType a} {irType b}"]

/-- The operation of one conversion. -/
def step (a b : Elem) : List String :=
  let named (op : String) := [s!"{op} {irType a} {irType b}"]
  if b == .int1 then [if a.isInt then s!"cmpi.ne {irType a}" else s!"cmpf.une {irType a}"]
  else if a.isFp8 || b.isFp8 then
    [s!"fp_to_fp {irType a} {irType b}{if b.bits < a.bits then " rtne" else ""}"]
  else match a.isInt, b.isInt with
    | true, true => resize a b a.isSigned
    | true, false => named (if a.isSigned then "sitofp" else "uitofp")
    | false, true => named (if b.isSigned then "fptosi" else "fptoui")
    | false, false => named (if b.bits < a.bits then "truncf" else "extf")

def steps (a : Elem) : List Elem → List String
  | [] => []
  | b :: rest => step a b ++ steps b rest

def isZero : TTy → Bool
  | .py n => n.compare .eq (.int (.known 0)) == .known true
  | _ => false

/-- The conversions of an operand. A number in fp8 is an fp32 constant that is
cut, except for zero. -/
def showUse (t : TTy) (u : Use) : List String :=
  match t, u.constant with
  | .ptr e, _ => match u.route with
    | b :: rest => s!"ptr_to_int *{irType e} {irType b}" :: steps b rest
    | [] => []
  | .tensor e, _ => steps e u.route
  | _, some e => (if e.isFp8 && !isZero t then [s!"truncf f32 {irType e}"] else []) ++ steps e u.route
  | _, none => []

def cell (shown : String) (operations : List String) : String :=
  if operations.isEmpty then shown else s!"{shown} | {";".intercalate operations}"

/-- The operation of an operator, without its type. -/
def operation (op : String) (e : Elementwise) : String :=
  let sign := if e.signed then "s" else "u"
  if e.compute.isInt then match op with
    | "add" => "addi" | "sub" => "subi" | "mul" => "muli"
    | "floordiv" => s!"div{sign}i" | "mod" => s!"rem{sign}i"
    | "and" => "andi" | "or" => "ori" | "xor" => "xori" | "shl" => "shli" | "shr" => s!"shr{sign}i"
    | "eq" | "ne" => s!"cmpi.{op}"
    | "lt" | "le" | "gt" | "ge" => s!"cmpi.{sign}{op}"
    | "minimum" | "min" => s!"min{sign}i" | "maximum" | "max" => s!"max{sign}i"
    | "umulhi" => "mulhiui"
    | _ => op
  else match op with
    | "add" => "addf" | "sub" => "subf" | "mul" => "mulf" | "truediv" | "fdiv" => "divf" | "mod" => "remf"
    | "ne" => "cmpf.une" | "eq" | "lt" | "le" | "gt" | "ge" => s!"cmpf.o{op}"
    | "minimum" | "min" => "minnumf" | "maximum" | "max" => "maxnumf"
    | "div_rn" => "precise_divf"
    | _ => op

/-- `conversions` says whether the table shows them. -/
def showElementwise (op : String) (conversions : Bool) (a b : TTy) (e : Elementwise) : String :=
  let before := if !conversions then [] else
    showUse a e.left ++ showUse b e.right ++
    (if e.common == e.compute then [] else step e.common e.compute ++ step e.common e.compute)
  cell e.result.name (before ++ [s!"{operation op e} {irType e.compute}"])

def showOffset (conversions : Bool) (o : Offset) : String :=
  let negate := if o.negate then [s!"subi {irType o.offset}"] else []
  let extend := if conversions && o.zeroExtend then [s!"extui {irType o.offset} i64"] else []
  cell (showType (.ptr o.pointer)) (negate ++ extend ++ [s!"addptr *{irType o.pointer}"])

def showPlan (op : String) (conversions : Bool) (a b : TTy) : Plan → String
  | .constant n => showType (.py n)
  | .value t => showType t
  | .elementwise e => showElementwise op conversions a b e
  | .offset o => showOffset conversions o
  | .pointers (.blockPtr e) => cell s!"&{e}" [s!"{op} *tensor<16x32x{irType e}>"]
  | .pointers t => cell (showType t) [s!"{op} *{match t with | .ptr e => irType e | _ => ""}"]

/-! ## The question of each table -/

def binaryOps : List (String × BinaryOp) :=
  [("add", .add), ("sub", .sub), ("mul", .mul), ("truediv", .truediv), ("floordiv", .floordiv), ("mod", .mod),
   ("pow", .pow), ("and", .and), ("or", .or), ("xor", .xor), ("shl", .shl), ("shr", .shr)]

def compareOps : List (String × CompareOp) :=
  [("lt", .lt), ("le", .le), ("gt", .gt), ("ge", .ge), ("eq", .eq), ("ne", .ne)]

def atomicOps : List (String × AtomicOp) :=
  [("atomic_add", .add), ("atomic_max", .max), ("atomic_min", .min), ("atomic_and", .and), ("atomic_or", .or),
   ("atomic_xor", .xor), ("atomic_xchg", .xchg)]

def mathFunctions : List MathFunction :=
  [.exp, .exp2, .log, .log2, .sin, .cos, .sqrt, .rsqrt, .erf, .floor, .ceil, .sqrtRn]

def fixed (n : Int) : TTy := .py (.int (.known n))

def showRange (r : Range) : String :=
  let extend (b : Bound) := resize b.own r.index r.index.isSigned
  let ends := if r.descending then extend r.stop ++ extend r.start else extend r.start ++ extend r.stop
  let index := irType r.index
  cell r.index.name (ends ++ extend r.step ++ [s!"for {index}"] ++
    if r.descending then [s!"subi {index}", s!"addi {index}"] else [])

def showLoad (pointer other : TTy) (l : Load) : String :=
  let value := (l.other.map (showUse other)).getD []
  match pointer with
  | .blockPtr _ => cell l.result.name [s!"load *tensor<16x32x{irType l.memory}>"]
  | _ =>
      let asByte := if l.result == .int1 then ["bitcast *i1 *i8"] else []
      let asBool := if l.result == .int1 then ["cmpi.ne i8"] else []
      cell l.result.name (asByte ++ value ++ [s!"load *{irType l.memory}"] ++ asBool)

def showStore (pointer value : TTy) (s : Store) : String :=
  let asByte := if pointer matches .ptr .int1 then ["bitcast *i1 *i8"] else []
  let target := if pointer matches .blockPtr _ then s!"*tensor<16x32x{irType s.memory}>" else s!"*{irType s.memory}"
  cell "void" (asByte ++ showUse value s.value ++ [s!"store {target}"])

/-- An operand that Triton may skip: its type, or the error that it has. -/
abbrev Written := Rule TTy

/-- The answer of a rule that asks nothing, as for operands whose values are known. A
limit of the backend is an error, as for a result that the program uses. -/
def _root_.VeriTile.Triton.DSL.Types.Rule.answer {α} (rule : Rule α) : Except Reject α := match rule.used with
  | .ok x => .ok x
  | .error r => .error r
  | .ask .. | .askDType .. => .error { kind := .unsupported, subject := "this", reason := "the rule asks" }

/-- `bad` is an operand that the frontend rejects wherever it looks at it. -/
def readWritten (s : String) : Except String Written := do
  if s == "bad" then return (math .sqrt (.tensor (.int false .w8))).map .tensor
  return .ok (← readType s)

/-- An operand whose value Triton knows shows as a `constexpr`. -/
def showOperand (t : TTy) : String := if t matches .none then "K none" else showType t

def showBool (isAnd : Bool) (operands : List Written) : Except String (Rule String) := do
  let first :: rest := operands | throw "`and` needs an operand"
  return (boolOp (m := Rule) id isAnd first rest).map fun
    | .operand t => showOperand t
    | .combine ts =>
        let toInt1 := fun
          | .ptr e => showUse (.ptr e) { route := [.int64, .int1] }
          | _ => []
        let last := (ts.getLast?.map toInt1).getD []
        let combined := ts.dropLast.mapIdx fun i t =>
          toInt1 t ++ (if i + 2 == ts.length then last else []) ++ [if isAnd then "andi i1" else "ori i1"]
        cell "int1" combined.reverse.flatten

def showCondition (t : TTy) (ifTrue ifFalse ifBoth : String) : Rule String := do
  match ← branch (m := Rule) (pure t) (fun _ () => pure ()) (fun _ _ => return ()) () with
  | .one truth _ => return if truth then ifTrue else ifFalse
  | .both use _ => return cell ifBoth (showUse t use)

def showHeld (name : Option Held) : Rule String :=
  match name with
  | some { type := .none, constexpr := true, .. } => .ok "K none"
  | some held => .ok (showType held.type)
  | none => .error { kind := .tritonRejects, subject := "`v`", reason := "it has no value" }

/-- An operand of the tables about names; `unset` is no assignment. A number
becomes a tensor. -/
def readAssigned (s : String) : Except String (Option TTy) := do
  if s == "unset" then return none
  match (assigned (← readType s)).answer with
  | .ok t => return some t
  | .error r => throw r.message

def readBefore (s : String) : Except String (Option Held) := do
  if s == "constexpr:5" then return some { type := fixed 5 }
  if s == "constexpr:none" then return some { type := .none, constexpr := true }
  return (← readAssigned s).map ({ type := · })

def reductions : List (String × Reduction) :=
  [("sum", .sum), ("max", .max), ("min", .min), ("max_indices", .maxWithIndices), ("min_indices", .minWithIndices),
   ("argmax", .argmax), ("argmin", .argmin), ("cumsum", .cumsum), ("cumprod", .cumprod), ("xor_sum", .xorSum),
   ("reduce_or", .reduceOr), ("softmax", .softmax), ("sort", .sort), ("topk", .topk), ("topk_all", .topk),
   ("histogram", .histogram)]

/-- The outer error is a mistake in the table or in this file. -/
def answer (table row column : String) : Except String (Rule String) := do
  if let some op := binaryOps.lookup table then
    let (a, b) := (← readType row, ← readType column)
    return (binary op a b).map (showPlan table (table ∈ ["mul", "truediv"]) a b)
  if let some op := compareOps.lookup table then
    let (a, b) := (← readType row, ← readType column)
    return (Types.compare op a b).map (showPlan table (table == "lt") a b)
  if let some op := atomicOps.lookup table then
    let (value, elem) := (← readType row, ← readElem column)
    return (atomic op true (.ptr elem) value).map fun (e, use) => cell e.name (showUse value use)
  match table with
  | "minimum" | "maximum" =>
      let (a, b) := (← readType row, ← readType column)
      return (extremum (table == "maximum") a b).map (showElementwise table false a b)
  | "min" | "max" =>
      let (a, b) := (← readType row, ← readType column)
      return (pythonExtremum (table == "max") a b).map (showPlan table false a b)
  | "fdiv" | "div_rn" | "umulhi" =>
      let (a, b) := (← readType row, ← readType column)
      let rule := if table == "fdiv" then fdiv else if table == "div_rn" then divRn else umulhi
      return (rule a b).map (showElementwise table false a b)
  | "where" =>
      let (a, b) := (← readType row, ← readType column)
      return (where_ (.tensor .int1) a b).map (showPlan "select" true a b ·.2)
  | "ifexp" =>
      let (a, b) := (← readType row, ← readType column)
      return (conditionalArms a b).map (showType ·.1)
  | "cdiv" => return (cdiv (← readType row) (← readType column)).map (showType ·.quotient.type)
  | "bool_and" | "bool_or" =>
      showBool (table == "bool_and") [← readWritten row, ← readWritten column]
  | "bool_and3" | "bool_or3" =>
      let [a, b] := parts row | throw s!"unknown row {row}"
      showBool (table == "bool_and3") [← readWritten a, ← readWritten b, ← readWritten column]
  | "offset" =>
      let (p, k) := (TTy.ptr .fp32, ← readType row)
      let plan ← match column with
        | "p+k" => pure (binary .add p k) | "k+p" => pure (binary .add k p)
        | "p-k" => pure (binary .sub p k) | "k-p" => pure (binary .sub k p)
        | _ => throw s!"unknown column {column}"
      return plan.map (showPlan "" true p k)
  | "clamp" | "fma" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let (x, a, b) := (← readType row, ← readType a, ← readType b)
      let rule := if table == "clamp" then clamp x a b else fma x a b
      return rule.map fun t => cell t.compute.name [s!"{if table == "clamp" then "clampf" else "fma"} {irType t.compute}"]
  | "neg" | "pos" | "invert" =>
      let x ← readType row
      let rule := if table == "neg" then neg x else if table == "pos" then pos x else invert x
      return rule.map fun
        | .tensor e => cell e.name
            [s!"{if table == "invert" then "xori" else if e.isInt then "subi" else "subf"} {irType e}"]
        | t => showType t
  | "not" =>
      let x ← readType row
      return (not_ x).map fun
        | .elementwise e => cell "int1" (showUse x e.left ++ ["xori i1"])
        | plan => showType plan.type
  | "abs" =>
      return (Types.abs (← readType row)).map fun e =>
        cell e.name (if e.isFloat then [s!"absf {irType e}"] else if e.isSigned then [s!"absi {irType e}"] else [])
  | "assign" => return (assigned (← readType row)).map showType
  | "to_tensor" => return (toTensorCall (← readType row)).map showType
  | "if_condition" => return showCondition (← readType row) "int32" "fp32" "int32"
  | "ifexp_condition" => return showCondition (← readType row) "K int:1" "K int:2" "int32"
  | "arms_expression" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      return (conditional (m := Rule) id (← readWritten row) (← readWritten a) (← readWritten b)).map fun
        | .one _ t => showOperand t
        | .both _ (_, _, type) => showType type
  | "arms_statement" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let (a, b) := (← readWritten a, ← readWritten b)
      let after ← pure <| branch (← readWritten row) (fun truth () => do assigned (← if truth then a else b))
        (fun a b => joinBranches "v" none (some a) (some b)) ()
      return after >>= fun
        | .one _ t => .ok (showType t)
        | .both _ held => showHeld held
  | "static_loop" =>
      let some first :: rest := (parts row).map (readType · |>.toOption) | throw s!"unknown row {row}"
      let unset := (.tensor .int32 : TTy)
      return do
        let indices ← staticRange first (rest[0]?.join) (rest[1]?.join)
        let body (i : PyInt) (state : List String × TTy) : Rule (List String × TTy) := do
          let after ← match column with
            | "index" => assigned (.py (.int i))
            | "fp32" => assigned (.py (.float (.known 2.5)))
            | "bad" => return ← (math .sqrt (.tensor (.int false .w8))).map fun e => (state.1, .tensor e)
            | _ => pure state.2
          return (state.1 ++ [showType (.py (.int i))], after)
        let (indices, after) ← staticFor `i indices body (fun _ _ => true) ([], unset)
        return ";".intercalate (indices ++ [showType after])
  | "after_return" =>
      let last ← readWritten column
      let visit (seen : List String) (s : String) : Rule (List String) := do
        if s == "last" then return seen ++ [showType (← last)] else return seen
      return (statements (· == "return") visit ["K int:1"] [row, "last"]).map (";".intercalate ·)
  | "static_assert" | "static_assert_debug" =>
      let test ← readWritten row
      return do discard <| staticAssert (← test); return "K int:1"
  | "assert" | "assert_debug" | "device_assert" | "device_assert_debug" =>
      let (test, last) := (← readWritten row, ← readWritten (if column == "unset" then "str:" else column))
      let debug := table.endsWith "_debug"
      return do
        let (test, last) := (← test, ← last)
        if table.startsWith "assert" then deviceAssert debug test last else deviceAssert debug test (mask := last)
        return "K int:1"
  | "assume" =>
      let test ← readWritten row
      return do assume (← test); return "K int:1"
  | "objects" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let (a, b) := (← readType a, ← readType b)
      if let some op := binaryOps.lookup row then return (binary op a b).map (showPlan row false a b)
      let some op := compareOps.lookup row | throw s!"unknown row {row}"
      return (Types.compare op a b).map (showPlan row false a b)
  | "text" => match ← readType row with
      | .py n => return .ok ((n.describe.splitOn " ").getLast!)
      | _ => throw s!"unknown number {row}"
  | "while_condition" => return (whileCondition (← readType row)).map fun _ => "K int:1"
  | "where_condition" =>
      let c ← readType row
      return (where_ c (.tensor .int32) (.tensor .int32)).map fun (use, _) => cell "int32" (showUse c use ++ ["select i32"])
  | "math" =>
      let some f := mathFunctions.find? (·.name == column) | throw s!"unknown column {column}"
      return (math f (← readType row)).map fun e =>
        cell e.name [s!"{if column == "sqrt_rn" then "precise_sqrt" else column} {irType e}"]
  | "libdevice" =>
      let x ← readType row
      return (libdevice column x).map fun e =>
        let own := match (ownType x).answer with | .ok (own, _) => irType own | .error _ => ""
        -- A predicate returns int32, which `!= 0` makes int1.
        cell e.name (s!"extern_elementwise {own}" :: if e == .int1 then ["cmpi.ne i32"] else [])
  | "libdevice_pow" =>
      return (libdevicePow (← readType row) (← readType column)).map fun e =>
        cell e.name [s!"extern_elementwise {irType e}"]
  | "sigmoid" => return (sigmoid (← readType row)).map Elem.name
  | "cast" | "cast_rtz" | "cast_rtne" | "to" =>
      let (x, target) := (← readType row, ← readElem column)
      let rule := match table with
        | "to" => castMethod x target
        | "cast_rtz" => cast x target (some .towardZero)
        | "cast_rtne" => cast x target (some .nearestEven)
        | _ => cast x target
      return rule.map fun c =>
        cell target.name (if c.towardZero then [s!"fp_to_fp f32 {irType target} rtz"] else showUse x c.use)
  | "bitcast" =>
      let (x, target) := (← readType row, ← readElem column)
      return (bitcast x target).map fun
        | .convert use => cell target.name (showUse x use)
        | .reinterpret constant =>
            let own := match constant, x with
              | some e, _ => e
              | _, .tensor e => e
              | _, _ => target
            cell target.name (if irType own == irType target then [] else [s!"bitcast {irType own} {irType target}"])
  | "full" =>
      let (x, target) := (← readType row, ← readElem column)
      return (full x target).map fun use => cell target.name (showUse x use)
  | "load" => let p ← readType row; return (load p).map (showLoad p .none)
  | "load_other" =>
      let (x, p) := (← readType row, TTy.ptr (← readElem column))
      return (load p (.py (.bool (.known true))) x).map (showLoad p x)
  | "load_mask" => return (load (.ptr .fp32) (← readType row) (.py (.float (.known 0.0)))).map (showLoad (.ptr .fp32) .none)
  | "store" | "store_block" =>
      let (x, e) := (← readType row, ← readElem column)
      let p := if table == "store" then TTy.ptr e else .blockPtr e
      return (store p x).map (showStore p x)
  | "store_mask" =>
      let one : TTy := .py (.float (.known 1.0))
      return (store (.ptr .fp32) one (← readType row)).map (showStore (.ptr .fp32) one)
  | "atomic_mask" =>
      let [op, elem, pointer] := parts column | throw s!"unknown column {column}"
      let some op := atomicOps.lookup op | throw s!"unknown operation {op}"
      let e ← readElem elem
      return (atomic op (pointer == "scalar") (.ptr e) (fixed 1) (← readType row)).map fun (e, _) => e.name
  | "atomic_cas" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let e ← readElem row
      return (atomicCas (.ptr e) (← readType a) (← readType (if b == "same" then a else b))).map fun (result, _) =>
        cell result.name [s!"atomic_cas *{irType e}"]
  | "block_index" =>
      let x ← readType row
      return (if column ∈ ["shape", "stride"] then blockExtent x else blockOffset x).map fun use => cell "&fp32" (showUse x use)
  | "block_base" => return (blockBase (← readType row)).map fun e => showType (.blockPtr e)
  | "descriptor_index" =>
      let x ← readType row
      return (if column == "offset" then blockOffset x else descriptorExtent (column == "stride") x).map fun use =>
        cell "fp32" (showUse x use)
  | "descriptor_load" => return (descriptorLoad (← readElem row)).map Elem.name
  | "descriptor_store" =>
      let (value, memory) := (← readElem row, ← readElem column)
      return (descriptorStore memory value).map fun use => cell "void" (showUse (.tensor value) use)
  | "descriptor_atomic_add" => return (descriptorAtomic .add (← readElem column) (← readElem row)).map fun _ => "void"
  | "reduce" =>
      let e ← readElem row
      match column with
      | "gather_index" => return (gatherIndex e).map fun _ => "fp32 | gather f32"
      -- Movements of elements keep the type.
      | "flip" | "zeros_like" | "trans" => return .ok e.name
      -- The position that comes with the value.
      | "max_index" => return (reduce .maxWithIndices e).map fun _ => "int32"
      | _ =>
        let some kind := reductions.lookup column | throw s!"unknown column {column}"
        return (reduce kind e none (column == "topk")).map fun r =>
          cell r.result.name (if kind == .histogram then [s!"histogram {irType e}"] else [])
  | "sum_dtype" | "cumsum_dtype" =>
      let (e, target) := (← readElem row, ← readElem column)
      return (reduce (if table == "sum_dtype" then .sum else .cumsum) e (some target)).map (·.result.name)
  | "dot" =>
      let [b, target, acc] := parts column | throw s!"unknown column {column}"
      let a ← readElem row
      let b ← if b == "same" then pure a else readElem b
      let target ← if target == "default" then pure .fp32 else readElem target
      let acc ← if acc == "" then pure none else some <$> readElem acc
      return (dot a b target acc).map fun e => cell e.name [s!"dot {irType a}"]
  | "cat" | "join" =>
      let (a, b) := (← readElem row, ← readElem column)
      return (joinBlocks table (.tensor a) (.tensor b)).map fun e => cell e.name [s!"{table} {irType e}"]
  | "arange" => return (arange (← readType row) (← readType column)).map fun _ => "int32"
  | "range" => return (range (← readType row) (← readType column)).map showRange
  | "range_step" => return (range (← readType row) (fixed 10) (← readType column)).map showRange
  | "static_range" => return (staticRange (← readType row) (← readType column)).map fun _ => "K int:1"
  | "branch" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      -- Only the pointer parameters are one value in both arms.
      let identical := a == b && a.startsWith "*"
      return (joinBranches "v" (← readBefore row) (← readAssigned a) (← readAssigned b) identical) >>= showHeld
  | "loop_for" | "loop_while" =>
      return (loopCarried "v" (← readBefore row) (← readAssigned column)) >>= showHeld
  | _ => throw "there is no rule for this table"

/-! ## The comparison -/

structure Table where
  name : String
  columns : Array String := #[]
  codes : Std.HashMap String String := {}
  width : Nat := 1
  rows : Array (String × Array String) := #[]

def splitCodes (width : Nat) (s : String) : Array String := Id.run do
  let mut out := #[]
  let mut rest := s.toList
  while !rest.isEmpty do
    out := out.push (String.ofList (rest.take width))
    rest := rest.drop width
  return out

def readTables (text : String) : Array Table := Id.run do
  let mut tables := #[]
  for line in text.splitOn "\n" do
    let body := after line 2
    if line.startsWith "# " then tables := tables.push { name := body }
    else if line.isEmpty then continue
    else
      let some t := tables.back? | continue
      let t := if line.startsWith "| " then { t with columns := (body.splitOn " ").toArray }
        else if line.startsWith "= " then
          let code := (body.takeWhile (· != ' ')).toString
          { t with width := code.length, codes := t.codes.insert code (after body (code.length + 1)) }
        else
          let label := (body.takeWhile (· != ' ')).toString
          { t with rows := t.rows.push (label, splitCodes t.width (after body (label.length + 1))) }
      tables := tables.pop.push t
  return tables

/-- Every error names what the operands are, except where Triton does not look at
all of them. -/
partial def namesOperands (table row column : String) (r : Reject) : Bool :=
  if table ∈ ["bool_and", "bool_or", "bool_and3", "bool_or3", "arms_expression", "arms_statement", "static_loop",
    "after_return"] || row == "bad" || column == "bad" then !r.subject.isEmpty else
  if table == "objects" then
    match parts column with
    | [a, b] => namesOperands "add" a b r
    | _ => false
  else
  let named (label : String) := match readType label with
    | .ok t => (r.message.splitOn t.describe).length > 1
    | .error _ => true
  if ((binaryOps.lookup table).isSome || (compareOps.lookup table).isSome ||
      table ∈ ["where", "minimum", "maximum", "min", "max", "cdiv", "fdiv", "ifexp", "static_range"]) then named row && named column
  -- The tables about names show them only if they had a value before.
  else named row || table ∈ ["branch", "loop_for", "loop_while"] || (row == "none" && table ∈ ["load_mask", "atomic_mask"])

/-- What Triton does with a cell. -/
inductive Answer where
  | accepts (text : String)
  | rejects
  | rejectsUnlessRemoved
  /-- The kernel was not run. -/
  | unknown

def readAnswer (t : Table) (code : String) : Except String Answer :=
  if code.startsWith "~" then .ok .unknown
  else if code.startsWith "!" then .ok .rejectsUnlessRemoved
  else if code.startsWith "-" then .ok .rejects
  else match t.codes[code]? with
    | some text => .ok (.accepts text)
    | none => .error s!"{t.name}: no text for {code}"

/-- The number of cells, the cells that the DSL calls unsupported, by table, and
the differences. -/
def compareTables (text : String) : Except String (Nat × List (String × Nat) × Array String) := do
  let mut count := 0
  let mut limits := []
  let mut differences := #[]
  for t in readTables text do
    let mut unsupported := 0
    for (row, codes) in t.rows do
      unless codes.size == t.columns.size do
        throw s!"{t.name} {row}: {codes.size} cells for {t.columns.size} columns"
      for (column, code) in t.columns.zip codes do
        count := count + 1
        let place := s!"{t.name} {row} {column}"
        let found ← match answer t.name row column with
          | .error e => throw s!"{place}: {e}"
          | .ok rule =>
              if rule.used matches .ask .. | .askDType .. then throw s!"{place}: the rule asks for a value that is known"
              pure rule.answer
        if found matches .error { kind := .unsupported, .. } then unsupported := unsupported + 1
        let shown := match found with
          | .ok found => found
          | .error r => r.message
        let agrees : Bool := match ← readAnswer t code, found with
          -- A limit of the DSL is no statement about Triton.
          | _, .error { kind := .unsupported, .. } => true
          | .accepts expected, .ok found => expected == found
          | .rejects, .error r => r.kind == .tritonRejects
          | .rejectsUnlessRemoved, .error r => r.kind == .rejectedUnlessRemoved
          | _, _ => false
        unless agrees do
          let expected := match ← readAnswer t code with
            | .accepts expected => expected
            | .rejects => "rejects"
            | .rejectsUnlessRemoved => "rejects unless the operation is removed"
            | .unknown => "was not run"
          differences := differences.push s!"{place}: Triton {expected}, the rule: {shown}"
        if let .error r := found then
          unless namesOperands t.name row column r do
            differences := differences.push s!"{place}: the error does not name the operands: {r.message}"
    if unsupported > 0 then limits := limits ++ [(t.name, unsupported)]
  return (count, limits, differences)

/-- The cells that the DSL calls unsupported. `shl` and `pow`: a result that
needs gigabytes, or a complex number. `objects`: `%` on a string, and a
comparison of tuples that hold tensors. -/
def expectedLimits : List (String × Nat) := [("shl", 26), ("pow", 56), ("objects", 42)]

run_cmd do
  match compareTables typingTables with
  | .error e => throwError e
  | .ok (count, limits, differences) =>
      if count < 85000 then throwError "only {count} cells were compared"
      unless differences.isEmpty do
        throwError "{differences.size} differences:\n{"\n".intercalate (differences.toList.take 40)}"
      unless limits == expectedLimits do throwError "unsupported cells: {limits}"

/-! ## Decimal literals -/

-- They round to the nearest double.
#guard (PyFloat.ofDecimal 1 (-1)).toBits == 0x3FB999999999999A
#guard (PyFloat.ofDecimal 5 (-324)).toBits == 1
#guard (PyFloat.ofDecimal 9007199254740993 0).toBits == 0x4340000000000000
#guard (PyFloat.ofDecimal 1 309).isInf

/-! ## Values that Triton knows -/

/-- `a op b` for two Python integers. -/
def known (op : BinaryOp) (a b : Int) : Rule TTy := (binary op (fixed a) (fixed b)).map (·.type)
def isTrue (rule : Rule Plan) : Bool := match rule.answer with
  | .ok (.constant (.bool (.known b))) => b
  | _ => false

#guard isTrue (do Types.compare .gt (← known .shl 1 70000) (fixed 0))
#guard isTrue (do Types.compare .gt (← known .pow 3 70000) (← known .shl 1 100000))
#guard isTrue (do Types.compare .eq (← known .pow (-1) (2 ^ 70)) (fixed 1))
#guard isTrue (do Types.compare .eq (← known .shl 0 (2 ^ 70)) (fixed 0))
#guard (known .shl 1 (2 ^ 40)).answer matches .error { kind := .unsupported, .. }
#guard (known .shl 1 (2 ^ 70)).answer matches .error { kind := .tritonRejects, .. }
#guard (known .shl 1 (-1)).answer matches .error { kind := .tritonRejects, .. }
-- An empty string or tuple has no parts to repeat.
#guard (do Types.compare .eq (← (binary .mul (.string (.known "")) (fixed (2 ^ 40))).map (·.type)) (.string (.known ""))) |> isTrue
#guard (binary .mul (.tuple []) (fixed (2 ^ 40))).answer matches .ok (.value (.tuple []))

/-! ## Messages -/

def message {α} (rule : Rule α) : String := match rule.answer with
  | .error r => r.message
  | _ => ""

#guard message (binary .add (.tensor .uint32) (fixed (-1))) ==
  "Triton rejects `+` between uint32 and the Python integer -1: a negative number cannot become uint32; cast one of them"
#guard message (binary .floordiv (.tensor .int32) (.tensor .uint32)) ==
  "Triton rejects `//` between int32 and uint32: int32 and uint32 differ in signedness; cast one of them"
#guard message (store (.blockPtr .fp16) (.tensor .fp32)) ==
  "Triton rejects tl.store of fp32 to a block pointer to fp16: the value is fp32 and memory holds fp16; cast the value"
#guard message (joinBranches "`v`" (some { type := .tensor .int32 }) (some (.tensor .fp32)) none) ==
  "Triton rejects the values of `v` after this `if`: it was int32 before and becomes fp32"
#guard message (conditionalArms (.tensor .fp32) (.py (.float (.known 1e-40)))) ==
  "Triton rejects `... if ... else ...` between fp32 and the Python float 1e-40: the arms are fp32 and fp64; cast one of them"
#guard message (known .shl 1 (2 ^ 40)) ==
  "`<<` between the Python integer 1 and the Python integer 1099511627776 is not supported: \
the result has more than 134217728 bits"
#guard PyInt.describe (.known (2 ^ 70000)) == "a Python integer of 70001 bits"

end VeriTile.Tests.TypingRules
