import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions

/-!
# A load through a pointer variable, in every position

`q = T + 1` and `tl.load(q)` read the same cell with the same type as
`tl.load(T + 1)`. The kernels below hold such a load wherever a statement has an
expression: in a stored value, an address, a mask, `other=`, a condition, the
bounds of a loop, an atomic operation and a conversion. Each is written once
with the variable and once with the argument, for every element type, in a
written header and with a call signature, and the two are equal once the
variable is replaced by its address.

The arithmetic on the integers leaves the small types, so a load of another
width or signedness is another term.
-/

namespace VeriTile.Tests.LoadsThroughVariables

open Lean Elab Command
open VeriTile.Triton VeriTile.Triton.DSL

/-- The kernels for the load `l`: `v` is a value, `c` a condition and `i` an
integer computed from it. -/
def positions (l v c i : String) : List (String × String) :=
  [("store", s!"tl.store(L + 8 + ({i}), tl.where({c}, 1, 2), mask={c})\ntl.store(L + 8, {v})"),
   ("load", s!"z = tl.load(L + 8 + ({i}), mask={c}, other=tl.where({c}, 1, 2))\ntl.store(L + 8, z)\n\
      tl.store(L + 9, tl.load(L + ({i}), mask={c}, other=3) + 1)"),
   ("other", s!"z = tl.load(L + 8, mask=A > 0, other={l})\ntl.store(L + 8, z)\ny = tl.load(X + 8, mask=A > 0, other={l})\n\
      tl.store(X + 8, y)\nw = tl.load(B + 8, mask=A > 0, other={l})\ntl.store(B + 8, w)"),
   ("condition", s!"if {c}:\n    tl.store(L + 8, 1)\nelif not ({c}):\n    tl.store(L + 8, 2)\n\
      w = 1 if {c} else 2\ntl.store(L + 9, w)\nif {c}:\n    return\ntl.store(L + 10, 5)"),
   ("loop", s!"i = 0\nwhile ({c}) and i < 3:\n    i += 1\nfor j in range(0, {i}):\n    i += 2\ntl.store(L + 8, i)"),
   ("atomic", s!"y = tl.atomic_add(L + 8 + ({i}), tl.where({c}, 1, 2))\ntl.atomic_max(L + 9 + ({i}), 7)\n\
      tl.store(L + 8, y)\ntl.atomic_xchg(L + 8, 7, mask={c})"),
   ("pointer", s!"g = L + 8\ng += {i}\ntl.store(g + ({i}), 7)\n\
      b = tl.make_block_ptr(base=L + ({i}), shape=(16,), strides=(1,), offsets=(({i}).to(tl.int32),), block_shape=(4,), order=(0,))\n\
      z = tl.load(b)\ntl.store(L + 8, tl.sum(z))"),
   ("conversion", s!"tl.store(L + 8, tl.cast({l}, tl.int64))\ntl.store(X + 8, {l}.to(tl.float32))\n\
      tl.atomic_add(X + 9, {l}.to(tl.float32))\ntl.store(X + ({i}), {l}.to(tl.float16).to(tl.float32) + 1.0)")]

/-- The element types, each with a value, a condition and an index. -/
def elements : List (String × String × (String → String × String × String)) :=
  let signed l := (s!"{l} * 3 + 1", s!"{l} + 1 > 0", s!"({l} + 1) & 7")
  let unsigned l := (s!"{l} * 3 + 1", s!"{l} - 3 > 5", s!"({l} + 1) & 7")
  let floating l := (s!"({l} * 3.1).to(tl.int32)", s!"{l} * 0.1 > 0.3", s!"({l} * 3.1).to(tl.int32) & 7")
  [("i8", "i8", signed), ("i16", "i16", signed), ("i32", "i32", signed), ("i64", "i64", signed),
   ("u8", "u8", unsigned), ("u16", "u16", unsigned), ("u32", "u32", unsigned), ("u64", "u64", unsigned),
   ("fp16", "fp16", floating), ("bf16", "bf16", floating), ("fp32", "fp32", floating), ("fp64", "fp64", floating),
   ("i1", "boolean", fun l => (s!"{l}.to(tl.int32) * 3", s!"~{l}", s!"{l}.to(tl.int32) * 3"))]

/-- Is `address` the variable `q`? -/
def isVariable (address : Expr) : Bool :=
  address.isAppOf ``MemAccess.ptr && address.getAppArgs.any fun arg =>
    arg.isAppOf ``Op.ref && arg.appArg! == .lit (.strVal "q")

/-- The address of a cell of `T` in `kernel`: `T + 1` in the kernels above. -/
def cell? (T kernel : Expr) : Option Expr :=
  kernel.find? fun e => e.isAppOf ``MemAccess.region && e.getAppArgs.any fun arg =>
    arg == T || (arg.isApp && arg.appArg! == T)

def define (source : String) : CommandElabM Unit := do
  match Parser.runParserCategory (← getEnv) `command source with
  | .error message => throwError "{message}\n{source}"
  | .ok command => elabCommand command

/-- Elaborate every kernel in both forms and compare the two spellings. -/
elab "#sameLoads" : command => do
  let indented (body : String) := "\n".intercalate ((body.splitOn "\n").map ("  " ++ ·))
  for (element, source, uses) in elements do
    for (form, header) in [
        ("written", s!"triton (T : *{element}, L : *i64, X : *fp32, B : *i1, A : i32 := A)"),
        ("called", s!"with_triton_call (\{ pointers := [(\"T\", .{source}), (\"L\", .i64), (\"X\", .fp32), (\"B\", .boolean)], \
          scalars := [(\"A\", .i32)] } : CallSignature) call_args [A := A] in triton")] do
      let kernels (l : String) :=
        let (v, c, i) := uses l
        positions l v c i
      for ((name, direct), (_, through)) in (kernels "tl.load(T + 1)").zip (kernels "tl.load(q)") do
        let name := s!"{element}_{form}_{name}"
        for (part, body) in [("direct", direct), ("through", through)] do
          define s!"def {name}_{part} (T L X B : RegionName) (A : Int) : ComputeKernel := {header} \{\n  q = T + 1\n{indented body}\n}"
        let value (part : String) : CommandElabM Expr := do
          let name := (← getCurrNamespace) ++ .mkSimple s!"{name}_{part}"
          let some info := (← getEnv).find? name | throwError "{name} is not defined"
          let some value := info.value? | throwError "{name} has no value"
          return value
        let direct ← value "direct"
        let through ← value "through"
        let same ← liftTermElabM <| Meta.lambdaTelescope direct fun xs direct => do
          let some cell := cell? xs[0]! direct | throwError "{name} does not read T"
          let through := (through.beta xs).replace fun e => if isVariable e then some cell else none
          Meta.isDefEq direct through
        unless same do
          throwError "{name}: the load through the variable is not the load of the argument"

#sameLoads

/-! ## `not` of a loaded Bool as an offset is 0 or 1 -/

example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  q = T + 1
  tl.store(L + 8 + (not tl.load(q)), 1)
}

example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  tl.store(L + 8 + (not tl.load(T + 1)), 1)
}

end VeriTile.Tests.LoadsThroughVariables
