import Lean
import VeriTile.Triton.Core.Types
import VeriTile.Triton.DSL.Syntax

/-! The signature of a pasted kernel body: what its arguments are. -/
namespace VeriTile.Triton

/-- The element type of a pointer argument. -/
inductive SourceDType where
  | fp16 | bf16 | fp32 | fp64 | f8e4 | f8e5
  | i8 | i16 | i32 | i64 | u8 | u16 | u32 | u64 | boolean
  deriving DecidableEq, Repr

/-- The declared type of a runtime scalar argument. An integer argument always
has one: Triton 3.7.1 gives an unannotated Python integer the type its value
selects at each call (int32, int64 or uint64), so a kernel whose integer
arguments are not annotated is not one program. The source declares
`n: tl.int32`, `n: tl.int64`, `n: tl.uint32` or `n: tl.uint64`; the unsigned
types are bound through `integer_args`. -/
inductive ScalarType where
  | fp32 | fp64 | i32 | i64 | u32 | u64

structure CallSignature where
  pointers : List (String × SourceDType) := []
  /-- Floating storage supplied by a polymorphic call site. Unlike the fixed
  source-dtype entries this may depend on the caller's FloatDType parameters. -/
  floatingPointers : List (String × FloatDType) := []
  scalars : List (String × ScalarType) := []
  constexpr : List String := []
  /-- Immutable integer literals from the Python module, checked by source correspondence. -/
  sourceConstants : List (String × String) := []
  /-- Exact Python import aliases for the supported libdevice unary intrinsic. -/
  unaryImports : List (String × String) := []
  /-- Explicit invocation port order for kernels whose first access order differs. -/
  readPorts : List String := []
  writePorts : List String := []
  /-- Pointers read through the natural carrier whose values are not of an
  unsigned Triton type; set by `with_triton_natural_reads`. -/
  naturalViews : List String := []

namespace DSL.CallProfile
open Lean Elab Term Meta

partial def listValues (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    let args := value.getAppArgs
    return args[1]! :: (← listValues args[2]!)
  throwError "call signature must be a statically known list"

def stringValue (value : Expr) : TermElabM String := do
  let value ← whnf value
  if let .lit (.strVal s) := value then return s
  throwError "call signature names must be string literals"

def bindings {α : Type} (decode : Expr → TermElabM α) (value : Expr) :
    TermElabM (List (String × α)) := do
  (← listValues value).mapM fun pair => do
    let pair ← whnf pair
    unless pair.isAppOfArity ``Prod.mk 4 do throwError "invalid call signature binding"
    let args := pair.getAppArgs
    return (← stringValue args[2]!, ← decode args[3]!)

/-- The names of the run-time arguments, and those of the constants and the
imported functions. -/
def argumentNames (profile : Expr) : TermElabM (List String × List String) := do
  let field (name : Name) : TermElabM Expr := mkAppM name #[profile]
  let runtime := (← bindings pure (← field ``Triton.CallSignature.pointers)).map (·.1) ++
    (← bindings pure (← field ``Triton.CallSignature.floatingPointers)).map (·.1) ++
    (← bindings pure (← field ``Triton.CallSignature.scalars)).map (·.1)
  let imports := (← bindings pure (← field ``Triton.CallSignature.unaryImports)).map (·.1)
  let constants ← (← listValues (← field ``Triton.CallSignature.constexpr)).mapM stringValue
  let module := (← bindings pure (← field ``Triton.CallSignature.sourceConstants)).map (·.1)
  return (runtime, imports ++ constants ++ module)

end DSL.CallProfile
end VeriTile.Triton
