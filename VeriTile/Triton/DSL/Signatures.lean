import Lean

/-! The functions of Triton 3.7.1 with their parameters.

Python binds the arguments of a call to the parameters of the function, so
`tl.sum(m, 1)`, `tl.sum(input=m, axis=1)`, `tl.sum(m, 1, False)` and `m.sum(1)`
are one call. The table here has the parameters of each function in Triton's
order, with their defaults, and the one form that the grammar of the DSL has for
the call. `bind` turns the arguments of a call into that form. -/

namespace VeriTile.Triton.DSL.Signatures

/-- How the grammar writes a parameter. -/
inductive Style where
  /-- `f(x)`. -/
  | position
  /-- One value, or a tuple with one: `f(x)`. -/
  | single
  /-- A tuple or a list: `f([a, b])`. -/
  | shape
  /-- One value or a tuple: `f(v)`, `f([a, b])`. -/
  | hint
  /-- All further positional arguments, or one tuple: `f([a, b])`. -/
  | dims
  /-- `f(name=v)`. -/
  | keyword
  /-- A tuple by keyword: `f(name=(a, b))`. -/
  | tuple
  /-- One value or a tuple by keyword, written as a tuple: `f(name=(a,))`. -/
  | indices
  deriving BEq, Inhabited

structure Parameter where
  name : String
  style : Style
  /-- What the parameter is without an argument; the first is Triton's default,
  the others mean the same. A parameter without one needs an argument. -/
  defaults : List String := []
  deriving Inhabited

/-- What a call gives. -/
inductive Result where
  | value
  | tuple (size : Nat)
  /-- Nothing: the call is a statement. -/
  | none
  deriving BEq, Inhabited

structure Function where
  name : String
  parameters : List Parameter
  result : Result := .value
  deriving Inhabited

/-- The parameters in the notation of the table: `x` by position, `@x` one
value, `[x]` a shape, `<x>` a hint, `*x` dimensions, `x:` by keyword, `(x):` a tuple by
keyword, `{x}:` a tuple or one value by keyword. `=d` gives the default, `=d|e` one with another spelling. -/
private def parameters (text : String) : List Parameter :=
  ((text.splitOn " ").filter (!·.isEmpty)).map fun word =>
    let (head, defaults) := match word.splitOn "=" with
      | [head] => (head, [])
      | head :: rest => (head, (String.intercalate "=" rest).splitOn "|")
      | [] => ("", [])
    let inside := ((head.drop 1).dropEnd 1).toString
    if head.startsWith "[" then ⟨inside, .shape, defaults⟩
    else if head.startsWith "@" then ⟨(head.drop 1).toString, .single, defaults⟩
    else if head.startsWith "<" then ⟨inside, .hint, defaults⟩
    else if head.startsWith "*" then ⟨(head.drop 1).toString, .dims, defaults⟩
    else if head.startsWith "(" then ⟨(inside.dropEnd 1).toString, .tuple, defaults⟩
    else if head.startsWith "{" then ⟨(inside.dropEnd 1).toString, .indices, defaults⟩
    else if head.endsWith ":" then ⟨(head.dropEnd 1).toString, .keyword, defaults⟩
    else ⟨head, .position, defaults⟩

private def each (names text : String) (result : Result := .value) : List Function :=
  (names.splitOn " ").map fun name => ⟨name, parameters text, result⟩

/-- The functions of `triton.language` that the DSL has. -/
def functions : List Function :=
  each "abs ceil cos erf exp exp2 floor log log2 rsqrt sigmoid sin sqrt sqrt_rn to_tensor" "x" ++
  each "add sub mul" "x y sanitize_overflow:=True" ++
  each "advance" "base [offsets]" ++
  each "arange" "start end" ++
  each "argmax argmin" "input axis: tie_break_left:=True keep_dims:=False" ++
  each "associative_scan" "input axis: combine_fn reverse:=False" ++
  each "assume" "cond" .none ++
  each "atomic_add atomic_and atomic_max atomic_min atomic_or atomic_xchg atomic_xor"
    "pointer val mask:=None sem:=None scope:=None" ++
  each "atomic_cas" "pointer cmp val sem:=None scope:=None" ++
  each "bitonic_merge" "x dim:=None descending:=False" ++
  each "broadcast" "input other" (.tuple 2) ++
  each "broadcast_to" "input *shape" ++
  each "cast" "input dtype fp_downcast_rounding:=None bitcast:=False" ++
  each "cat" "input other can_reorder:=False dim:=0" ++
  each "cdiv" "x div" ++
  each "clamp" "x min max propagate_nan:=tl.PropagateNan.NONE" ++
  each "cumprod" "input axis:=0 reverse:=False" ++
  each "cumsum" "input axis:=0 reverse:=False dtype:=None" ++
  each "debug_barrier" "" .none ++
  each "device_assert" "cond msg=''|\"\" mask:=None" .none ++
  each "div_rn umulhi" "x y" ++
  each "dot" "input other acc=None input_precision:=None allow_tf32:=None max_num_imprecise_acc:=None out_dtype:=" ++
  each "expand_dims" "input @axis" ++
  each "fdiv" "x y ieee_rounding:=False" ++
  each "flip" "x dim:=None" ++
  each "fma" "x y z" ++
  each "full" "[shape] value dtype:" ++
  each "gather" "src index axis" ++
  each "histogram" "input num_bins mask:=None" ++
  each "interleave join" "a b" ++
  each "load" ("pointer mask:=None other:=None {boundary_check}:=()|[]|None padding_option:=''|\"\"|None " ++
    "cache_modifier:=''|\"\" eviction_policy:=''|\"\" volatile:=False") ++
  each "load_tensor_descriptor" "desc [offsets]" ++
  each "make_block_ptr" "base: (shape): (strides): (offsets): (block_shape): (order):" ++
  each "make_tensor_descriptor" "base [shape] [strides] [block_shape] padding_option:='zero'|\"zero\"" ++
  each "max min" "input axis:=None return_indices:=False return_indices_tie_break_left:=True keep_dims:=False" ++
  each "max_constancy max_contiguous multiple_of" "input <values>" ++
  each "maximum minimum" "x y propagate_nan:=tl.PropagateNan.NONE" ++
  each "num_programs program_id" "axis" ++
  each "pair_uniform_to_normal" "u1 u2" (.tuple 2) ++
  each "permute" "input *dims" ++
  each "philox" "seed c0 c1 c2 c3 n_rounds:=" (.tuple 4) ++
  each "philox_impl" "c0 c1 c2 c3 k0 k1 n_rounds:=" (.tuple 4) ++
  each "rand randint randn" "seed offset n_rounds:=" ++
  each "randint4x randn4x" "seed offset n_rounds:=" (.tuple 4) ++
  each "rand4x" "seed offsets n_rounds:=" (.tuple 4) ++
  each "ravel" "x can_reorder:=False" ++
  each "reduce_or" "input axis: keep_dims:=False" ++
  each "reshape" "input *shape can_reorder:=False" ++
  each "softmax" "x dim:=None keep_dims:=False ieee_rounding:=False" ++
  each "sort" "x dim:=None descending:=False" ++
  each "split" "a" (.tuple 2) ++
  each "squeeze unsqueeze" "x dim" ++
  each "store" "pointer value mask:=None {boundary_check}:=()|[]|None cache_modifier:=''|\"\" eviction_policy:=''|\"\"" .none ++
  each "store_tensor_descriptor" "desc [offsets] value" .none ++
  each "sum" "input axis:=None keep_dims:=False dtype:=None" ++
  each "swizzle2d" "i j size_i size_j size_g" (.tuple 2) ++
  each "topk" "x k dim:=None" ++
  each "trans" "input *dims=" ++
  each "view" "input *shape" ++
  each "where" "condition x y" ++
  each "xor_sum" "input axis:=None keep_dims:=False" ++
  each "zeros" "[shape] dtype:" ++
  each "zeros_like" "input"

/-- The iterators of a `for` loop. -/
def iterators : List Function :=
  each "tl.range" ("arg1 arg2= step= num_stages:=None loop_unroll_factor:=None " ++
    "disallow_acc_multi_buffer:=False flatten:=False warp_specialize:=False disable_licm:=False") ++
  each "tl.static_range" "arg1 arg2= step="

/-- The functions of `libdevice` that the DSL has. -/
def deviceFunctions : List Function :=
  each "atan cosh erf exp expm1 finitef isfinited llrint log log1p rsqrt sinh tan tanh" "arg0" ++
  each "pow" "arg0 arg1"

/-- `x.to(…)`. -/
def conversion : Function :=
  ⟨"to", parameters "dtype fp_downcast_rounding:=None bitcast:=False", .value⟩

/-- `a.logical_and(b)` and `a.logical_or(b)`, which are methods only. -/
def logicalMethods : List Function := each "logical_and logical_or" "input other"

private def words (text : String) : List String := (text.splitOn " ").filter (!·.isEmpty)

/-- The callable names that `triton.language` exports beside `functions`. -/
private def otherFunctions : List String := words
  ("block_type condition const constexpr constexpr_type dot_scaled dtype inline_asm_elementwise map_elementwise " ++
   "pointer_type range reduce slice static_assert static_print static_range device_print tensor tensor_descriptor " ++
   "tuple uint_to_uniform_float")

/-- The names that `triton.language` exports and that are no functions. -/
private def constants : List String := words
  ("PropagateNan TRITON_MAX_TENSOR_NUMEL bfloat16 extra float16 float32 float64 float8e4b15 float8e4b8 " ++
   "float8e4nv float8e5 float8e5b16 int1 int16 int32 int64 int8 math pi32_t target_info uint16 uint32 uint64 " ++
   "uint8 void")

/-- The functions of `triton.language.math`; each is the one of `triton.language`. -/
def mathNames : List String := words
  "abs ceil cos div_rn erf exp exp2 fdiv floor fma log log2 rsqrt sin sqrt sqrt_rn umulhi"

/-- The methods of a tensor. All but `item`, `to`, `logical_and` and
`logical_or` are the function of `triton.language` with the tensor as its first
argument. -/
def tensorMethods : List String := words
  ("abs advance argmax argmin associative_scan atomic_add atomic_and atomic_cas atomic_max atomic_min atomic_or " ++
   "atomic_xchg atomic_xor broadcast_to cast cdiv ceil cos cumprod cumsum erf exp exp2 expand_dims flip floor " ++
   "gather histogram item log log2 logical_and logical_or max min permute ravel reduce reduce_or reshape rsqrt " ++
   "sigmoid sin softmax sort split sqrt sqrt_rn store sum to trans view xor_sum")

/-- Whether a tensor has the member. -/
def isTensorMember (name : String) : Bool :=
  tensorMethods.contains name || ["T", "dtype", "shape", "type"].contains name

/-- The methods of a tensor descriptor. -/
def descriptorMethods : List Function :=
  each "load" "[offsets]" ++
  each "gather" "x_offsets y_offset" ++
  each "store" "[offsets] value" .none ++
  each "scatter" "value x_offsets y_offset" .none ++
  each "atomic_add atomic_and atomic_max atomic_min atomic_or atomic_xor" "[offsets] value" .none

private def deviceNames : List String := words
  ("abs acos acosh add_rd add_rn add_ru add_rz asin asinh atan atan2 atanh brev byte_perm cbrt ceil clz copysign " ++
   "cos cosh cospi cyl_bessel_i0 cyl_bessel_i1 div_rd div_rn div_ru div_rz double2float_rd double2float_rn " ++
   "double2float_ru double2float_rz double2hiint double2int_rd double2int_rn double2int_ru double2int_rz " ++
   "double2ll_rd double2ll_rn double2ll_ru double2ll_rz double2loint double2uint_rd double2uint_rn double2uint_ru " ++
   "double2uint_rz double2ull_rd double2ull_rn double2ull_ru double2ull_rz double_as_longlong erf erfc erfcinv " ++
   "erfcx erfinv exp exp10 exp2 expm1 fast_cosf fast_dividef fast_exp10f fast_expf fast_log10f fast_log2f " ++
   "fast_logf fast_powf fast_sinf fast_tanf fast_tanhf fdim ffs finitef float2int_rd float2int_rn float2int_ru " ++
   "float2int_rz float2ll_rd float2ll_rn float2ll_ru float2ll_rz float2uint_rd float2uint_rn float2uint_ru " ++
   "float2uint_rz float2ull_rd float2ull_rn float2ull_ru float2ull_rz float_as_int float_as_uint floor fma fma_rd " ++
   "fma_rn fma_ru fma_rz fmod hadd hiloint2double hypot ilogb int2double_rn int2float_rd int2float_rn int2float_ru " ++
   "int2float_rz int_as_float isfinited isinf isnan j0 j1 jn ldexp lgamma ll2double_rd ll2double_rn ll2double_ru " ++
   "ll2double_rz ll2float_rd ll2float_rn ll2float_ru ll2float_rz llrint llround log log10 log1p log2 logb " ++
   "longlong_as_double mul24 mul_rd mul_rn mul_ru mul_rz mulhi nearbyint nextafter norm3d norm4d normcdf " ++
   "normcdfinv popc pow rcbrt rcp64h rcp_rd rcp_rn rcp_ru rcp_rz remainder rhadd rhypot rint rnorm3d rnorm4d round " ++
   "rsqrt rsqrt_rn sad saturatef scalbn signbit sin sinh sinpi sqrt sqrt_rd sqrt_rn sqrt_ru sqrt_rz sub_rd sub_rn " ++
   "sub_ru sub_rz tan tanh tgamma trunc uint2double_rn uint2float_rd uint2float_rn uint2float_ru uint2float_rz " ++
   "uint_as_float ull2double_rd ull2double_rn ull2double_ru ull2double_rz ull2float_rd ull2float_rn ull2float_ru " ++
   "ull2float_rz y0 y1 yn")

/-- Python's own functions that Triton's code generator does not define. -/
private def pythonFunctions : List String := words
  "abs all any bool dict divmod enumerate map pow reversed round set sorted str sum tuple type zip"

/-- The constants of `triton.language` that the DSL does not have. -/
def absentConstants : List String := words
  "float8e4b15 float8e4b8 float8e5b16 pi32_t target_info void"

/-- The element types that `triton.language` exports. -/
def typeNames : List String :=
  constants.filter fun name => ["bfloat", "float", "int", "uint"].any (name.startsWith ·)

/-- Whether `triton.language` of Triton 3.7.1 has the name. -/
def exported (name : String) : Bool :=
  functions.any (·.name == name) || otherFunctions.contains name || constants.contains name

/-- What a dotted name means. -/
inductive Meaning where
  /-- A function of the table, called `name` there and written `head` in the
  form of the grammar. -/
  | function (head : String) (function : Function)
  /-- A name of Triton that this table does not describe. -/
  | other
  /-- A name that Triton does not have or the DSL does not support. -/
  | absent (message : String)
  /-- No name of Triton's modules. -/
  | unknown

private def language (kind shown name : String) : Meaning :=
  match functions.find? (·.name == name) with
  | some function => .function ("tl." ++ name) function
  | none =>
      if otherFunctions.contains name || constants.contains name || name.startsWith "__" then .other
      else
        let device := if deviceNames.contains name then s!"; `libdevice.{name}` is a function of Triton's `libdevice`" else ""
        .absent s!"{shown}: Triton 3.7.1 has no such {kind}{device}"

private def device (kind shown name : String) : Meaning :=
  match deviceFunctions.find? (·.name == name) with
  | some function => .function ("libdevice." ++ name) function
  | none => .absent <| if deviceNames.contains name then s!"{shown}: the DSL does not support this function"
      else s!"{shown}: Triton 3.7.1 has no such {kind}"

/-- The meaning of a name, given by its components. `kind` is the word for it in
a message. -/
def meaning (components : List String) (kind : String := "function") : Meaning :=
  let shown := String.intercalate "." components
  let components := match components with
    | "triton" :: "language" :: rest => "tl" :: rest
    | _ => components
  match components with
  | ["libdevice", name] | ["tl", "extra", "cuda", "libdevice", name] | ["tl", "extra", "libdevice", name] =>
      device kind shown name
  | ["tl", "math", name] =>
      if mathNames.contains name then language kind shown name
      else .absent s!"{shown}: Triton 3.7.1 has no such {kind}"
  | ["tl", name] => language kind shown name
  | "tl" :: name :: _ => if constants.contains name then .other else .absent s!"tl.{name}: Triton 3.7.1 has no such name"
  | [name] => if pythonFunctions.contains name then .absent (s!"`{name}` of Python is not defined in a kernel" ++
      (if functions.any (·.name == name) then s!"; write `tl.{name}`" else ""))
    else .unknown
  | _ => .unknown

/-- The function that a method of a tensor calls, and the message when there is
none. -/
def method (name : String) : Except String Function := do
  if let some function := (functions ++ logicalMethods).find? (·.name == name) then
    if tensorMethods.contains name then return function
  if tensorMethods.contains name then throw s!"tensor method .{name}(...): the DSL does not support this method"
  let instead := if functions.any (·.name == name) then s!"; write `tl.{name}(x, …)`" else ""
  throw s!"tensor method .{name}(...): Triton 3.7.1 tensors have no member {name}{instead}"

/-- An argument of a call: its keyword, its text, and the parts of a tuple or a
list. -/
structure Argument (α : Type) where
  keyword : Option String := none
  value : α
  text : String
  elements : Option (List α) := none
  /-- What stands in the parentheses of `(e)`. -/
  grouped : Option α := none
  /-- Its value reads memory. -/
  loads : Bool := Bool.false
  /-- Its value updates memory. -/
  updates : Bool := Bool.false
  /-- The value of arithmetic on integer literals. -/
  integer : Option Int := none
  deriving Inhabited

/-- The text of a call in the form of the grammar, with the arguments in it. -/
inductive Piece (α : Type) where
  | text (value : String)
  | argument (value : α)

private def separated {α : Type} (parts : List (List (Piece α))) : List (Piece α) :=
  (parts.intersperse [.text ", "]).flatten

/-- What to write instead of a keyword argument that a function does not have. -/
private def insteadOf (function keyword : String) : String :=
  if function == "load" && keyword == "dtype" then
    "; the element type of a pointer stands in the header, `triton (X : *fp32)`, or in the call signature"
  else ""

/-- What the DSL does not read as the value `text` of a parameter: the shape of
the result depends on it, so it is known when the kernel is read. A name may
stand for such a constant. -/
private def unread? (param : Parameter) (text : String) : Option String :=
  let plain := text.toList.all fun c => c.isAlphanum || c == '_' || c == '.' || c == '-'
  if ["tie_break_left", "return_indices_tie_break_left"].contains param.name && text == "False" then
    some s!"the DSL keeps the first of equal values only, `{param.name}=True`"
  else if plain then none
  else if ["axis", "dim"].contains param.name then
    some s!"the DSL reads '{param.name}' as a number, not as `{text}`"
  else if ["keep_dims", "return_indices"].contains param.name then
    some s!"the DSL reads '{param.name}' as `True` or `False`, not as `{text}`"
  else none

/-- The arguments of a call of `function` in the form of the grammar, from the
one after the opening bracket to the closing one. `shown` is the name of the
function in a message. An error gives the number of the argument it is about.
`receiver` says that the first argument is the tensor of a method call. -/
def bind {α : Type} (shown : String) (function : Function) (arguments : List (Argument α))
    (receiver : Bool := Bool.false) : Except (String × Option Nat) (List (Piece α)) := do
  let params := function.parameters
  let mut bound : List (String × List (Argument α)) := []
  let mut next := params
  let mut keywords := Bool.false
  let mut index := 0
  for argument in arguments do
    let fail {β : Type} (message : String) : Except (String × Option Nat) β := throw (s!"{shown}: {message}", some index)
    match argument.keyword with
    | some name =>
        keywords := Bool.true
        let some param := params.find? (·.name == name) |
          fail s!"got an unexpected keyword argument '{name}'{insteadOf function.name name}"
        if param.style == .dims then fail s!"got an unexpected keyword argument '{name}'"
        if bound.any (·.1 == name) then fail s!"multiple values for argument '{name}'"
        bound := bound ++ [(name, [argument])]
    | none =>
        if keywords then fail "positional argument follows keyword argument"
        let param :: rest := next | fail "too many positional arguments"
        if param.style == .dims then
          bound := bound.filter (·.1 != param.name) ++
            [(param.name, ((bound.lookup param.name).getD []) ++ [argument])]
        else
          bound := bound ++ [(param.name, [argument])]
          next := rest
    index := index + 1
  -- Triton visits the tensor of a method call first, then the keyword arguments
  -- of a call, then the positional ones, each in the order they are written.
  -- An argument that is a keyword in the call and not in the grammar, or the
  -- other way round, moves.
  let isKeyword (param : Parameter) : Bool := [.keyword, .tuple, .indices].contains param.style
  let accesses (argument : Argument α) : Bool := argument.loads || argument.updates
  let first := if receiver then arguments.take 1 else []
  let others := if receiver then arguments.drop 1 else arguments
  let visited := (first ++ others.filter (·.keyword.isSome) ++ others.filter (·.keyword.isNone)).filter accesses
  let inOrder := (params.filter isKeyword ++ params.filter (!isKeyword ·)).flatMap fun param =>
    ((bound.lookup param.name).getD []).filter accesses
  if visited.any (·.updates) &&
      visited.map (·.text) != inOrder.map (·.text) then
    throw (s!"{shown}: an argument calls an atomic, and Triton evaluates these arguments in another order than \
      the DSL (keyword arguments first, then positional ones); assign the arguments to variables first", none)
  -- Without the indices it does not matter which of two equal values is kept.
  let indices := (bound.lookup "return_indices").any (·.any fun a => !["False", "0"].contains a.text)
  bound := if indices then bound else bound.filter (·.1 != "return_indices_tie_break_left")
  let list (parts : List α) : List (Piece α) :=
    [.text "["] ++ separated (parts.map fun part => [.argument part]) ++ [.text "]"]
  let mut positions : List (List (Piece α)) := []
  let mut options : List (List (Piece α)) := []
  for param in params do
    match (bound.lookup param.name).getD [] with
    | [] =>
        if param.defaults.isEmpty then
          throw (s!"{shown}: missing a required argument: '{param.name}'", none)
    | argument :: more =>
        -- Python's `0` and `1` are false and true.
        let text := if param.defaults == ["True"] || param.defaults == ["False"] then
            (if argument.text == "0" then "False" else if argument.text == "1" then "True" else argument.text)
          else argument.text
        -- The grammar has an axis as a number.
        let text := if ["axis", "dim"].contains param.name then (argument.integer.map toString).getD text else text
        if param.defaults.contains text && param.style != .dims then continue
        if let some message := unread? param text then throw (s!"{shown}: {message}", arguments.findIdx? (·.text == argument.text))
        let value : List (Piece α) := if text == argument.text then [.argument argument.value] else [.text text]
        match param.style with
        | .position => positions := positions ++ [value]
        | .single =>
            match argument.elements with
            | none => positions := positions ++ [value]
            | some [part] => positions := positions ++ [[.argument part]]
            | some _ => throw (s!"{shown}: the DSL takes one value for '{param.name}'; write a call for each", none)
        | .shape =>
            match argument.elements with
            | some parts => positions := positions ++ [list parts]
            | none =>
                if (argument.text.splitOn ".").getLast? == some "shape" then positions := positions ++ [list [argument.value]]
                else if argument.text.toList.head?.any fun c => c.isDigit || c == '(' then
                  throw (s!"{shown}: '{param.name}' is a tuple; write `({argument.text.dropWhile (· == '(') |>.takeWhile (· != ')')},)`", none)
                else positions := positions ++ [value]
        | .hint => positions := positions ++ [(argument.elements.map list).getD value]
        | .dims =>
            let whole := if more.isEmpty then argument.elements else none
            positions := positions ++ [list (whole.getD ((argument :: more).map (·.value)))]
        | .keyword => options := options ++ [[.text (param.name ++ "=")] ++ value]
        | .tuple =>
            options := options ++ [[.text (param.name ++ "=")] ++ (match argument.elements with
              | some parts => [.text "("] ++ separated (parts.map fun part => [.argument part]) ++ [.text ")"]
              | none => value)]
        | .indices =>
            options := options ++ [[.text (param.name ++ "=(")] ++ (match argument.elements with
              | some [part] => [.argument part, .text ","]
              | some parts => separated (parts.map fun part => [.argument part])
              | none => ((argument.grouped.map fun part => [.argument part]).getD value) ++ [.text ","]) ++ [.text ")"]]
  return separated (positions ++ options)

end VeriTile.Triton.DSL.Signatures
