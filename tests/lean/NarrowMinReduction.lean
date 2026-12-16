import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.max` and `tl.min` (`language/standard.py`) widen an
fp16 or bf16 input to fp32 before reducing, so the result is fp32 (offline
compile: `tl.min(a, 0).dtype` is fp32 for fp16 and bf16 inputs). A narrow
`tl.min` is therefore the reduction of the widened operand. -/

open VeriTile.Triton

def narrowMin (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  a = tl.load(X + tl.arange(0, 4))
  r = tl.min(a, axis=0)
}

def widenedMin (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  a = tl.load(X + tl.arange(0, 4))
  r = tl.min((a).to(tl.float32), axis=0)
}

example (X : RegionName) : narrowMin X = widenedMin X := rfl

def bf16Min (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  a = tl.load(X + tl.arange(0, 4))
  r = tl.min(a, axis=0)
}

def bf16WidenedMin (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  a = tl.load(X + tl.arange(0, 4))
  r = tl.min((a).to(tl.float32), axis=0)
}

example (X : RegionName) : bf16Min X = bf16WidenedMin X := rfl

theorem narrowMin_is_fp32 :
    (narrowMin "X").surfaceBody[1]?.map (fun s => match s with
      | .assign d _ _ _ => some d | _ => none) = some (some .real) := rfl
