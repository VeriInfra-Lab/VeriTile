import VeriTile.Triton.DSL

/-! Port declarations retain the complete ordered interface without emitting
instructions, changing operand precision, or asserting memory safety. -/
namespace KernelPortMetadataTests
open VeriTile.Triton

def inferred (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  p = X + $(1)
  value = tl.load(p)
  tl.store(O, value)
}

def declared (X O Unused : RegionName) : ComputeKernel := ComputeKernel.withPorts [Unused, X, X] [O, Unused] <|
    triton (X : *fp32, O : *fp32) {
  p = X + $(1)
  value = tl.load(p)
  tl.store(O, value)
}

example (X O Unused : RegionName) :
    declared X O Unused =
      .mk [Unused, X, X] [O, Unused] (inferred X O).surfaceBody := rfl

def empty (Unused : RegionName) : ComputeKernel := ComputeKernel.withPorts [] [Unused] <|
    triton {
}

example (Unused : RegionName) : empty Unused = .mk [] [Unused] [] := rfl

def typed (X : Region .fp32) (O : RegionName) : ComputeKernel := ComputeKernel.withPorts [X.cast] [O] <|
    triton (O : *fp32) {
  value = tl.load(X)
  tl.store(O, value)
}

def typedInferred (X : Region .fp32) (O : RegionName) : ComputeKernel := triton (O : *fp32) {
  value = tl.load(X)
  tl.store(O, value)
}

example (X : Region .fp32) (O : RegionName) :
    typed X O = .mk [X.cast] [O] (typedInferred X O).surfaceBody := rfl

-- Typed terms in metadata must not alter the legacy pointer-cast policy.
def legacy (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  value = tl.load(X)
  tl.store(O, value)
}

def annotated (X O : RegionName) (unused : Region .fp32) : ComputeKernel :=
    ComputeKernel.withPorts [X, (unused : Region .fp32).cast] [O] <|
    triton (X : *fp32, O : *fp32) {
  value = tl.load(X)
  tl.store(O, value)
}

example (X O : RegionName) (unused : Region .fp32) :
    annotated X O unused =
      .mk [X, unused.cast] [O] (legacy X O).surfaceBody := rfl

/-- error: Triton has no `tl.ports`: state the ports outside the body, `ComputeKernel.withPorts [X] [Y] <| triton (…) { … }`, or in the call signature -/
#guard_msgs in
def written (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  tl.ports inputs=[X], outputs=[O]
  tl.store(O, tl.load(X))
}

end KernelPortMetadataTests
