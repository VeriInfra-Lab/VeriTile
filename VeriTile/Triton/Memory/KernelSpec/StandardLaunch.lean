/-
VeriTile.Triton.Memory.KernelSpec.StandardLaunch

`io ⊨[M] f`: on Triton 3.7.1 in configuration `M`, every standard launch of
the kernel of `io` computes `f` over the reals. A launch is standard when

* every tile of the kernel has a shape Triton accepts (`Kernel.ShapesValid`:
  each dimension a power of two, at most 2^20 elements);
* every integer constant of the kernel lies in the type Triton gives it
  (`Kernel.ConstantsFit`);
* every window the program reads or writes, scratch buffers included, ends by
  2^31, so its offsets are int32 values. A masked window counts in full:
  Triton computes the offset of an inactive lane too.

On such a launch, for every placement of the buffers in memory, the kernel

* runs to the end;
* is memory safe: every load, store and atomic it executes stays inside its
  buffer (`Kernel.TraceSafeR`, with the integers of `M`). Only the lanes a mask
  keeps count, and only the branches taken;
* leaves `f` in its output window;
* leaves every other cell as it was, scratch windows excepted.

`io ⊨[M, P] f` states the same for the programs `pid` with `P pid`, for a
result under another condition.

The notation is in the scope of the IO structure, beside `io ⊨ f`.
-/

import VeriTile.Triton.Semantics.ConstantsFit
import VeriTile.Triton.Float.TritonSpec
import VeriTile.Triton.Memory.KernelSpec.Basic
import VeriTile.Triton.Memory.KernelSpec.Masked

namespace VeriTile.Triton

/-- Triton 3.7.1 compiles the kernel: its shapes are valid and its integer
constants lie in their types. -/
structure Kernel.StandardSizes (k : Kernel) : Prop where
  shapes : k.ShapesValid
  constants : k.ConstantsFit

namespace KernelIO₁

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : KernelIO₁) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read pid + io.Bin, io.write pid + io.Bout]
      ++ io.scratch.map fun p => p.win pid + p.len, e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : KernelIO₁) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.Bin → ℝ) → Fin io.Bout → ℝ) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read pid + io.Bin ≤ A.extent io.inp →
    io.write pid + io.Bout ≤ A.extent io.out →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.Bin → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.Bin, s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.Bout,
          s'.readMem A.flat (A.addr io.out (io.write pid + j.val))
            = f xs j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.Bout,
                o' ≠ A.addr io.out (io.write pid + j.val)) ∧
             (∀ p ∈ io.scratch, ∀ k : Fin p.len,
                o' ≠ A.addr p.buf (p.win pid + k.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (KernelIO₁.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (KernelIO₁.ImplementsOn io M (KernelIO₁.StandardLaunch io) f)

end KernelIO₁

namespace KernelIO₂

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : KernelIO₂) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read1 pid + io.B, io.read2 pid + io.B, io.write pid + io.B], e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : KernelIO₂) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → Fin io.B → ℝ) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.out] →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B ≤ A.extent io.in1 →
    io.read2 pid + io.B ≤ A.extent io.in2 →
    io.write pid + io.B ≤ A.extent io.out →
  ∀ (xs ys : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.B,
          s'.readMem A.flat (A.addr io.out (io.write pid + j.val))
            = f xs ys j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ∀ j : Fin io.B, o' ≠ A.addr io.out (io.write pid + j.val)) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (KernelIO₂.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (KernelIO₂.ImplementsOn io M (KernelIO₂.StandardLaunch io) f)

end KernelIO₂

namespace KernelIO₃

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : KernelIO₃) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read1 pid + io.B1, io.read2 pid + io.B2, io.read3 pid + io.B3, io.write pid + io.Bout]
      ++ io.scratch.map fun p => p.win pid + p.len, e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : KernelIO₃) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B1 → ℝ) → (Fin io.B2 → ℝ) → (Fin io.B3 → ℝ) →
      Fin io.Bout → ℝ) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.in3, io.out] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B1 ≤ A.extent io.in1 →
    io.read2 pid + io.B2 ≤ A.extent io.in2 →
    io.read3 pid + io.B3 ≤ A.extent io.in3 →
    io.write pid + io.Bout ≤ A.extent io.out →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ)
      (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B1, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B2, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B3, s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.Bout,
          s'.readMem A.flat (A.addr io.out (io.write pid + j.val))
            = f xs ys zs j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.Bout,
                o' ≠ A.addr io.out (io.write pid + j.val)) ∧
             (∀ p ∈ io.scratch, ∀ k : Fin p.len,
                o' ≠ A.addr p.buf (p.win pid + k.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (KernelIO₃.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (KernelIO₃.ImplementsOn io M (KernelIO₃.StandardLaunch io) f)

end KernelIO₃

namespace KernelIO₁ₓ₂

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : KernelIO₁ₓ₂) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read pid + io.Bin, io.write1 pid + io.Bout1, io.write2 pid + io.Bout2]
      ++ io.scratch.map fun p => p.win pid + p.len, e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : KernelIO₁ₓ₂) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.Bin → ℝ) → (Fin io.Bout1 → ℝ) × (Fin io.Bout2 → ℝ)) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out1, io.out2] ++ io.scratch.map (·.buf) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read pid + io.Bin ≤ A.extent io.inp →
    io.write1 pid + io.Bout1 ≤ A.extent io.out1 →
    io.write2 pid + io.Bout2 ≤ A.extent io.out2 →
    (∀ p ∈ io.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ (xs : Fin io.Bin → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.Bin, s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀) = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.Bout1,
          s'.readMem A.flat (A.addr io.out1 (io.write1 pid + j.val)) = (f xs).1 j)
      ∧ (∀ j : Fin io.Bout2,
          s'.readMem A.flat (A.addr io.out2 (io.write2 pid + j.val)) = (f xs).2 j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.Bout1, o' ≠ A.addr io.out1 (io.write1 pid + j.val)) ∧
             (∀ j : Fin io.Bout2, o' ≠ A.addr io.out2 (io.write2 pid + j.val)) ∧
             (∀ p ∈ io.scratch, ∀ j : Fin p.len, o' ≠ A.addr p.buf (p.win pid + j.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (KernelIO₁ₓ₂.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (KernelIO₁ₓ₂.ImplementsOn io M (KernelIO₁ₓ₂.StandardLaunch io) f)

end KernelIO₁ₓ₂

namespace KernelIO₃ₓ₂

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : KernelIO₃ₓ₂) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read1 pid + io.B1, io.read2 pid + io.B2, io.read3 pid + io.B3, io.write1 pid + io.Bout1, io.write2 pid + io.Bout2], e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : KernelIO₃ₓ₂) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B1 → ℝ) → (Fin io.B2 → ℝ) → (Fin io.B3 → ℝ) →
      (Fin io.Bout1 → ℝ) × (Fin io.Bout2 → ℝ)) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.in3, io.out1, io.out2] →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    io.read1 pid + io.B1 ≤ A.extent io.in1 →
    io.read2 pid + io.B2 ≤ A.extent io.in2 →
    io.read3 pid + io.B3 ≤ A.extent io.in3 →
    io.write1 pid + io.Bout1 ≤ A.extent io.out1 →
    io.write2 pid + io.Bout2 ≤ A.extent io.out2 →
  ∀ (xs : Fin io.B1 → ℝ) (ys : Fin io.B2 → ℝ) (zs : Fin io.B3 → ℝ)
      (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B1, s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B2, s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B3, s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.Bout1,
          s'.readMem A.flat (A.addr io.out1 (io.write1 pid + j.val))
            = (f xs ys zs).1 j)
      ∧ (∀ j : Fin io.Bout2,
          s'.readMem A.flat (A.addr io.out2 (io.write2 pid + j.val))
            = (f xs ys zs).2 j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.Bout1,
                o' ≠ A.addr io.out1 (io.write1 pid + j.val)) ∧
             (∀ j : Fin io.Bout2,
                o' ≠ A.addr io.out2 (io.write2 pid + j.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (KernelIO₃ₓ₂.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (KernelIO₃ₓ₂.ImplementsOn io M (KernelIO₃ₓ₂.StandardLaunch io) f)

end KernelIO₃ₓ₂

namespace MaskedKernelIO₁

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : MaskedKernelIO₁) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read pid + io.B, io.write pid + io.B]
      ++ io.scratch.map fun p => p.2 pid + io.B, e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : MaskedKernelIO₁) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B → ℝ) → Fin io.B → ℝ) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.inp, io.out] ++ io.scratch.map Prod.fst →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read pid + j.val < A.extent io.inp) →
    (∀ j : Fin io.B, io.writeMask pid j →
      io.write pid + j.val < A.extent io.out) →
    (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.writeMask pid j →
      p.2 pid + j.val < A.extent p.1) →
  ∀ (xs : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.inp (io.read pid + j.val) = xs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.B, io.writeMask pid j →
          s'.readMem A.flat (A.addr io.out (io.write pid + j.val))
            = f xs j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.B, io.writeMask pid j →
                o' ≠ A.addr io.out (io.write pid + j.val)) ∧
             (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.writeMask pid j →
                o' ≠ A.addr p.1 (p.2 pid + j.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₁.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₁.ImplementsOn io M (MaskedKernelIO₁.StandardLaunch io) f)

end MaskedKernelIO₁

namespace MaskedKernelIO₂

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : MaskedKernelIO₂) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read1 pid + io.B, io.read2 pid + io.B, io.write pid + io.B]
      ++ io.scratch.map fun p => p.2 pid + io.B, e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : MaskedKernelIO₂) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → Fin io.B → ℝ) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io.in1, io.in2, io.out] ++ io.scratch.map Prod.fst →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read1 pid + j.val < A.extent io.in1) →
    (∀ j : Fin io.B, io.mask pid j → io.read2 pid + j.val < A.extent io.in2) →
    (∀ j : Fin io.B, io.mask pid j → io.write pid + j.val < A.extent io.out) →
    (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.mask pid j →
      p.2 pid + j.val < A.extent p.1) →
  ∀ (xs ys : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.B, io.mask pid j →
          s'.readMem A.flat (A.addr io.out (io.write pid + j.val))
            = f xs ys j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.B, io.mask pid j →
                o' ≠ A.addr io.out (io.write pid + j.val)) ∧
             (∀ p ∈ io.scratch, ∀ j : Fin io.B, io.mask pid j →
                o' ≠ A.addr p.1 (p.2 pid + j.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₂.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₂.ImplementsOn io M (MaskedKernelIO₂.StandardLaunch io) f)

end MaskedKernelIO₂

namespace MaskedKernelIO₃ₓ₂

/-- Program `pid` of a standard launch of `io`. -/
structure StandardLaunch (io : MaskedKernelIO₃ₓ₂) (pid : Nat) : Prop where
  sizes : io.kernel.toAlgKernel.StandardSizes
  window : ∀ e ∈ [io.read1 pid + io.B, io.read2 pid + io.B, io.read3 pid + io.B, io.write1 pid + io.B, io.write2 pid + io.B], e ≤ 2147483648

/-- `io.Implements f` with Triton 3.7.1's integers in configuration `M`, for
the programs that satisfy `P`. -/
def ImplementsOn (io : MaskedKernelIO₃ₓ₂) (M : TritonConfig) (P : Nat → Prop)
    (f : (Fin io.B → ℝ) → (Fin io.B → ℝ) → (Fin io.B → ℝ) →
      (Fin io.B → ℝ) × (Fin io.B → ℝ)) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = io.bufs →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat, P pid →
    (∀ j : Fin io.B, io.mask pid j → io.read1 pid + j.val < A.extent io.in1) →
    (∀ j : Fin io.B, io.mask pid j → io.read2 pid + j.val < A.extent io.in2) →
    (∀ j : Fin io.B, io.mask pid j → io.read3 pid + j.val < A.extent io.in3) →
    (∀ j : Fin io.B, io.mask pid j → io.write1 pid + j.val < A.extent io.out1) →
    (∀ j : Fin io.B, io.mask pid j → io.write2 pid + j.val < A.extent io.out2) →
  ∀ (xs ys zs : Fin io.B → ℝ) (s₀ : BlockState),
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in1 (io.read1 pid + j.val) = xs j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in2 (io.read2 pid + j.val) = ys j) →
    (∀ j : Fin io.B, io.mask pid j →
      s₀.readMem io.in3 (io.read3 pid + j.val) = zs j) →
    ∃ s',
      execR M.model (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀)
        = some s'
      ∧ io.kernel.toAlgKernel.TraceSafeR M.model A.extent s₀
      ∧ (∀ j : Fin io.B, io.mask pid j →
          s'.readMem A.flat (A.addr io.out1 (io.write1 pid + j.val))
            = (f xs ys zs).1 j)
      ∧ (∀ j : Fin io.B, io.mask pid j →
          s'.readMem A.flat (A.addr io.out2 (io.write2 pid + j.val))
            = (f xs ys zs).2 j)
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io.B, io.mask pid j →
                o' ≠ A.addr io.out1 (io.write1 pid + j.val)) ∧
             (∀ j : Fin io.B, io.mask pid j →
                o' ≠ A.addr io.out2 (io.write2 pid + j.val)))) →
          s'.mem r' o' = (A.flattenState s₀).mem r' o')

@[inherit_doc] scoped notation:25 io " ⊨[" M ", " P "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₃ₓ₂.ImplementsOn io M P f)

/-- `f` over the reals with Triton 3.7.1's integers, on every standard launch. -/
scoped notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (MaskedKernelIO₃ₓ₂.ImplementsOn io M (MaskedKernelIO₃ₓ₂.StandardLaunch io) f)

end MaskedKernelIO₃ₓ₂

end VeriTile.Triton
