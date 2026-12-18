import VeriTile.Triton.Float.Rounded.Launch
import VeriTile.Triton.Memory.AlgorithmProgramIO
import VeriTile.Triton.Memory.PreparedAlgorithmProgramIO

/-! The public IO of a rounded-real pair from the typed windows of an existing
`AlgorithmMemoryIO`. That IO describes one program: its windows take the
program's logical input values and its program ids. Here the windows of a
finite list of programs are laid side by side: every port becomes one channel
of shape `[programs, lanes]`, and lane `(p, j)` is lane `j` of program `p`, read
or written at program `p`'s window with program `p`'s own input values.

Discrete channels (`bool`, `nat`, `int`) keep their type. A float channel is
stored with the given float dtype (`.real` unless the caller names one); where
a window depends on a float value, a non-finite value reads as `0`, the finite
fallback that the existing `ℝ` channel reader `readMem` uses. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

namespace Algorithm

/-- The finite real of an extended value; non-finite values give `0`. -/
def real : Ext → ℝ
  | .fin x => x
  | _ => 0

/-- The cell dtype of a typed channel. -/
def dtype (fd : FloatDType) : ChanTy → TileDType
  | .float => fd.toTileDType
  | .bool => .bool
  | .nat => .nat
  | .int => .int

/-- The logical value of a stored channel value. -/
def value : (fd : FloatDType) → (t : ChanTy) → Value Ext (dtype fd t) → t.carrier
  | .real, .float => real
  | .fp32, .float => real
  | .fp16, .float => real
  | .bf16, .float => real
  | .f8e4, .float => real
  | .f8e5, .float => real
  | _, .bool => id
  | _, .nat => id
  | _, .int => id

variable (m : AlgorithmMemoryIO) (n : Nat)

/-- Input port `i` over `n` programs. -/
def input (ifd : Fin m.nIn → FloatDType) (i : Fin m.nIn) : IOChannel :=
  ⟨dtype (ifd i) (m.ity i), [n, m.iarity i], m.ibuf i⟩

/-- Output port `o` over `n` programs. -/
def output (ofd : Fin m.nOut → FloatDType) (o : Fin m.nOut) : IOChannel :=
  ⟨dtype (ofd o) (m.oty o), [n, m.oarity o], m.obuf o⟩

/-- Scratch port `t` over `n` programs; only its windows are used. -/
def scratch (t : Fin m.nScr) : IOChannel :=
  ⟨.real, [n, m.sarity t], m.sbuf t⟩

theorem get_ofFn {k : Nat} (f : Fin k → IOChannel) (i : Fin (List.ofFn f).length) :
    (List.ofFn f)[i] = f (i.cast List.length_ofFn) := by
  simp [Fin.cast]

/-- Program and lane of a channel index. -/
def lane {k : Nat} {a : Fin k → Nat} (f : Fin k → IOChannel)
    (hf : ∀ i, (f i).shape = [n, a i]) (i : Fin (List.ofFn f).length)
    (idx : TileIndex ((List.ofFn f)[i]).shape) : Fin n × Fin (a (i.cast List.length_ofFn)) :=
  let x : TileIndex [n, a (i.cast List.length_ofFn)] :=
    Eq.mp (by rw [get_ofFn, hf]) idx
  (x.1, x.2.1)

variable (ifd : Fin m.nIn → FloatDType)

/-- The logical input values of program `p`. -/
def ctx (vals : ChannelValues Ext (List.ofFn (input m n ifd))) (p : Fin n) : m.Ctx :=
  fun k j =>
    let k' : Fin (List.ofFn (input m n ifd)).length := k.cast List.length_ofFn.symm
    let idx : TileIndex ((List.ofFn (input m n ifd))[k']).shape :=
      Eq.mpr (by rw [get_ofFn]; rfl) ((p, j, ⟨⟩) : TileIndex [n, m.iarity k])
    value (ifd k) (m.ity k) (Eq.mp (by rw [get_ofFn]; rfl) (vals k' idx))

end Algorithm

/-- The typed windows of a single-source `UKernelIO`; its kernel is dropped. -/
def ukernelWindows (u : UKernelIO) : AlgorithmMemoryIO where
  nIn := u.nIn
  nOut := u.nOut
  nScr := u.nScr
  bufs := u.bufs
  ity := u.ity
  iarity := u.iarity
  ibuf := u.ibuf
  oty := u.oty
  oarity := u.oarity
  obuf := u.obuf
  obuf_mem := u.obuf_mem
  sarity := u.sarity
  sbuf := u.sbuf
  iwin := u.iwin
  imask := u.imask
  owin := u.owin
  omask := u.omask
  swin := u.swin
  smask := u.smask

open Algorithm in
/-- The windows of `n` programs of `m`; program `p` has program ids `pid p`. -/
def ofAlgorithm (m : AlgorithmMemoryIO) (n : Nat) (pid : Fin n → Nat → Nat)
    (ifd : Fin m.nIn → FloatDType := fun _ => .real)
    (ofd : Fin m.nOut → FloatDType := fun _ => .real) : ProgramIO Ext Ext where
  inputs := List.ofFn (input m n ifd)
  outputs := List.ofFn (output m n ofd)
  scratch := List.ofFn (scratch m n)
  buffers := m.bufs ++ List.ofFn m.ibuf ++ List.ofFn m.sbuf
  read := fun i vals idx =>
    let x := lane n (input m n ifd) (fun _ => rfl) i idx
    m.iwin _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  inputMask := fun i vals idx =>
    let x := lane n (input m n ifd) (fun _ => rfl) i idx
    m.imask _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  write := fun o vals idx =>
    let x := lane n (output m n ofd) (fun _ => rfl) o idx
    m.owin _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  outputMask := fun o vals idx =>
    let x := lane n (output m n ofd) (fun _ => rfl) o idx
    m.omask _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  scratchWrite := fun t vals idx =>
    let x := lane n (scratch m n) (fun _ => rfl) t idx
    m.swin _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  scratchMask := fun t vals idx =>
    let x := lane n (scratch m n) (fun _ => rfl) t idx
    m.smask _ (ctx m n ifd vals x.1) (pid x.1 0) (pid x.1 1) (pid x.1 2) x.2
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The windows of one program of `m`, with program ids `pids`. -/
abbrev ofAlgorithmAt (m : AlgorithmMemoryIO) (pids : Nat → Nat)
    (ifd : Fin m.nIn → FloatDType := fun _ => .real)
    (ofd : Fin m.nOut → FloatDType := fun _ => .real) : ProgramIO Ext Ext :=
  ofAlgorithm m 1 (fun _ => pids) ifd ofd

/-- One launch of `kernel` whose programs are existing Algorithm launches, with
their program ids and the given scalar arguments. -/
def KernelLaunch.ofAlgorithm (kernel : ComputeKernel) (launches : List AlgorithmLaunch)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, launches.map fun l =>
    { arguments := arguments, pids := l.pids, setPids := l.setPids, numPids := l.numPids }⟩

/-- One launch of `kernel` whose programs are existing prepared invocations, with
their program ids, their register clearing and the given scalar arguments; the
invocations' own sources are not used. -/
def KernelLaunch.ofPrepared (kernel : ComputeKernel) (jobs : List PreparedAlgorithmInvocation)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, jobs.map fun job =>
    { arguments := arguments, clearRegisters := job.clearRegisters, pids := job.launch.pids,
      setPids := job.launch.setPids, numPids := job.launch.numPids }⟩

end
end VeriTile.Bench.RoundedExt
