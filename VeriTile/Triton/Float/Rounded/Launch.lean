import VeriTile.Triton.Float.Rounded.Pair

/-! Building blocks for stating a rounded-real kernel pair from an existing
task IO: the public windows of a `ProgramIO`, and the launches of one program
or of a one-dimensional grid. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

/-- The memory windows of `io` as the public IO of a rounded-real pair. The
schedule of `io` is dropped: each side of the pair supplies its own launches. -/
def windows {β : Type} (io : ProgramIO Ext β) : ProgramIO Ext Ext :=
  { io.toMemoryIO with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- Memory windows as the public IO of a rounded-real pair. -/
def ofMemory (m : MemoryIO Ext) : ProgramIO Ext Ext :=
  { m with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- Whole flat channels: every element of every input and output is read or
written at its row-major index in the channel's region. -/
def flat (inputs outputs : List IOChannel) (buffers : List RegionName) : ProgramIO Ext Ext where
  inputs := inputs
  outputs := outputs
  scratch := []
  buffers := buffers
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The launch program of an existing invocation; its backend is dropped, since
the backend is fixed by the rounding and plans of each statement. -/
def programOf {β : Type} (job : Invocation β) (arguments : List (RegisterBinding Ext) := []) :
    LaunchProgram :=
  { arguments := arguments, clearRegisters := job.clearRegisters, pids := job.pids,
    setPids := job.setPids, numPids := job.numPids }

/-- The program ids of the program with index `pid` on axis 0. -/
def axis0 (pid : Nat) : Nat → Nat := fun ax => if ax = 0 then pid else 0

/-- A launch of one program with program id `pid` on axis 0. -/
def KernelLaunch.at (kernel : ComputeKernel) (pid : Nat)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, [{ arguments := arguments, pids := axis0 pid }]⟩

/-- A launch of `count` programs with program ids `0, …, count - 1` on axis 0. -/
def KernelLaunch.grid (kernel : ComputeKernel) (count : Nat)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, (List.range count).map fun pid => { arguments := arguments, pids := axis0 pid }⟩

/-- One launch of `kernel` whose programs are the jobs of an existing
schedule, with the given scalar arguments; the jobs' own kernels, backends
and arguments are not used. -/
def KernelLaunch.ofJobs {β : Type} (kernel : ComputeKernel) (jobs : List (Invocation β))
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, jobs.map fun job => programOf job arguments⟩

/-- One launch of `kernel` whose programs are existing invocations, each with its
own scalar arguments; the invocations' own kernels and backends are not used. -/
def KernelLaunch.ofInvocations (kernel : ComputeKernel) (jobs : List (Invocation Ext)) :
    KernelLaunch :=
  ⟨kernel, jobs.map fun job => programOf job job.arguments⟩

/-- Each job of an existing schedule as its own launch of the job's kernel.
Launches run in order, so this is used only for single-job schedules or when
the host issues each job as its own launch. -/
def KernelLaunch.each {β : Type} (jobs : List (Invocation β)) : List KernelLaunch :=
  jobs.map fun job => ⟨job.kernel, [programOf job]⟩

end
end VeriTile.Bench.RoundedExt
