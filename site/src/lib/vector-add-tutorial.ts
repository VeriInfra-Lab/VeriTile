import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

// The tutorial displays the complete declarations from the executable showcase.
// Fail the build when an anchor changes instead of showing stale copied code.
const source = readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/TritonCorrect.lean'), 'utf8')
  + '\n' + readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/Proofs/RealCorrect.lean'), 'utf8')
  + '\n' + readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/Proofs/NoOverflow.lean'), 'utf8')
  + '\n' + readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/Kernels.lean'), 'utf8')
  + '\n' + readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/IO.lean'), 'utf8');
function excerpt(pattern: RegExp): string {
  const match = source.match(pattern);
  if (!match) throw new Error(`VectorAdd tutorial source anchor changed: ${pattern}`);
  return match[1].trim();
}

export const tutorial = {
  python: readFileSync(resolve(process.cwd(), '../bench/examples/VectorAdd/VectorAdd.py'), 'utf8').trim(),
  setup: excerpt(/(^import bench\.examples\.VectorAdd\.Proofs\.RealCorrect\n[\s\S]*?open scoped VeriTile\.Triton\.KernelIO₂\n)/),
  kernel: excerpt(/(def add_kernel [\s\S]*?\n  \})/),
  io: excerpt(/(def addIO [\s\S]*?write := fun pid => pid \* B)/),
  proof: excerpt(/(specification add_kernel_triton[\s\S]*?)(?=\n\n#guard_msgs)/),
  real: excerpt(/(theorem add_kernel_correctness[\s\S]*?)(?=\n\nsection Optimized)/),
  safely: excerpt(/(theorem add_runsSafely[\s\S]*?)(?=\n\n)/),
  gates: excerpt(/(#guard_msgs \(drop info\) in\n#stmtSurfaceSubset add_kernel_triton[\s\S]*?\])/),
  audit: excerpt(/(#guard_msgs \(drop info\) in\n#auditModuleAxioms)/),
};
