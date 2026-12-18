import VeriTile.Triton.Float.Rounded.Core
import VeriTile.Triton.Float.Rounded.Pair
import VeriTile.Triton.Float.Rounded.Roundings

/-! The rounded-real model, in three parts:

- `Core`: extended values, the rounding interface, accumulation plans, the
  algebra the kernels run on, and the rules of the table as properties of a
  rounding;
- `Pair`: kernel launches, their serializations, and the statements
  `Pair.Equivalent` and `Pair.Inequivalent`;
- `Roundings`: concrete roundings that admit the table. -/
