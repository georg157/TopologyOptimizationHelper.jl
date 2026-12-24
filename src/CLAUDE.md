# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · ↓ [grid/](grid/CLAUDE.md) · [waves/](waves/CLAUDE.md) · [design/](design/CLAUDE.md) ·
[solve/](solve/CLAUDE.md) · [optimize/](optimize/CLAUDE.md) · [bounds/](bounds/CLAUDE.md) · human docs: [README.md](README.md)

Rules for all package code. Then read the guide of the layer you are changing: it has the context, the
rules with their reasons, and which tests guard it.

## Which layer?
| the change is about | layer |
|---|---|
| nodes, shapes, source position, symmetry of the box | `grid/` |
| an equation, a material law, the PML | `waves/` |
| how `p` becomes `ε`; feature size; binary designs | `design/`, `design/ssp/` |
| a number for one structure, its gradient, or solver speed | `solve/` |
| what to maximize or which design to try next | `optimize/` |
| limits on any structure | `bounds/` |

If code seems to need a layer below it, it is in the wrong layer: move the shared part up instead.

## Rules
- One folder per layer, each a module: grid → waves → design (with ssp) → solve → optimize → bounds.
  A module can only use modules loaded before it, so Julia itself rejects a cycle between folders;
  `test/architecture.jl` checks the files inside each.
- A folder's entry file lists every name it takes from other layers. To add a method to another
  layer's function, `import` that function there; `using` alone would make a new, separate one.
- Export only what a script needs; tests and benchmarks import internal names explicitly. When
  adding an export, update the export block and add a docstring. Aqua checks for
  undefined exports, and JET checks inference (avoid captured variables that are reassigned:
  they become `Core.Box`).
- [`precompile.jl`](precompile.jl) runs small problems when the package is installed, so that the first optimization of a session
  starts in 2 s instead of 40. It must never throw. The compiled code is discarded if it compares or adds values whose type Julia
  could not infer, as soon as another package (PythonCall, for one) defines `>` or `+` for its own types. So give the results of
  `F \ b` and of functions stored in fields a declared type.
- Any new differentiable map needs a test in `test/test_gradients.jl`.
- Loading the package sets BLAS to 1 thread (`__init__`): the BLAS work is level-1 Krylov
  orthogonalization, where threads only cost (measured up to 30× on a loaded machine).
- Code comments say why, with the measurement if there is one. Keep both current when the code changes.

## Before you finish
Run `make test` and `make check-full`. If results may have moved, rerun an example and compare.
