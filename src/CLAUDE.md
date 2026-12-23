# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · ↓ [grid/](grid/CLAUDE.md) · [waves/](waves/CLAUDE.md) · [design/](design/CLAUDE.md) ·
[solve/](solve/CLAUDE.md) · [optimize/](optimize/CLAUDE.md) · [bounds/](bounds/CLAUDE.md) · human docs: [README.md](README.md)

- One folder per layer, each a module: grid → waves → design (with ssp) → solve → optimize → bounds.
  A module can only use modules loaded before it, so Julia itself rejects a cycle between folders;
  `test/architecture.jl` checks the files inside each.
- A folder's entry file lists every name it takes from other layers. To add a method to another
  layer's function, `import` that function there; `using` alone would make a new, separate one.
- Export only what a script needs; tests and benchmarks import internal names explicitly. When
  adding an export, update the export block and add a docstring. Aqua checks for
  undefined exports, and JET checks inference (avoid captured variables that are reassigned:
  they become `Core.Box`).
- Any new differentiable map needs a test in `test/test_gradients.jl`.
- Loading the package sets BLAS to 1 thread (`__init__`): the BLAS work is level-1 Krylov
  orthogonalization, where threads only cost (measured up to 30× on a loaded machine).
