# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Function bodies are the paper's. Change one only to fix a bug, with a test.
- The `mod_*` objectives rebind the enclosing `A` (closure capture); the frequency
  constraints read that `A`. NLopt evaluates objective and constraints at the same point,
  which is why this works. Do not "clean it up" without a test of the constraint.
- 2D optimizers over ρ use ε = (max_mat + i mat_loss) ρ + 1: gradients must carry that
  factor (see `∇_ε_LDOS(...; c)`).
