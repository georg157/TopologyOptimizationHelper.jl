# CLAUDE.md — src/grid/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Symmetry maps live here because a design (`symmetry_map`) and a vector field (`signed_orbit_map`)
  both need them. How a wave's components change sign is that wave's business (`_orbits` in `waves/`).
- Nodes match paper-v1 exactly (`n = round((L + 2dpml) * resolution)`): keep it that way.
