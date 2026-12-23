# `paper/` — reproducing the publications

↑ [Repository root](../README.md)

* **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**, Optics Express 34(5), 7629 (2026): [article](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629).
  Original code: tag [`paper-v1`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/paper-v1).
* **Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry**: [arXiv:2610.42003](https://arxiv.org/abs/2610.42003).

The scripts that reproduce these papers use the paper's algorithm (eigensolve, frequency
constraint, CCSA through NLopt). They live on the
[`george-paper`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/george-paper/paper)
branch, which keeps that algorithm; this branch replaces it with `optimize_gray` and
`optimize_binary` (see [`benchmark/`](../benchmark/README.md) for how they compare).
