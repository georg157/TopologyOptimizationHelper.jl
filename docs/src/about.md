# About

## The author

**George Shaker** ([GitHub](https://github.com/georg157)) wrote this package for research on the inverse
design of optical cavities.

## The papers

**Eigenvalue-accelerated LDOS optimization of high-Q optical resonances.**
George Shaker, Beñat Martinez de Aguirre Jokisch, Pengning Chao, Steven G. Johnson.
Optics Express 34(5), 7629 (2026).
[Article](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629) ·
[arXiv:2511.16643](https://arxiv.org/abs/2511.16643)

Optimizing a cavity gets very slow once its resonance is sharp. The paper shows that following the
resonance with a fast eigensolver removes the slowdown, and designs cavities with Q above a million in one
and two dimensions.

**Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry.**
Alessio Amaolo, Sean Molesky, Alejandro W. Rodriguez, George Shaker, Steven G. Johnson, Pengning Chao.
[arXiv:2610.42003](https://arxiv.org/abs/2610.42003)

Cavities around an emitter are usually round. The paper shows that in two dimensions, without loss, the
best ones are not: they turn the emitted light into waves that circle fast and stay trapped.

## Citing the package

Please cite the Optics Express paper:

```
@article{shaker_oe_2026,
  author        = {Shaker, George and Martinez de Aguirre Jokisch, Be{\~n}at and Chao, Pengning and Johnson, Steven G.},
  title         = {Eigenvalue-accelerated {LDOS} optimization of high-{Q} optical resonances},
  journal       = {Optics Express},
  volume        = {34},
  number        = {5},
  pages         = {7629},
  year          = {2026},
  doi           = {10.1364/OE.34.007629},
  url           = {https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629},
  eprint        = {2511.16643},
  archivePrefix = {arXiv}
}
```

## License

[MIT](https://github.com/georg157/TopologyOptimizationHelper.jl/blob/main/LICENSE).
