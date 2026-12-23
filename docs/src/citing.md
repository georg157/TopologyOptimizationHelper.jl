# Citing

If you use the package in work that leads to a publication, please cite the paper that introduced it:

> G. Shaker, B. Martinez de Aguirre Jokisch, P. Chao and S. G. Johnson, "Eigenvalue-accelerated LDOS optimization of high-Q
> optical resonances," *Optics Express* **34**(5), 7629 (2026).
> [Article](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629) · [arXiv:2511.16643](https://arxiv.org/abs/2511.16643)

```bibtex
@article{shaker_oe_2026,
  author        = {Shaker, George and Martinez de Aguirre Jokisch, Be{\~n}at and Chao, Pengning and Johnson, Steven G.},
  title         = {Eigenvalue-accelerated {LDOS} optimization of high-{Q} optical resonances},
  journal       = {Optics Express},
  volume        = {34},
  number        = {5},
  pages         = {7629--7649},
  year          = {2026},
  doi           = {10.1364/OE.585517},
  url           = {https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629},
  eprint        = {2511.16643},
  archivePrefix = {arXiv}
}
```

The paper shows that LDOS optimization slows down once the resonance is sharp, removes the slowdown by following the resonance
with an eigensolver, and reports cavities with ``Q`` above a million in one and two dimensions. Its code, with bugs fixed since publication, is
release [`paper-v1`](https://github.com/georg157/Uriel.jl/tree/paper-v1/paper). The current version of the
package uses a different algorithm; please say which one you used.

## The software

To cite the code itself, use its Zenodo record. This DOI always leads to the newest version; the record also lists a DOI for
each version.

```bibtex
@software{shaker_uriel,
  author    = {Shaker, George},
  title     = {Uriel.jl},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25567913},
  url       = {https://doi.org/10.5281/zenodo.25567913}
}
```

## Related work

For cavities without rotational symmetry, see also

> A. Amaolo, S. Molesky, A. W. Rodriguez, G. Shaker, S. G. Johnson and P. Chao, "Gearbox cavities: Ultrahigh wave confinement via
> broken rotational symmetry," [arXiv:2610.42003](https://arxiv.org/abs/2610.42003) (2026).

It shows that the best lossless 2D cavities around an emitter are not rotationally symmetric: they convert the emitted light into
rapidly circulating waves that stay confined.

```bibtex
@misc{amaolo_gearbox_2026,
  author        = {Amaolo, Alessio and Molesky, Sean and Rodriguez, Alejandro W. and Shaker, George and Johnson, Steven G. and Chao, Pengning},
  title         = {Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry},
  year          = {2026},
  eprint        = {2610.42003},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.42003}
}
```

All entries are in [`CITATION.bib`](https://github.com/georg157/Uriel.jl/blob/main/CITATION.bib).

## Algorithms

Several methods in the package come from other authors. Please also cite those you rely on, in particular

- Liang and Johnson (2013) for the bandwidth-averaged LDOS;
- Hammond *et al.* (2025) for the subpixel-smoothed projection behind `optimize_binary`;
- Kuang and Miller (2020) and Chao *et al.* (2022, 2023) for `ldos_bound`.

The full references are in the entries of the [Algorithms](algorithms.md) page.

## Author and license

The package is written by George Shaker ([GitHub](https://github.com/georg157)) and released under the
[MIT License](https://github.com/georg157/Uriel.jl/blob/main/LICENSE).
