# Introduction

This page states the problem the package solves: the wave equations, the figure of merit and its gradient, the
discretization, the design parameterization and the units. The methods used to solve it are on the
[Algorithms](algorithms.md) page.

## Maxwell's equations in the frequency domain

Fields have the time dependence ``e^{-iωt}``, in units with ``c = μ_0 = ε_0 = 1``. In a nonmagnetic medium with
relative permittivity ``ε(\mathbf{r})``, a current ``\mathbf{J}`` drives

```math
\nabla × \nabla × \mathbf{E} - ω^2 ε(\mathbf{r})\, \mathbf{E} = iω\, \mathbf{J}.
```

In two dimensions this separates into two scalar problems,

```math
-\nabla^2 E_z - ω^2 ε E_z = b
\qquad\text{and}\qquad
-\nabla · \left(ε^{-1} \nabla H_z\right) - ω^2 H_z = b .
```

After discretization, every wave equation in the package has the form

```math
A(ω)\, v = b, \qquad A(ω) = K(ε) - ω^2 M(ε),
```

where ``b`` is the source and ``v`` the field it drives (``E_z``, ``H_z``, ``\mathbf{E}``, pressure or displacement), with sparse, complex-symmetric matrices, ``K = K^T`` and ``M = M^T``. Absorption and the absorbing boundary make them
complex, hence not Hermitian. The available equations are

| type | equation | material field |
|:---|:---|:---|
| [`ScalarHelmholtz`](@ref) | ``-\nabla^2 v - ω^2 ε v = b`` (1D; ``E_z`` in 2D; scalar waves in 3D) | permittivity ``ε`` |
| [`TEHelmholtz`](@ref) | ``-\nabla·(ε^{-1}\nabla v) - ω^2 v = b`` (``H_z`` in 2D) | permittivity ``ε`` |
| [`Maxwell3D`](@ref) | ``\nabla×\nabla×v - ω^2 ε v = b`` | permittivity ``ε`` |
| [`AcousticHelmholtz`](@ref) | ``-\nabla·(ρ^{-1}\nabla v) - ω^2 κ^{-1} v = b``, with mass density ``ρ`` | compressibility ``κ^{-1}``, relative to the background fluid |
| [`Elasticity2D`](@ref) | ``-\nabla·τ(v) - ω^2 ρ v = b``, with plane stress ``τ`` | fraction of stiff material |

## Resonances

A resonance, or mode, is a solution ``u`` without a source,

```math
K u = ω_0^2 M u, \qquad ω_0 = ω_r - iΓ, \qquad Q = \frac{\operatorname{Re} ω_0}{-2 \operatorname{Im} ω_0} = \frac{ω_r}{2Γ}.
```

Radiation and absorption make ``ω_0`` complex, with ``Γ > 0`` for a leaky mode in this sign convention. ``Γ`` is the
half-width of the resonance: its Lorentzian peak has a full width at half maximum of ``2Γ = ω_r/Q``.
[`resonance`](@ref) computes the mode nearest a given frequency and [`quality_factor`](@ref) its ``Q``.

## Local density of states

The figure of merit is

```math
\mathrm{LDOS}(ω) = \operatorname{Im}\left(b^† A(ω)^{-1} b\right) = \operatorname{Im}(b^† v),
```

which is proportional to the time-averaged power that the point source ``b`` delivers to the field, radiated and absorbed
[1, 2]. [`CavityProblem`](@ref) divides it by the LDOS of the same source in vacuum. The reported value is therefore an
enhancement factor (the Purcell factor of the source) and does not depend on how ``b`` is normalized.

Close to an isolated resonance and for a real source,

```math
A(ω)^{-1} ≈ \frac{u u^T}{(ω_0^2 - ω^2)\, u^T M u}
\quad\Longrightarrow\quad
\mathrm{LDOS}(ω_r) ≈ \frac{Q}{ω_r^2} \operatorname{Re} \frac{(b^T u)^2}{u^T M u} \;∝\; \frac{Q}{V},
```

with ``V`` the mode volume at the source. Maximizing the LDOS maximizes ``Q/V``.

### Gradient

Because ``A = A^T``, the adjoint field for a real source is ``v`` itself, and

```math
δ\,\mathrm{LDOS} = -\operatorname{Im}\left(v^T\, δA\, v\right).
```

One factorization of ``A`` gives the LDOS and its derivative with respect to every node. A complex source needs one more
back-substitution. For ``M = \operatorname{diag}(ε)`` and fixed ``K`` this is
``δ\,\mathrm{LDOS} = \operatorname{Im}(ω^2 \sum_i v_i^2\, δε_i)``.

### Why sharp resonances are difficult

A detuning of one half-width, ``Γ = ω_r/2Q``, halves the LDOS. At ``Q = 10^5`` that is a relative shift of 0.0005 %, smaller than the
shift caused by almost any change of the design. As a function of the design, the LDOS then has a narrow ridge along
``\operatorname{Re} ω_0 = ω``, and gradient ascent is limited to steps as short as the ridge is wide. The method of the
Optics Express paper [3] solves an eigenproblem at each step, evaluates the LDOS at the resonance and constrains its
frequency. This package replaces the eigenproblem and the constraint by the
[pole-matched objective](algorithms.md#Pole-matched-objective) and [ridge following](algorithms.md#Retraction).

## Discretization and boundaries

- **Grid.** [`PolarGrid`](@ref) and [`RadialGrid`](@ref) use polar coordinates, and [`CylindricalGrid`](@ref) uses `(r, z)`. `Grid(map, L)` uses
  coordinates of your own. [`Grid`](@ref) is uniform and Cartesian, with ``N = \mathrm{round}((L + 2d)\,\mathtt{resolution})`` interior nodes per axis,
  spacing ``h = (L + 2d)/(N+1)`` and Dirichlet walls behind the absorbing layers of thickness ``d``. With `fine_box` this spacing holds
  only around the design and grows outside.
- **Operators.** Scalar equations use second-order finite differences. `Maxwell3D` uses a Yee grid [4] with the components of
  ``\mathbf{E}`` on the edges. `Elasticity2D` uses bilinear finite elements with a lumped mass matrix.
- **Wave speed.** On a grid waves are slightly too slow. All equations but `Elasticity2D` compensate for it, `ScalarHelmholtz` and
  `Maxwell3D` by using ``ε(1 - cε)`` for ``ε``, with ``c = ω^2h^2/12``, ``ω^2h^2/16`` and ``ω^2h^2/20`` in 1D, 2D and 3D for square
  pixels. This stands in for a finer grid: it is exact only at the target frequency, and with fewer than 6 pixels per wavelength
  inside the material it can make ``Q`` less accurate. `correct_wave_speed = false` turns it off.
- **Pixels cut by a surface.** A field along the surface sees the mean ``\langle ε\rangle``, a field across it
  ``1/\langle 1/ε\rangle``. ``E_z`` in 2D and light in 1D always run along it. For ``H_z``, sound and 3D light, designs use the tensor
  that has both, as Meep does. In `Elasticity2D` a pull along the surface feels the mean modulus and every other strain
  the harmonic mean ``1/\langle 1/E\rangle``.
- **Check the resolution.** On a coarse grid an optimizer can exploit the grid's errors, most of all with a high index, in 3D and for ``H_z``.
  Start with about 12 pixels per wavelength inside the material (``\mathtt{resolution}/\sqrt{ε}`` at ``λ = 1``), and quote the
  LDOS of the final design on a finer grid. The higher the Q, the finer it must be. The resonance shifts there, so look for the
  strongest one within some 10 % of the target. Three 3D Maxwell cavities with ``ε = 6``, 1.2 wavelengths wide and optimized at
  resolution 16, kept 87, 87 and 101 % of their LDOS at resolution 32. If a design loses much,
  [finish it on the finer grid](tutorials/tasks.md#Finishing-on-a-finer-grid).
- **Absorbing layer.** A perfectly matched layer (PML) surrounds the domain: coordinate stretching ``s = 1 + iσ/ω_\mathrm{pml}``
  [5], written as anisotropic material tensors in 3D Maxwell [6]. The profile is quadratic, with ``σ_0 = -3\ln R / 4d^3``. The
  defaults are ``d = 0.5`` and a round-trip power reflection ``R = 10^{-8}``.
- **Fixed PML frequency.** The stretch is evaluated at ``ω_\mathrm{pml}``, normally the target frequency, so that ``K`` does not
  depend on ``ω`` and the resonance problem is a linear eigenproblem in ``ω^2``. The absorption is therefore designed for
  frequencies close to ``ω_\mathrm{pml}``.

## Design parameterization

The design variables are ``p ∈ [0,1]^n``, one per symmetry orbit of the nodes in the design region. [`DesignRegion`](@ref)
maps them to the material:

```math
\tilde ρ = F S p, \qquad
\hat ρ = P_β(\tilde ρ), \qquad
ε = ε_{\min} + (ε_{\max} - ε_{\min})\, \hat ρ .
```

``S`` copies each variable to its orbit. ``F`` is a conic filter whose radius sets the length scale. ``P_β`` is a projection toward 0 or 1.
See [Filter and projection](algorithms.md#Filter-and-projection). The optimization problem is

```math
\max_{p ∈ [0,1]^n} \; \log \mathrm{LDOS}(ω), \qquad ε = ε(p),
```

for gray designs with [`optimize_gray`](@ref), and in the limit ``β → ∞`` with [`optimize_binary`](@ref).

## Units

The equations are scale invariant. With ``c = 1`` and ``ω = 2π``, the unit of length is the vacuum wavelength, which is the
convention of all examples. For a vacuum wavelength ``λ``, ``ω = 2π/λ``, and `resolution` is the number of nodes per unit length.

For example, with ``ω = 2π`` and a wavelength of 1.55 μm, `filter_radius = 0.1` is 155 nm, and `resolution = 30` is a node spacing of
52 nm, or 12 nodes per wavelength in a medium with ``ε = 6``.

In acoustics the unit of speed is the speed of sound in the background fluid. In elasticity it follows from the modulus and
density supplied by the user.

Material loss is a positive imaginary part of ``ε``. A mode with a fraction ``φ`` of its energy in a material of
``Q_\mathrm{mat} = \operatorname{Re} ε/\operatorname{Im} ε`` has an absorption-limited ``Q ≈ Q_\mathrm{mat}/φ``.

## Scope and limitations

- **Local optimization.** The optimizers return local optima that depend on the start. [`ldos_bound`](@ref) measures the distance
  to an upper bound.
- **Problem size.** Factorization time and memory grow quickly in 3D; about 140 000 reduced unknowns is a practical limit on
  one machine. Time-domain codes such as [Meep](https://meep.readthedocs.io) handle larger domains, but their run time grows with
  ``Q``.
- **Materials.** Isotropic, linear, nonmagnetic and nondispersive: ``ε`` does not depend on ``ω``.
- **Boundaries.** Open (PML) on all sides. There are no periodic or Bloch boundaries.
- **Discretization error.** The equations are solved accurately on the grid, but the grid itself shifts the resonance. At 15 nodes per wavelength
  the frequency is off by a few percent. Use `resolution = 30` or more for final designs, and check convergence.

## References

1. L. Novotny and B. Hecht, *Principles of Nano-Optics*, 2nd ed., Cambridge University Press (2012).
2. A. Taflove, A. Oskooi and S. G. Johnson, eds., *Advances in FDTD Computational Electrodynamics: Photonics and
   Nanotechnology*, Artech House (2013), chapter 4.
3. G. Shaker, B. Martinez de Aguirre Jokisch, P. Chao and S. G. Johnson, "Eigenvalue-accelerated LDOS optimization of
   high-Q optical resonances," [*Opt. Express* **34**, 7629 (2026)](https://doi.org/10.1364/OE.585517).
4. K. S. Yee, "Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media,"
   [*IEEE Trans. Antennas Propag.* **14**, 302 (1966)](https://doi.org/10.1109/TAP.1966.1138693).
5. W. C. Chew and W. H. Weedon, "A 3D perfectly matched medium from modified Maxwell's equations with stretched
   coordinates," [*Microw. Opt. Technol. Lett.* **7**, 599 (1994)](https://doi.org/10.1002/mop.4650071304).
6. Z. S. Sacks, D. M. Kingsland, R. Lee and J.-F. Lee, "A perfectly matched anisotropic absorber for use as an absorbing
   boundary condition," [*IEEE Trans. Antennas Propag.* **43**, 1460 (1995)](https://doi.org/10.1109/8.477075).
