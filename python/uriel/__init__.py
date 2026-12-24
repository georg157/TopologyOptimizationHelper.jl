"""Topology optimization of resonant cavities: a Python interface to Uriel.jl.

The names are those of the Julia package. Greek keyword arguments are spelled out:
``eps_max`` for ε_max, ``omega_pml`` for ω_pml. Fields are NumPy arrays indexed ``[ix, iy, iz]``.
The manual is at https://georg157.github.io/Uriel.jl/.
"""

from dataclasses import dataclass

import numpy as np
from juliacall import Main as jl

jl.seval("import Uriel")
_U = jl.Uriel
_to_julia = jl.seval("x -> Array(x)")
_to_symbols = jl.seval("x -> Tuple(Symbol(s) for s in x)")
# a Python callback, called with plain numbers, whose answer Julia needs as a given type
_callback = jl.seval("(f, T) -> (x...) -> PythonCall.pyconvert(T, f(x...))")

__all__ = [
    "Grid", "PolarGrid", "RadialGrid", "CylindricalGrid", "center", "box_mask", "ball_mask", "annulus_mask",
    "cylinder_mask",
    "point_source", "dipole_source", "point_force",
    "ScalarHelmholtz", "TEHelmholtz", "Maxwell3D", "AcousticHelmholtz", "Elasticity2D",
    "DesignRegion", "TanhProjection", "permittivity",
    "CavityProblem", "CavityResult", "Resonance", "optimize_binary", "optimize_gray",
    "ldos", "resonance", "quality_factor", "ldos_bound", "set_linear_solver", "jl",
]  # fmt: skip


# ---------------------------------------------------------------- conversions


def _array(x):
    """A NumPy copy of a Julia array."""
    return np.array(_to_julia(x).to_numpy())


def _vector(x, dtype):
    """A Julia vector. Arrays on the grid are flattened in Julia's order, first axis fastest."""
    return _to_julia(np.asarray(x, dtype=dtype).reshape(-1, order="F"))


def _mask(x):
    return _to_julia(np.asarray(x, dtype=bool))


def _point(x):
    """A number in 1D, a tuple of numbers otherwise."""
    return float(x) if np.ndim(x) == 0 else tuple(float(v) for v in x)


def _given(**kwargs):
    """The keyword arguments that are not None, so that Julia's defaults apply to the rest."""
    return {k: v for k, v in kwargs.items() if v is not None}


class _Wrapper:
    """A Python object around a Julia one, which stays available as ``_jl``."""

    def __init__(self, julia_object):
        self._jl = julia_object

    def __repr__(self):
        return f"<uriel.{type(self).__name__}>"


# ---------------------------------------------------------------- grid, masks, sources


class Grid(_Wrapper):
    """Uniform grid with a perfectly matched layer (PML) on every side.

    size: length of the domain without the PML; a number in 1D, a tuple in 2D and 3D.
        With omega = 2*pi, lengths are in vacuum wavelengths.
    resolution: nodes per unit length.
    dpml: thickness of the PML.
    Rpml: round-trip power reflection the PML is designed for, at normal incidence.
    fine_box: size of a box around the center, a number or one length per axis, that keeps this resolution.
        Outside, the spacing grows until it is coarsening times as large. The design must lie inside.
    map: for coordinates of your own, the formula from them to a point in space, as Julia code in a string, such as
        "(r, t) -> (r * cos(t), r * sin(t))". size is then the length of each coordinate. fine_box does not apply.
    edges, center, rotations: only with map. What bounds each axis ("pml", "center" or "periodic"), the coordinates of the
        center, and N for a design with the symmetry "cN".
    """

    def __init__(self, size, *, resolution=20, dpml=0.5, Rpml=1e-8, fine_box=None, coarsening=2, map=None, edges=None,
                 center=None, rotations=1):
        if map is not None:
            if fine_box is not None:
                raise ValueError("fine_box does not work with a map")
            size = _point(size)
            edges = ("pml",) * len(size) if edges is None else edges
            self._wrap(_U.Grid(jl.seval(map), size, edges=_to_symbols(edges), resolution=resolution,
                               dpml=dpml, Rpml=Rpml, rotations=rotations, **_center(center)))
            return
        if edges is not None or center is not None or rotations != 1:
            raise ValueError("edges, center and rotations need a map")
        fine_box = None if fine_box is None else _point(fine_box)
        self._wrap(_U.Grid(_point(size), resolution=resolution, dpml=dpml, Rpml=Rpml, fine_box=fine_box,
                           coarsening=coarsening))

    def _wrap(self, julia_object):
        super().__init__(julia_object)
        self.shape = tuple(int(n) for n in self._jl.n)

    def __repr__(self):
        return f"<uriel.{type(self).__name__} {' x '.join(map(str, self.shape))}>"

    def coordinates(self):
        """The node coordinates along each axis; the PML starts at 0 and at the domain's length."""
        return tuple(_array(x) for x in _U.Grids.coordinates(self._jl))


class PolarGrid(Grid):
    """Polar grid of the disc r < R in 2D, surrounded by a PML. Points are (r, phi).

    The keyword arguments are those of Grid; resolution counts nodes along r and along the circle r = R.
    rotations: N, for a design with the symmetry "cN".
    """

    def __init__(self, R, *, resolution=20, dpml=0.5, Rpml=1e-8, rotations=1):
        self._wrap(_U.PolarGrid(R, resolution=resolution, dpml=dpml, Rpml=Rpml, rotations=rotations))


class RadialGrid(Grid):
    """The PolarGrid for structures and fields that depend on r alone: a 1D grid of rings."""

    def __init__(self, R, *, resolution=20, dpml=0.5, Rpml=1e-8):
        self._wrap(_U.RadialGrid(R, resolution=resolution, dpml=dpml, Rpml=Rpml))


class CylindricalGrid(Grid):
    """Grid of the cylinder r < R, 0 < z < H for 3D structures that are circularly symmetric around z. Points are (r, z)."""

    def __init__(self, R, H, *, resolution=20, dpml=0.5, Rpml=1e-8):
        self._wrap(_U.CylindricalGrid(R, H, resolution=resolution, dpml=dpml, Rpml=Rpml))


def center(grid):
    """Coordinates of the center of the grid."""
    return tuple(float(x) for x in _U.center(grid._jl))


def _center(c):
    return _given(center=None if c is None else _point(c))


def box_mask(grid, size, *, center=None):
    """Marks the nodes strictly inside a box. size: a number, or one length per axis."""
    return _array(_U.box_mask(grid._jl, _point(size), **_center(center)))


def ball_mask(grid, radius, *, center=None):
    """Marks the nodes strictly inside a ball (a disk in 2D, an interval in 1D)."""
    return _array(_U.ball_mask(grid._jl, radius, **_center(center)))


def annulus_mask(grid, r_inner, r_outer, *, center=None):
    """Marks the nodes at a distance r_inner <= r < r_outer from center."""
    return _array(_U.annulus_mask(grid._jl, r_inner, r_outer, **_center(center)))


def cylinder_mask(grid, radius, height, *, center=None):
    """Marks the nodes strictly inside a cylinder along z, on a 3D Grid or a CylindricalGrid."""
    return _array(_U.cylinder_mask(grid._jl, radius, height, **_center(center)))


def point_source(grid, point, *, amplitude=1.0):
    """Point source at the coordinates `point`, as a vector."""
    return _array(_U.point_source(grid._jl, _point(point), amplitude=amplitude))


def dipole_source(physics, point, axis):
    """Unit electric dipole for Maxwell3D, polarized along axis "x", "y" or "z"."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f'axis must be "x", "y" or "z", got {axis!r}')
    return _array(_U.dipole_source(physics._jl, _point(point), "xyz".index(axis) + 1))


def point_force(grid, point, direction):
    """Unit point force for Elasticity2D, along the vector `direction`."""
    return _array(_U.point_force(grid._jl, _point(point), _point(direction)))


# ---------------------------------------------------------------- wave equations


class _Physics(_Wrapper):
    def __init__(self, grid, julia_type, **kwargs):
        super().__init__(julia_type(grid._jl, **kwargs))
        self.grid = grid


class ScalarHelmholtz(_Physics):
    """Scalar waves: E_z in 2D, normal incidence on layers in 1D.

    omega_pml: frequency of the PML.
    correct_wave_speed: waves on the grid are slightly too slow; True compensates for it.
    """

    def __init__(self, grid, *, omega_pml, correct_wave_speed=True):
        kwargs = {"ω_pml": omega_pml, "correct_wave_speed": correct_wave_speed}
        super().__init__(grid, _U.ScalarHelmholtz, **kwargs)


class TEHelmholtz(_Physics):
    """The H_z polarization in 2D. A point source is a magnetic dipole. Arguments as in ScalarHelmholtz."""

    def __init__(self, grid, *, omega_pml, correct_wave_speed=True):
        kwargs = {"ω_pml": omega_pml, "correct_wave_speed": correct_wave_speed}
        super().__init__(grid, _U.TEHelmholtz, **kwargs)


class Maxwell3D(_Physics):
    """Full-vector Maxwell equations in 3D. Sources: dipole_source. Arguments as in ScalarHelmholtz.

    azimuthal_order: on a CylindricalGrid only, 0 for a dipole along the axis "z" and 1 for one along "x".
    """

    def __init__(self, grid, *, omega_pml, correct_wave_speed=True, azimuthal_order=None):
        kwargs = {"ω_pml": omega_pml, "correct_wave_speed": correct_wave_speed}
        kwargs.update(_given(azimuthal_order=azimuthal_order))
        super().__init__(grid, _U.Maxwell3D, **kwargs)


class AcousticHelmholtz(_Physics):
    """Pressure acoustics, relative to a background fluid with density and bulk modulus 1.

    The material field is the compressibility: use eps_max = 1 / kappa_solid in DesignRegion.
    """

    def __init__(self, grid, *, omega_pml, rho_solid, kappa_solid, correct_wave_speed=True):
        kwargs = {"ω_pml": omega_pml, "ρ_solid": rho_solid, "κ_solid": kappa_solid}
        kwargs["correct_wave_speed"] = correct_wave_speed
        super().__init__(grid, _U.AcousticHelmholtz, **kwargs)


class Elasticity2D(_Physics):
    """Plane-stress elasticity in 2D. Sources: point_force.

    modulus, density: the values (soft, stiff) of Young's modulus and of the density at
        material fields 0 and 1, interpolated linearly in between.
    nu: Poisson's ratio.
    """

    def __init__(self, grid, *, omega_pml, modulus, density, nu=0.3):
        line = jl.seval("(a, b) -> (x -> a + (b - a) * x, x -> (b - a) + 0 * x)")
        kwargs = {"ω_pml": omega_pml, "ν": nu}
        kwargs.update(modulus=line(*map(float, modulus)), density=line(*map(float, density)))
        super().__init__(grid, _U.Elasticity2D, **kwargs)


# ---------------------------------------------------------------- designs


class TanhProjection(_Wrapper):
    """Smoothed step that pushes the filtered density toward 0 or 1. beta: steepness; eta: threshold."""

    def __init__(self, beta, eta=0.5):
        super().__init__(_U.TanhProjection(float(beta), float(eta)))
        self.beta, self.eta = float(beta), float(eta)


class DesignRegion(_Wrapper):
    """The nodes that may change, and the map from design variables in [0, 1] to the permittivity.

    len(design) is the number of design variables.

    mask: the design nodes, a Boolean array of grid.shape.
    eps_background: permittivity outside the design, a number or an array of grid.shape.
    eps_min, eps_max: the two materials. A positive imaginary part is loss.
    filter_radius: radius of the conic filter; 0 turns it off.
    projection: a TanhProjection, or None.
    symmetry: "mirror_x", "mirror_y", "mirror_z" ("mirror" in 1D), a rotation "c2", "c3", ..., or a tuple of them.
    fixed_solid, fixed_void: masks of nodes held at eps_max or eps_min.
    """

    def __init__(self, grid, mask, *, eps_background=1, eps_min=1, eps_max=12, filter_radius=0,
                 projection=None, symmetry=(), fixed_solid=None, fixed_void=None):  # fmt: skip
        if np.ndim(eps_background) == 0:
            background = complex(eps_background)
        else:
            if np.shape(eps_background) != grid.shape:
                raise ValueError(f"eps_background has shape {np.shape(eps_background)}, the grid {grid.shape}")
            background = _vector(eps_background, complex)
        kwargs = {
            "ε_background": background,
            "ε_min": complex(eps_min),
            "ε_max": complex(eps_max),
            "filter_radius": filter_radius,
            "symmetry": _to_symbols((symmetry,) if isinstance(symmetry, str) else tuple(symmetry)),
        }
        kwargs.update(
            _given(
                projection=None if projection is None else projection._jl,
                fixed_solid=None if fixed_solid is None else _mask(fixed_solid),
                fixed_void=None if fixed_void is None else _mask(fixed_void),
            )
        )
        super().__init__(_U.DesignRegion(grid._jl, _mask(mask), **kwargs))
        self.grid = grid

    def __len__(self):
        return int(jl.length(self._jl))


def permittivity(design, p):
    """The permittivity for the design variables p, an array of grid.shape."""
    return _array(_U.permittivity(design._jl, _vector(p, float))).reshape(design.grid.shape, order="F")


# ---------------------------------------------------------------- optimization


class CavityProblem(_Wrapper):
    """Maximize the LDOS of `source` at the frequency omega.

    physics: a Grid, which selects ScalarHelmholtz, or one of the wave equations.
    normalize: divide the LDOS by that of the same source in vacuum.
    symmetry_reduction: solve only for fields with the source's symmetry, where the problem allows it.
    """

    def __init__(self, physics, design, source, omega, *, normalize=True, symmetry_reduction=True):
        source = np.asarray(source)
        source = _vector(source, complex if np.iscomplexobj(source) else float)
        super().__init__(
            _U.CavityProblem(physics._jl, design._jl, source, float(omega),
                             normalize=normalize, symmetry_reduction=symmetry_reduction)
        )  # fmt: skip
        self.design = design


@dataclass(frozen=True)
class Resonance:
    """A mode: complex frequency omega (negative imaginary part), field u, and whether it converged."""

    omega: complex
    u: np.ndarray
    converged: bool

    @property
    def Q(self):
        return quality_factor(self.omega)

    @classmethod
    def _from_julia(cls, r):
        return cls(complex(getattr(r, "ω")), _array(r.u), bool(r.converged))


@dataclass(frozen=True)
class CavityResult:
    """What the optimizers return.

    value: LDOS at the resonance frequency, relative to vacuum.
    Q: quality factor.
    eps: permittivity, an array of grid.shape.
    p: design variables; pass them as p0 to continue a run.
    resonance: the mode.
    constraint: relative detuning (Re omega_0 - omega) / omega.
    history: arrays "value", "omega" and "constraint", one entry per evaluation.
    evaluations: pole solves used.
    return_code: why the run ended, e.g. "MAXEVAL_REACHED".
    """

    value: float
    Q: float
    eps: np.ndarray
    p: np.ndarray
    resonance: Resonance
    constraint: float
    history: dict
    evaluations: int
    return_code: str

    def __repr__(self):
        return (
            f"CavityResult(value={self.value:.6g}, omega={self.resonance.omega:.8g}, "
            f"Q={self.Q:.6g}, {self.evaluations} evals, {self.return_code})"
        )

    @classmethod
    def _from_julia(cls, r):
        return cls(
            value=float(r.value),
            Q=float(r.Q),
            eps=_array(getattr(r, "ε")),
            p=_array(r.p),
            resonance=Resonance._from_julia(r.resonance),
            constraint=float(r.constraint),
            history={
                "value": _array(r.history.value),
                "omega": _array(getattr(r.history, "ω₀")),
                "constraint": _array(r.history.constraint),
            },
            evaluations=int(r.evaluations),
            return_code=str(r.return_code),
        )


def optimize_binary(problem, p0, *, maxeval=3000, verbose=False):
    """Maximizes the LDOS over binary designs, from the design variables p0. Needs filter_radius > 0.

    maxeval: budget in pole solves, each one matrix factorization.
    """
    r = _U.optimize_binary(problem._jl, _vector(p0, float), maxeval=int(maxeval), verbose=verbose)
    return CavityResult._from_julia(r)


def optimize_gray(problem, p0, *, maxeval=1000, leave=None, verbose=False):
    """Maximizes the LDOS over gray designs, at the design's own projection.

    leave: function leave(ldos, evaluations, resonant) -> bool that can end the run early.
    """
    leave = None if leave is None else _callback(leave, jl.Bool)
    r = _U.optimize_gray(
        problem._jl, _vector(p0, float), maxeval=int(maxeval), verbose=verbose, **_given(leave=leave)
    )
    return CavityResult._from_julia(r)


# ---------------------------------------------------------------- analysis


def ldos(physics, eps, omega, source):
    """Local density of states of `source` for the permittivity eps, not normalized to vacuum."""
    return float(_U.ldos(physics._jl, _vector(eps, complex), omega, _vector(source, complex)))


def resonance(physics, eps, omega_guess, *, x0=None, tol=1e-8):
    """The mode whose frequency is closest to omega_guess. x0: start vector, for example the source."""
    kwargs = _given(x0=None if x0 is None else _vector(x0, complex))
    r = _U.resonance(physics._jl, _vector(eps, complex), omega_guess, tol=tol, **kwargs)
    return Resonance._from_julia(r)


def quality_factor(omega):
    """Quality factor of a complex frequency or of a Resonance."""
    omega = omega.omega if isinstance(omega, Resonance) else omega
    return float(_U.quality_factor(complex(omega)))


def ldos_bound(problem, *, q_bandwidth=np.inf, clusters=1, symmetric=False):
    """Upper bound on the LDOS of every structure in the design region (ScalarHelmholtz only).

    Returns (bound, info); info has "design", "multipliers", "iterations" and "converged".
    """
    kwargs = {"symmetric": True} if symmetric else {}
    bound, info = _U.ldos_bound(problem._jl, q_bandwidth=float(q_bandwidth), clusters=int(clusters), **kwargs)
    return float(bound), {
        "design": _array(info.design),
        "multipliers": _array(info.multipliers),
        "iterations": int(info.iterations),
        "converged": bool(info.converged),
    }


def set_linear_solver(backend="umfpack", *, threads=None):
    """Selects "umfpack" (default) or "pardiso" (multithreaded, x86-64 Linux and Windows)."""
    _U.set_linear_solver_b(jl.Symbol(backend), **_given(threads=threads))
