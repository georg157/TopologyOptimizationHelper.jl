"""The wrapper gives the numbers of the Julia package, with the axes and types a Python user expects.

Each test runs the same problem through `uriel` and as plain Julia code. Grids have different lengths
per axis and sources sit off center, so a swapped axis or a wrong flattening order changes the result.
"""

import inspect

import numpy as np
import pytest
import uriel
from uriel import jl

omega = 2 * np.pi
jl.seval("using Uriel")
jl.seval("using Uriel.Grids: coordinates")


def julia(code):
    """The value of Julia code; arrays become NumPy arrays."""
    x = jl.seval(f"let ω = 2π\n{code}\nend")
    return np.array(jl.Array(x).to_numpy()) if hasattr(x, "to_numpy") else x


GRID = "grid = Grid((1.5, 1.0); resolution = 12)"
DESIGN = f"""{GRID}
design = DesignRegion(grid, box_mask(grid, (0.9, 0.5)); ε_max = 6 + 1e-2im, filter_radius = 0.15,
    projection = TanhProjection(8.0))
source = point_source(grid, (0.6, 0.4))
problem = CavityProblem(grid, design, source, ω)
p0 = collect(range(0.3, 0.7; length = length(design)))"""


@pytest.fixture(scope="module")
def grid():
    return uriel.Grid((1.5, 1.0), resolution=12)


@pytest.fixture(scope="module")
def design(grid):
    return uriel.DesignRegion(grid, uriel.box_mask(grid, (0.9, 0.5)), eps_max=6 + 1e-2j, filter_radius=0.15,
                              projection=uriel.TanhProjection(8))  # fmt: skip


@pytest.fixture(scope="module")
def problem(grid, design):
    return uriel.CavityProblem(grid, design, uriel.point_source(grid, (0.6, 0.4)), omega)


@pytest.fixture(scope="module")
def p0(design):
    return np.linspace(0.3, 0.7, len(design))


def test_every_exported_name_has_a_counterpart():
    renamed = {"set_linear_solver!": "set_linear_solver"}
    exported = {str(n) for n in jl.seval("names(Uriel)")} - {"Uriel"}
    assert {renamed.get(n, n) for n in exported} <= set(uriel.__all__)
    assert all(hasattr(uriel, n) for n in uriel.__all__)


def test_every_keyword_argument_has_a_counterpart():
    greek = {"ε": "eps", "ω": "omega", "ρ": "rho", "κ": "kappa", "ν": "nu"}
    keywords = jl.seval("n -> unique(string(k) for m in methods(getfield(Uriel, Symbol(n))) for k in Base.kwarg_decl(m))")
    for name in set(uriel.__all__) - {"CavityResult", "Resonance", "TanhProjection", "jl", "set_linear_solver"}:
        for k in map(str, keywords(name)):
            k = "".join(greek.get(c, c) for c in k)
            if not k.endswith("..."):
                assert k in inspect.signature(getattr(uriel, name)).parameters, f"{name}: {k}"


def test_grid_masks_and_sources(grid):
    assert grid.shape == (30, 24)
    assert [len(x) for x in grid.coordinates()] == [30, 24]
    assert uriel.center(grid) == pytest.approx((0.75, 0.5))
    x, y = np.meshgrid(*grid.coordinates(), indexing="ij")
    box = uriel.box_mask(grid, (0.9, 0.5))
    assert box.dtype == bool
    np.testing.assert_array_equal(box, (abs(x - 0.75) < 0.45) & (abs(y - 0.5) < 0.25))
    r = np.hypot(x - 0.6, y - 0.4)
    np.testing.assert_array_equal(uriel.ball_mask(grid, 0.3, center=(0.6, 0.4)), r < 0.3)
    ring = uriel.annulus_mask(grid, 0.1, 0.3, center=(0.6, 0.4))
    np.testing.assert_array_equal(ring, (r >= 0.1) & (r < 0.3))
    # the source's weights are centered on its point, along each axis
    b = uriel.point_source(grid, (0.6, 0.4), amplitude=2).reshape(grid.shape, order="F")
    assert b.sum() == pytest.approx(2)
    assert ((b * x).sum() / 2, (b * y).sum() / 2) == pytest.approx((0.6, 0.4))


def test_grid_from_a_map():
    polar = uriel.PolarGrid(0.6, resolution=10)
    custom = uriel.Grid((0.6, 2 * np.pi), map="(r, t) -> (r * cos(t), r * sin(t))", edges=("center", "periodic"), resolution=10)
    assert custom.shape == polar.shape
    np.testing.assert_array_equal(uriel.ball_mask(custom, 0.4), uriel.ball_mask(polar, 0.4))
    np.testing.assert_allclose(uriel.point_source(custom, (0.2, 1.0)), uriel.point_source(polar, (0.2, 1.0)))
    with pytest.raises(ValueError):
        uriel.Grid(1.0, edges=("pml",))


def test_permittivity(grid, design, p0):
    eps = uriel.permittivity(design, p0)
    assert eps.shape == grid.shape
    expected = julia(f"{DESIGN}\nreshape(permittivity(design, p0), size(grid))")
    np.testing.assert_allclose(eps, expected, rtol=1e-12)


def test_fixed_regions_background_and_symmetry(grid):
    solid, void = uriel.ball_mask(grid, 0.1), uriel.box_mask(grid, (0.2, 0.2), center=(0.45, 0.5))
    background = np.ones(grid.shape)
    background[:, 0] = 2
    background[0, :] = 3
    d = uriel.DesignRegion(grid, uriel.box_mask(grid, (0.9, 0.5)), eps_min=1.5, eps_max=4, eps_background=background,
                           fixed_solid=solid, fixed_void=void, symmetry="mirror_y")  # fmt: skip
    eps = uriel.permittivity(d, np.random.default_rng(0).random(len(d)))
    assert np.all(eps[solid] == 4) and np.all(eps[void & ~solid] == 1.5)
    assert eps[5, 0] == 2 and eps[0, 5] == 3
    inside = uriel.box_mask(grid, (0.9, 0.5))
    np.testing.assert_allclose(eps[inside], eps[:, ::-1][inside])
    with pytest.raises(ValueError, match="shape"):
        uriel.DesignRegion(grid, inside, eps_background=background.T)


def test_ldos_and_resonance(grid, design, p0):
    physics = uriel.ScalarHelmholtz(grid, omega_pml=omega)
    eps, source = uriel.permittivity(design, p0), uriel.point_source(grid, (0.6, 0.4))
    setup = f"{DESIGN}\nphysics = ScalarHelmholtz(grid; ω_pml = ω)\nε = permittivity(design, p0)"
    assert uriel.ldos(physics, eps, omega, source) == pytest.approx(julia(f"{setup}\nldos(physics, ε, ω, source)"), rel=1e-12)
    mode = uriel.resonance(physics, eps, omega)
    assert mode.converged
    assert mode.omega == pytest.approx(complex(julia(f"{setup}\nresonance(physics, ε, ω).ω")), rel=1e-12)
    assert mode.Q == pytest.approx(-mode.omega.real / 2 / mode.omega.imag) == uriel.quality_factor(mode)


@pytest.mark.parametrize("optimizer", ["optimize_gray", "optimize_binary"])
def test_optimizers(grid, problem, p0, optimizer):
    r = getattr(uriel, optimizer)(problem, p0, maxeval=20)
    expected = jl.seval(f"let ω = 2π\n{DESIGN}\n{optimizer}(problem, p0; maxeval = 20)\nend")
    assert r.value == pytest.approx(expected.value, rel=1e-9)
    assert r.evaluations == expected.evaluations
    assert r.return_code == str(expected.return_code)
    np.testing.assert_allclose(r.p, np.array(expected.p), atol=1e-9)
    assert r.eps.shape == grid.shape
    assert len(r.history["value"]) == len(r.history["omega"]) == len(expected.history.value)
    # the reported value is the LDOS at the resonance, relative to vacuum
    physics, b = uriel.ScalarHelmholtz(grid, omega_pml=omega), uriel.point_source(grid, (0.6, 0.4))
    vacuum = uriel.ldos(physics, np.ones(grid.shape), omega, b)
    at_resonance = uriel.ldos(physics, r.eps, r.resonance.omega.real, b)
    assert at_resonance / vacuum == pytest.approx(r.value, rel=1e-8)


def test_leave_callback(problem, p0):
    calls = []

    def leave(ldos, evaluations, resonant):
        calls.append((ldos, evaluations, resonant))
        return len(calls) == 3

    full, short = (uriel.optimize_gray(problem, p0, maxeval=60, leave=f) for f in (None, leave))
    assert len(calls) == 3
    assert isinstance(calls[0][0], float) and isinstance(calls[0][2], bool)
    assert short.evaluations < full.evaluations


def test_bound(problem, p0):
    bound, info = uriel.ldos_bound(problem, q_bandwidth=20)
    expected = julia(f"{DESIGN}\nldos_bound(problem; q_bandwidth = 20)[1]")
    assert bound == pytest.approx(expected, rel=1e-9)
    assert info["converged"] and info["design"].shape == p0.shape


def test_other_wave_equations(grid):
    eps = np.where(uriel.box_mask(grid, (0.9, 0.5)), 0.4, 1.0)
    source = uriel.point_source(grid, (0.6, 0.4))
    setup = f"{GRID}\nε = [m ? 0.4 : 1.0 for m in vec(box_mask(grid, (0.9, 0.5)))]\nb = point_source(grid, (0.6, 0.4))"
    uncorrected = uriel.ScalarHelmholtz(grid, omega_pml=omega, correct_wave_speed=False)
    expected = julia(f"{setup}\nldos(ScalarHelmholtz(grid; ω_pml = ω, correct_wave_speed = false), ε, ω, b)")
    assert uriel.ldos(uncorrected, eps, omega, source) == pytest.approx(expected, rel=1e-12)
    te = uriel.TEHelmholtz(grid, omega_pml=omega)
    assert uriel.ldos(te, eps, omega, source) == pytest.approx(julia(f"{setup}\nldos(TEHelmholtz(grid; ω_pml = ω), ε, ω, b)"), rel=1e-12)
    sound = uriel.AcousticHelmholtz(grid, omega_pml=omega, rho_solid=3, kappa_solid=2.5)
    expected = julia(f"{setup}\nldos(AcousticHelmholtz(grid; ω_pml = ω, ρ_solid = 3, κ_solid = 2.5), ε, ω, b)")
    assert uriel.ldos(sound, eps, omega, source) == pytest.approx(expected, rel=1e-12)
    plate = uriel.Elasticity2D(grid, omega_pml=omega, modulus=(0.02, 1), density=(0.15, 1))
    force = uriel.point_force(grid, (0.6, 0.4), (1, 2))
    expected = julia(f"""{setup}
        physics = Elasticity2D(grid; ω_pml = ω, modulus = (x -> 0.02 + 0.98x, x -> 0.98 + 0 * x),
            density = (x -> 0.15 + 0.85x, x -> 0.85 + 0 * x))
        ldos(physics, ε, ω, point_force(grid, (0.6, 0.4), (1, 2)))""")
    assert uriel.ldos(plate, eps, omega, force) == pytest.approx(expected, rel=1e-12)
    # and through the optimizer, which also uses the derivatives
    d = uriel.DesignRegion(grid, uriel.box_mask(grid, (0.9, 0.5)), eps_min=0, eps_max=1, filter_radius=0.15)
    r = uriel.optimize_gray(uriel.CavityProblem(plate, d, force, omega), np.full(len(d), 0.5), maxeval=10)
    assert r.value > r.history["value"][0]


def test_maxwell():
    grid = uriel.Grid((0.6, 0.5, 0.4), resolution=6, dpml=0.4)
    physics = uriel.Maxwell3D(grid, omega_pml=omega)
    eps = np.where(uriel.box_mask(grid, (0.4, 0.3, 0.2)), 4.0, 1.0)
    value = uriel.ldos(physics, eps, omega, uriel.dipole_source(physics, (0.3, 0.2, 0.2), "y"))
    expected = julia("""grid = Grid((0.6, 0.5, 0.4); resolution = 6, dpml = 0.4)
        physics = Maxwell3D(grid; ω_pml = ω)
        ε = [m ? 4.0 : 1.0 for m in vec(box_mask(grid, (0.4, 0.3, 0.2)))]
        ldos(physics, ε, ω, dipole_source(physics, (0.3, 0.2, 0.2), 2))""")
    assert value == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="axis"):
        uriel.dipole_source(physics, (0.3, 0.2, 0.2), 2)


def test_one_dimension():
    grid = uriel.Grid(2.0, resolution=20)
    d = uriel.DesignRegion(grid, uriel.box_mask(grid, 1.0), eps_max=6 + 1e-2j, symmetry="mirror")
    problem = uriel.CavityProblem(grid, d, uriel.point_source(grid, 1.0), omega)
    r = uriel.optimize_gray(problem, np.full(len(d), 0.5), maxeval=30)
    assert r.value > 1 and r.eps.shape == grid.shape


def test_julia_errors_reach_python(grid):
    with pytest.raises(Exception, match="design mask is empty"):
        uriel.DesignRegion(grid, np.zeros(grid.shape, bool))
    with pytest.raises(Exception, match="unknown linear solver"):
        uriel.set_linear_solver("nonsense")


def test_fine_box():
    grid, fine = uriel.Grid((1.6, 1.6), resolution=12), uriel.Grid((1.6, 1.6), resolution=12, fine_box=1.0)
    assert fine.shape < grid.shape
    assert uriel.box_mask(fine, 0.9).sum() == uriel.box_mask(grid, 0.9).sum()


def test_polar_grids():
    polar, radial = uriel.PolarGrid(0.9, resolution=12), uriel.RadialGrid(0.9, resolution=12)
    assert polar.shape == (17, 68) and radial.shape == (17,)
    for grid in (polar, radial):
        assert uriel.ball_mask(grid, 0.5).shape == grid.shape
        assert uriel.point_source(grid, uriel.center(grid)).size == np.prod(grid.shape)
    disc = uriel.PolarGrid(0.9, resolution=12, rotations=5)
    wedges = uriel.DesignRegion(disc, uriel.ball_mask(disc, 0.5), eps_max=6, symmetry="c5")
    assert len(wedges) == uriel.ball_mask(disc, 0.5).sum() / 5


def test_cylindrical_grid():
    grid = uriel.CylindricalGrid(0.6, 1.0, resolution=8)
    mask = uriel.cylinder_mask(grid, 0.45, 0.6)
    assert mask.shape == grid.shape
    for order, axis in ((0, "z"), (1, "x")):
        physics = uriel.Maxwell3D(grid, omega_pml=2 * np.pi, azimuthal_order=order)
        design = uriel.DesignRegion(grid, mask, eps_max=6, filter_radius=0.2)
        dipole = uriel.dipole_source(physics, uriel.center(grid), axis)
        problem = uriel.CavityProblem(physics, design, dipole, 2 * np.pi)
        assert uriel.optimize_binary(problem, np.full(len(design), 0.5), maxeval=20).value > 0
