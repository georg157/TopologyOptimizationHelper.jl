# The method

Why high-quality cavities are hard to optimize, and how this package does it.

## The score: how strongly a source radiates

Put a point source inside a structure and drive it at frequency ``ω``. The field solves

```math
A(ω)\,v = b, \qquad A(ω) = K - ω^2 M(ε),
```

where ``ε`` is the material and ``b`` the source. The *local density of states*,
``\mathrm{LDOS} = \operatorname{Im}(b^† v)``, is the power the source gives off. When one sharp resonance
dominates, the LDOS is proportional to ``Q/V``: how long the wave stays, divided by how much space it takes.
One number measures both, so maximizing it gives a good cavity. And because ``A`` equals its transpose, the
field ``v`` also gives the gradient with respect to every pixel.

## The problem: a knife edge

At ``Q = 10^5`` the response halves if the resonance moves by 0.0005 % in frequency. Almost any change to the
design moves it further. The landscape is a knife edge: high along the top, with a cliff on each side. An
ordinary optimizer either steps off, or takes steps so small that nothing happens.

The first paper solves this with an eigensolver: find the resonance at every step, evaluate the LDOS there,
and hold its frequency with a constraint. This package now does it without either.

## The approach

**Find the resonance for free.** One factorization of ``A(ω)`` is needed anyway. Two more solves with it
estimate the complex frequency ``\hat ω_0`` of the resonance that the source excites:

```math
\hat ω_0^2 = ω^2 + \frac{x^T M x}{x^T M y}, \qquad x = A^{-1} b, \quad y = A^{-1} M x .
```

A third gives its exact derivative.

**Look through a window of the right width.** The LDOS at the complex frequency ``ω + iW`` is the LDOS averaged
over a window of width ``W``. Choose ``W = |\hat ω_0 - ω|``, the distance to the target. Far away the window is
wide, the landscape is gentle and the resonance is pulled in. On target it is as narrow as the resonance
itself.

**Follow the ridge.** Once the resonance reaches the target, move only along directions that keep
``\operatorname{Re} \hat ω_0 = ω`` to first order, then correct what is left with a step of Newton's method.
Now long steps are possible, because they go along the edge and not over it.

**Sharpen to solid or empty.** The design starts gray. Its edges are sharpened in stages until it is exactly
binary, with *subpixel smoothing*: a pixel cut by an edge takes the average of both sides, so moving the edge
still changes the score smoothly. A stage ends when progress in its second half is three times slower than in
its first. While it helps, the search goes back to gray and tries again.

**Solve less.** Only the design changes between steps. Everything it cannot touch (air, absorbing layer) is
eliminated once at the start, which leaves about a tenth of the unknowns in 3D.

## What you give up

- **It finds a good design, not the best one.** Another start gives another cavity. [`ldos_bound`](@ref) says how
  far from a limit you are.
- **Memory limits the size.** Factorizations are what make sharp resonances easy, but they grow quickly in 3D:
  about 140 000 reduced unknowns is a practical limit on one machine. Time-domain codes such as Meep
  handle larger boxes, but slow down as ``Q`` grows.

## Does it get the physics right?

Every gradient is compared with finite differences in the tests. The frequency and Q of a ring resonator agree
with [Meep](https://meep.readthedocs.io), an independent code, to 0.01 % and 0.15 %
([table](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/benchmark)).

## Read more

The papers are on the [About](about.md) page. The averaged LDOS is due to Liang and Johnson (Optics Express 21,
30812, 2013). Each layer of the code has a
[README](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/src) with the details and
measurements, and [What did not work](notes.md) lists the ideas that were tried and dropped.
