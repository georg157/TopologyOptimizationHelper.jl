# TopologyOptimizationHelper.jl

**Design structures that trap waves.** Give it a region of space, two materials and a frequency. It
decides, pixel by pixel, where the material should go so that a wave of that frequency stays trapped as
long and as tightly as possible.

![An optimized cavity and the field it traps](assets/cavity.png)

*Left: a cavity found from random noise, solid (dark) or empty everywhere. Right: the light it traps
around an emitter at its centre. The design region is 3 × 3 wavelengths, with permittivity 6.*

## Why

Lasers, single-photon sources, sensors and mechanical resonators are all built around a *cavity*: a
structure in which a wave rings for a long time. Good ones are hard to invent by hand. Here every pixel is
a free choice and the computer makes thousands of them at once, using the exact gradient of how well the
cavity works.

## What you can do

- Trap light in 1D, 2D or 3D, sound, or vibrations.
- Set the smallest feature size, impose symmetry, and keep regions solid or empty.
- Get designs that are solid or empty, not gray, with no schedule to tune.
- Compute how good *any* structure in the region could be, and compare.

## Where to go

- [Get started](tutorial.md): your first cavity in three steps.
- [How to ...](howto.md): recipes for common tasks.
- [The method](method.md): why it works.
- [Function reference](reference.md): every function.
- [About](about.md): the papers and the author.

The code is on [GitHub](https://github.com/georg157/TopologyOptimizationHelper.jl), under the MIT license.
