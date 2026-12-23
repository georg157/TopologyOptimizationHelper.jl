# Internal functions

These names are not exported and may change. Import them from their layer, for example
`using Uriel.Solve: source_pole`. Each layer uses only the ones above it.

## Grids
```@autodocs
Modules = [Uriel.Grids]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Waves
```@autodocs
Modules = [Uriel.Waves]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Design
```@autodocs
Modules = [Uriel.Design]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Design.SSP
```@autodocs
Modules = [Uriel.Design.SSP]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Solve
```@autodocs
Modules = [Uriel.Solve]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Optimize
```@autodocs
Modules = [Uriel.Optimize]
Filter = t -> !(nameof(t) in names(Uriel))
```

## Bounds
```@autodocs
Modules = [Uriel.Bounds]
Filter = t -> !(nameof(t) in names(Uriel))
```
