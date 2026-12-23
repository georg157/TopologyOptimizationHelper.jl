# Internal functions

These names are not exported and may change. Import them from their layer, for example
`using TopologyOptimizationHelper.Solve: source_pole`. Each layer uses only the ones above it.

## Grids
```@autodocs
Modules = [TopologyOptimizationHelper.Grids]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Waves
```@autodocs
Modules = [TopologyOptimizationHelper.Waves]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Design
```@autodocs
Modules = [TopologyOptimizationHelper.Design]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Design.SSP
```@autodocs
Modules = [TopologyOptimizationHelper.Design.SSP]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Solve
```@autodocs
Modules = [TopologyOptimizationHelper.Solve]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Optimize
```@autodocs
Modules = [TopologyOptimizationHelper.Optimize]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```

## Bounds
```@autodocs
Modules = [TopologyOptimizationHelper.Bounds]
Filter = t -> !(nameof(t) in names(TopologyOptimizationHelper))
```
