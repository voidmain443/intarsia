# API reference

Every subpackage has a page with all public names. Most work starts at the root, `import intarsia as ia`,
which loads the rest when it is needed.

| At the root | Lives in |
|---|---|
| `ia.EventLog`, `ia.Trace`, `ia.Roles`, `ia.Table`, `ia.concat`, `ia.piece`, `ia.pipeline`, `ia.Result` and the errors (`ia.OptionError`, `ia.SearchBudgetError`, …) |
| `ia.MissingActivityWarning`, `ia.warn_missing_activities`, `ia.ignore_missing_activities`, `ia.count_noun` | [intarsia.core](core.md) | [intarsia.core](core.md) |
| `ia.DFG`, `ia.PetriNet`, `ia.ProcessTree`, `ia.HeuristicsNet`, `ia.BPMN`, `ia.seq`, `ia.xor`, `ia.par`, `ia.loop`, `ia.tau` | [intarsia.models](models.md) |
| `ia.as_log` | [intarsia.interop](interop.md) |
| `ia.read`, `ia.write`, and one pair each for CSV, JSON Lines, Parquet and XES, such as `ia.read_csv` and `ia.write_csv` | [intarsia.io](io.md) |
| `ia.theme`, `ia.set_theme` | [intarsia.viz](viz.md) |

**The log**

```{toctree}
:maxdepth: 1

core
interop
io
datasets
prep
filters
stats
org
```

**Models**

```{toctree}
:maxdepth: 1

models
discover
convert
conform
```

**Experiments**

```{toctree}
:maxdepth: 1

experiment
simulate
predict
```

**Object-centric logs**

```{toctree}
:maxdepth: 1

ocel
```

**Pictures**

```{toctree}
:maxdepth: 1

plot
viz
layout
```

**Tests**

```{toctree}
:maxdepth: 1

testing
```
