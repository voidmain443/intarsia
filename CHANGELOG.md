# Changelog

The format follows *Keep a Changelog*, and versions follow *Semantic Versioning*. Before version 1.0 a
minor version may change names and options.

## Unreleased

This will be version 0.1.0, the first release.

### Added

- **Event log** (`intarsia.core`): an immutable, columnar `EventLog` that keeps the column names of the user;
  `Table` for results, whose columns know their units and print as `4d 16h` or `12.5%`; pieces and
  pipelines with `|`; a warning with a suggestion when an activity name does not occur in the log.
- **Models** (`intarsia.models`): directly-follows graph, Petri net, process tree, heuristics net, BPMN.
- **Data** (`intarsia.interop`, `intarsia.io`): pandas, polars, Arrow, DuckDB, CSV, JSON Lines, Parquet, XES,
  PNML, PTML and BPMN 2.0; wide tables, status histories, paths with counts, transition tables. Writers can
  be the last step of a pipeline.
- **Preparation and filters** (`intarsia.prep`, `intarsia.filters`): sessions, lifecycle pairs, relabeling,
  features, pseudonyms; filters by variant, activity, pattern, time, attribute and length.
- **Statistics** (`intarsia.stats`, `intarsia.org`): funnels, bottlenecks, waiting and service times, rework,
  variants, load over time; handovers, roles, workload.
- **Pictures** (`intarsia.plot`, `intarsia.viz`, `intarsia.layout`): process maps, difference maps, BPMN, Petri nets,
  process trees, networks, interactive pages, animations and fifteen charts, every one a step of a pipeline;
  `ia.plot.save` for all of them; light, dark and paper themes; an own layout engine and SVG renderer.
  PNG, PDF and charts draw Korean and other scripts with any installed font that has the characters. If none
  has a character, install one that does and restart Python; matplotlib's font cache can stay.
- **Discovery and conversion** (`intarsia.discover`, `intarsia.convert`): alpha, alpha+, heuristics and
  inductive miners, footprints; conversions between the models.
- **Conformance** (`intarsia.conform`): alignments, token replay, fitness, precision, generalization,
  simplicity, soundness, temporal profiles, footprints and rules. Precision follows the prefixes of the log or
  its alignments; a search that exceeds its budget stops early and says what to try.
- **Simulation** (`intarsia.simulate`, `intarsia.datasets`): processes with probabilities, times, resources and
  calendars; scenarios with common random numbers; simulated A/B tests; twins learned from a log; noise,
  drift and random trees; ready-made logs.
- **Experiments** (`intarsia.experiment`): A/B tests with the case as unit, funnels and process graphs
  compared, segments, sample size and power, parameter grids with caching and parallel runs. A run that starts
  no worker processes leaves `multiprocessing.set_start_method` to the program.
- **Prediction** (`intarsia.predict`): prefixes, encoders, targets, splits by time, baselines, transition
  systems, linear models, estimators of scikit-learn.
- **Object-centric logs** (`intarsia.ocel`): OCEL 2.0 files, flattening with its side effects reported,
  object-centric directly-follows graphs, process executions.
- **Testing** (`intarsia.testing`): assertions and Hypothesis strategies for logs and models.
