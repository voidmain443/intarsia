# Coming from pm4py

pm4py is the reference open-source library of process mining: broad, maintained, and close to
research. If you need an algorithm that intarsia lacks, use it. This page is for the days when you know
the pm4py call and look for the one in intarsia.

The names were checked against pm4py 2.7.23 by running it. intarsia itself was written without looking at
pm4py's source code.

## Five differences to know first

**1. The log.** pm4py works on a DataFrame with the column names of the XES standard
(`case:concept:name`, `concept:name`, `time:timestamp`), or with names passed to each function. intarsia
has its own immutable `EventLog`. It keeps your column names and remembers their roles, so you name
them once.

**2. Models are one object.** A Petri net in pm4py is three values, the net and two markings. In intarsia
the net carries its markings, and `discover.dfg` returns one `DFG` instead of three dictionaries.

**3. Functions are steps.** Every function also works without a log, as a step of a pipeline:
`log | ia.filters.top_variants(k=5) | ia.discover.dfg()`.

**4. Results are tables.** Statistics return a `Table` with a `.to_pandas()` method. Durations are
always seconds; a printed table shows them as `4d 16h`.

**5. Pictures need no Graphviz.** pm4py draws its process maps and nets with the Graphviz program,
which is installed separately. intarsia computes the layout and the drawing itself.

```python
import intarsia as ia

log = ia.datasets.request_handling()
frame = log.to_pandas()  # a DataFrame such as you would pass to pm4py
again = ia.as_log(frame)  # the frame remembers the roles of its columns
again == log
```

```output
True
```

A DataFrame prepared for pm4py is recognized as it is, because `as_log` knows the XES names.

## Task by task

`log` is a DataFrame in the left column and an `EventLog` in the right one.

**Reading and writing**

| Task | pm4py | intarsia |
|---|---|---|
| Read XES | `pm4py.read_xes(path)` | `ia.read_xes(path)` |
| Use a DataFrame | `pm4py.format_dataframe(df, case_id=…)` | `ia.as_log(df, case=…)` |
| Write XES | `pm4py.write_xes(log, path)` | `ia.write_xes(log, path)` |
| Read or write a Petri net | `read_pnml`, `write_pnml` | `ia.io.read_pnml`, `ia.io.write_pnml` |
| Read or write a process tree | `read_ptml`, `write_ptml` | `ia.io.read_ptml`, `ia.io.write_ptml` |
| Short logs for tests | `parse_event_log_string` | `ia.EventLog.from_text`, `from_traces` |

**Looking at a log**

| Task | pm4py | intarsia |
|---|---|---|
| Start and end activities | `get_start_activities`, `get_end_activities` | `ia.stats.start_activities`, `ia.stats.end_activities` |
| Variants | `get_variants` | `ia.stats.variants` or `log.variants()` |
| Case durations | `get_all_case_durations` | `log.case_durations()` |
| Rework | `get_rework_cases_per_activity` | `ia.stats.rework` |
| Dotted chart | `view_dotted_chart` | `ia.plot.dotted_chart` |
| Performance spectrum | `view_performance_spectrum` | `ia.plot.performance_spectrum` |
| Events per weekday or hour | `view_events_distribution_graph` | `ia.plot.weekday_hour_heatmap` |

**Filtering**

| Task | pm4py | intarsia |
|---|---|---|
| The k most frequent variants | `filter_variants_top_k` | `ia.filters.top_variants(k=…)` |
| Variants up to a coverage | `filter_variants_by_coverage_percentage` | `ia.filters.variant_coverage(fraction=…)` |
| By start or end activity | `filter_start_activities`, `filter_end_activities` | `ia.filters.start_activities`, `ia.filters.end_activities` |
| By period | `filter_time_range` | `ia.filters.time_range` |
| By duration or length | `filter_case_performance`, `filter_case_size` | `ia.filters.case_duration`, `ia.filters.case_length` |
| By attribute | `filter_event_attribute_values`, `filter_trace_attribute_values` | `ia.filters.attribute` |
| a is (eventually) followed by b | `filter_directly_follows_relation`, `filter_eventually_follows_relation` | `ia.filters.contains(directly=[a, b])`, `contains(eventually=[a, b])` |
| Part of a case | `filter_between`, `filter_prefixes`, `filter_suffixes` | `ia.filters.between`, `until`, `since`, `prefix`, `suffix` |

**Models**

| Task | pm4py | intarsia |
|---|---|---|
| Directly-follows graph | `discover_dfg`, `discover_performance_dfg` | `ia.discover.dfg` (counts and times in one object) |
| Inductive miner, tree | `discover_process_tree_inductive(noise_threshold=…)` | `ia.discover.inductive(noise=…)` |
| Inductive miner, Petri net | `discover_petri_net_inductive` | `ia.discover.inductive() \| ia.convert.to_petri()` |
| Alpha, alpha+ | `discover_petri_net_alpha`, `discover_petri_net_alpha_plus` | `ia.discover.alpha`, `variant="plus"` |
| Heuristics miner | `discover_heuristics_net` | `ia.discover.heuristics` |
| Footprints | `discover_footprints` | `ia.discover.footprints` |
| Convert | `convert_to_petri_net`, `convert_to_process_tree` | `ia.convert.to_petri`, `ia.convert.to_tree` |
| To BPMN | `convert_to_bpmn` | `ia.convert.to_bpmn` |
| Read or write BPMN | `read_bpmn`, `write_bpmn` | `ia.io.read_bpmn`, `ia.io.write_bpmn` |
| Draw | `view_dfg`, `view_petri_net`, `view_process_tree`, `view_bpmn` | `ia.plot.process_map`, `petri_net`, `process_tree`, `bpmn` |
| Save a picture | `save_vis_petri_net(…, path)` | `ia.plot.save(picture, path)` |

**Conformance, organization, objects, simulation**

| Task | pm4py | intarsia |
|---|---|---|
| Alignments | `conformance_diagnostics_alignments` | `ia.conform.alignments(log, model=net)` |
| Token replay | `conformance_diagnostics_token_based_replay` | `ia.conform.token_replay(log, model=net)` |
| Fitness | `fitness_alignments`, `fitness_token_based_replay` | `ia.conform.fitness(log, model=net, method=…)` |
| Precision | `precision_token_based_replay`, `precision_alignments` | `ia.conform.precision(log, model=net, method=…)` |
| Soundness | `check_soundness` | `ia.conform.soundness(net)` |
| Temporal profile | `discover_temporal_profile`, `conformance_temporal_profile` | `ia.conform.temporal_profile`, `ia.conform.temporal_deviations` |
| Handover of work | `discover_handover_of_work_network` | `ia.org.handover_of_work` |
| Working together | `discover_working_together_network` | `ia.org.working_together` |
| Object-centric log | `read_ocel2`, `write_ocel2` | `ia.ocel.read`, `ia.ocel.write` |
| Object-centric graph | `discover_ocdfg`, `view_ocdfg` | `ia.ocel.discover_ocdfg`, `ia.plot.ocdfg` |
| Flatten | `ocel_flattening` | `ia.ocel.flatten` |
| Play out a model | `play_out` | `ia.simulate.play_out` |
| Random process tree | `generate_process_tree` | `ia.simulate.random_tree` |

## When the numbers differ

We ran both libraries on three logs that ship with intarsia. Directly-follows counts, variants and
the trees of the inductive miner without noise were the same up to the order of branches and the
simplification of optional parts. Alignment fitness agreed to four decimal places. These results can
differ:

- **Order of events.** If the DataFrame has a column `start_timestamp`, pm4py orders the events of a case
  by it. intarsia orders by completion. In a log with overlapping work the directly-follows graphs then
  differ; without the column they were identical.
- **Inductive miner with noise.** Both filter rare behavior, but they do not always choose the same cut,
  so the trees for `noise=0.2` differed on two of the three logs.
- **Mean fitness.** pm4py reports `average_trace_fitness` and `log_fitness`. `ia.conform.fitness`
  corresponds to `log_fitness`, which weighs long cases more.
- **Precision and token replay.** With its default method, `ia.conform.precision` agreed with
  `precision_alignments` to five decimal places on all three logs, for the models with and without noise.
  `precision_token_based_replay` gave 0.4633 instead of 0.4648 for one of them. `method="alignments"` is
  another definition: for cases that do not fit it gives other values, for example 0.576 for that model.
  [Checking conformance](guide/conformance.md) gives the exact formulas.

## What intarsia does not have

The ILP, split and genetic miners, POWL, Declare discovery and log skeletons, object-centric Petri nets,
the marking equation and decomposed alignments, trace clustering, and process cubes. pm4py
has all of these.

## What you will find in addition

[Statistical tests between groups](guide/experiments.md), [parameter grids](guide/experiments.md#run-many-variants)
with caching, [simulation with resources, calendars and scenarios](guide/simulation.md),
[difference maps](guide/visualization.md#difference-maps),
[animations](guide/interactive.md) and [prediction baselines](guide/prediction.md).

## Using both

A log travels through a DataFrame, a model through a PNML or PTML file:

```python
net = ia.convert.to_petri(ia.discover.inductive(log))
ia.io.write_pnml(net, "model.pnml")  # then pm4py.read_pnml("model.pnml")
```
