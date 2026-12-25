# Algorithms and references

What each algorithm follows, and where intarsia deviates from it.

:::{admonition} Clean room
intarsia is written from published papers and textbooks. No code of pm4py or of any other GPL or AGPL
project was read or adapted. Where results were compared with other tools, those ran as black boxes.
:::

The textbook behind most of the terms is W. M. P. van der Aalst, *Process Mining: Data Science in
Action*, 2nd edition, Springer, 2016.

## Discovery

**Directly-follows graph** (`discover.dfg`, `discover.process_map`). Counts of neighboring events. The
simplification keeps the most frequent activities and arrows, adds the strongest arrows that connect
every activity to a start and an end, and joins the neighbors of a removed activity.

**Alpha and alpha+** (`discover.alpha`). W. M. P. van der Aalst, A. J. M. M. Weijters, L. Maruster:
*Workflow Mining: Discovering Process Models from Event Logs*, IEEE Transactions on Knowledge and Data
Engineering 16(9), 2004. A. K. A. de Medeiros, W. M. P. van der Aalst, A. J. M. M. Weijters: *Workflow
Mining: Current Status and Future Directions*, OTM 2003.

**Heuristics miner** (`discover.heuristics`). A. J. M. M. Weijters, W. M. P. van der Aalst, A. K. A. de
Medeiros: *Process Mining with the HeuristicsMiner Algorithm*, BETA Working Paper 166, 2006. A. J. M. M.
Weijters, J. T. S. Ribeiro: *Flexible Heuristics Miner (FHM)*, CIDM 2011.
*Deviation:* long-distance dependencies are not mined.

**Inductive miner** (`discover.inductive`). S. J. J. Leemans, D. Fahland, W. M. P. van der Aalst:
*Discovering Block-Structured Process Models from Event Logs: A Constructive Approach*, Petri Nets 2013
(IM); *… Containing Infrequent Behaviour*, BPM Workshops 2013 (IMf); *Scalable Process Discovery and
Conformance Checking*, Software and Systems Modeling 17, 2018 (IMd).
*Deviation:* trees are returned in a reduced normal form, so they can look simpler than those of other
implementations and allow the same behavior.

**BPMN** (`convert.to_bpmn`, `io.read_bpmn`, `io.write_bpmn`). Object Management Group: *Business Process
Model and Notation (BPMN), Version 2.0*, 2011. Only the control flow is executed;
[the guide](guide/bpmn.md#what-is-not-there-yet) lists the limits.

## Conformance

**Alignments** (`conform.alignments`, `conform.fitness`). A. Adriansyah, B. F. van Dongen, W. M. P. van
der Aalst: *Conformance Checking Using Cost-Based Fitness Analysis*, EDOC 2011.
*Deviation:* the A* search uses a bound derived from the structure of the net and not from linear
programming, because intarsia depends on NumPy only. Results are optimal all the same; hard cases take more
search states. Beyond `max_states` there is an error, never an approximation.

**Token replay** (`conform.token_replay`). A. Rozinat, W. M. P. van der Aalst: *Conformance Checking of
Processes Based on Monitoring Real Behavior*, Information Systems 33(1), 2008.
*Deviation:* silent transitions are fired along the shortest path that enables the next event, without
backtracking.

**Precision** (`conform.precision`). By default (`method="prefixes"`) J. Muñoz-Gama, J. Carmona: *A Fresh
Look at Precision in Process Conformance*, BPM 2010, on the prefixes of the log itself. With
`method="alignments"` A. Adriansyah, J. Munoz-Gama, J. Carmona, B. F. van Dongen, W. M. P. van der Aalst:
*Measuring Precision of Modeled Behavior*, Information Systems and e-Business Management 13(1), 2015, on the
aligned cases. Both agree when every case fits the model.
*Deviation:* the state of the model after a prefix is the exact set of markings it can have reached, so
silent transitions and duplicate labels need no guess. Values can differ from tools that use one marking.

**Generalization** (`conform.generalization`). J. C. A. M. Buijs, B. F. van Dongen, W. M. P. van der
Aalst: *On the Role of Fitness, Precision, Generalization and Simplicity in Process Discovery*, OTM 2012.
*Deviation:* computed on the transitions of the Petri net, not on the nodes of a process tree.

**Soundness** (`conform.soundness`). W. M. P. van der Aalst: *The Application of Petri Nets to Workflow
Management*, Journal of Circuits, Systems and Computers 8(1), 1998. The check explores the reachable
markings.

**Temporal profile** (`conform.temporal_profile`, `stats.temporal_profile`). F. Stertz, J. Mangler, S.
Rinderle-Ma: *Temporal Conformance Checking at Runtime based on Time-infused Process Models*,
arXiv:2008.07262, 2020.

## Experiments

| What | Source |
|---|---|
| BCa bootstrap interval | B. Efron, *Better Bootstrap Confidence Intervals*, JASA 82, 1987 |
| Interval for a difference of proportions | R. G. Newcombe, *Interval Estimation for the Difference between Independent Proportions: Comparison of Eleven Methods*, Statistics in Medicine 17, 1998 (method 10) |
| Interval for paired proportions | T. Tango, *Equivalence Test and Confidence Interval for the Difference in Proportions for the Paired-Sample Design*, Statistics in Medicine 17, 1998 |
| Welch's t-test | B. L. Welch, *The Generalization of "Student's" Problem when Several Different Population Variances are Involved*, Biometrika 34, 1947 |
| Rank test | H. B. Mann, D. R. Whitney, *On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other*, Annals of Mathematical Statistics 18, 1947 |
| Early stopping of permutation tests | J. Besag, P. Clifford, *Sequential Monte Carlo p-Values*, Biometrika 78(2), 1991 |
| Holm correction | S. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics 6, 1979 |
| False discovery rate | Y. Benjamini, Y. Hochberg, *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing*, JRSS B 57, 1995 |
| Distance of distributions | J. Lin, *Divergence Measures Based on the Shannon Entropy*, IEEE Transactions on Information Theory 37, 1991 |

SciPy serves as an independent check in the tests; it is not a dependency.

## Simulation

Scenarios use **common random numbers**, a standard technique of simulation (A. M. Law, *Simulation
Modeling and Analysis*). Every random number is a function of the seed, the case and its purpose, mixed
with the finalizer of SplitMix64 (G. L. Steele, D. Lea, C. H. Flood: *Fast Splittable Pseudorandom Number
Generators*, OOPSLA 2014). The tests compare waiting times with queueing theory.

## Prediction

**Transition system** (`predict.TransitionSystem`). W. M. P. van der Aalst, M. H. Schonenberg, M. Song:
*Time Prediction Based on Process Mining*, Information Systems 36(2), 2011.

## Object-centric logs

The file formats follow the *OCEL (Object-Centric Event Log) 2.0 Specification* (A. Berti and others, 2023;
arXiv:2403.01975). The graph is an
object-centric directly-follows graph: W. M. P. van der Aalst, *Object-Centric Process Mining: Dealing
with Divergence and Convergence in Event Data*, SEFM 2019. Process executions: J. N. Adams, D. Schuster,
S. Schmitz, G. Schuh, W. M. P. van der Aalst: *Defining Cases and Variants for Object-Centric Event
Data*, ICPM 2022.

## Pictures

**Performance spectrum** (`plot.performance_spectrum`). V. Denisov, D. Fahland, W. M. P. van der Aalst:
*Unbiased, Fine-Grained Description of Processes Performance from Event Data*, BPM 2018.
*Deviation:* only direct successions are drawn.

**Layout.** The layered layout, tree layout and force layout and their papers are listed in
[Graph layout](guide/layout.md#references).
