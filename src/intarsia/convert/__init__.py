"""Conversions between process models, and model reductions.

================================  =====================================================
:func:`to_petri`                  process tree, DFG, heuristics net or BPMN -> Petri net
:func:`to_bpmn`                   process tree, DFG or free-choice Petri net -> BPMN
:func:`to_tree`                   block-structured BPMN -> process tree
:func:`to_dfg`                    process tree, Petri net, heuristics net or BPMN -> DFG
:func:`reduce_tree`               normal form of a process tree
:func:`reduce_petri`              remove redundant silent transitions of a Petri net
:func:`reachability_graph`        all reachable markings of a Petri net, as a
                                  :class:`TransitionSystem`
================================  =====================================================

Every function is a piece: ``tree | ia.convert.to_petri() | ia.convert.reachability_graph()``.
"""

from __future__ import annotations

from intarsia.convert._bpmn import (
    bpmn_to_petri,
    bpmn_to_tree,
    dfg_to_bpmn,
    not_free_choice,
    petri_to_bpmn,
    tree_to_bpmn,
)
from intarsia.convert._petri import (
    dfg_to_petri,
    heuristics_to_petri,
    reduce_petri,
    tree_to_petri,
)
from intarsia.convert._reach import (
    StateBudgetError,
    TransitionSystem,
    net_to_dfg,
    reachability_graph,
)
from intarsia.convert._tree import reduce_tree, tree_to_dfg
from intarsia.core.errors import ModelError
from intarsia.core.piece import piece
from intarsia.models.bpmn import BPMN
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet
from intarsia.models.tree import ProcessTree

__all__ = [
    "StateBudgetError",
    "TransitionSystem",
    "reachability_graph",
    "reduce_petri",
    "reduce_tree",
    "to_bpmn",
    "to_dfg",
    "to_petri",
    "to_tree",
]


def __dir__() -> list[str]:
    return list(__all__)


@piece
def to_petri(
    model: ProcessTree | DFG | HeuristicsNet | BPMN | PetriNet, /, *, reduce: bool = True
) -> PetriNet:
    """Convert a model to a Petri net with an initial and a final marking.

    The result has one source place (``source``, marked initially) and one sink place
    (``sink``, the final marking). Visible transitions are named after their activity
    (``a``, then ``a#2`` if a tree repeats a label); silent transitions are ``tau1``,
    ``tau2``, ...; places are ``p1``, ``p2``, ...

    * **ProcessTree**: the block-structured translation, which accepts exactly the
      language of the tree. The net is a sound workflow net.
    * **DFG**: a net whose accepted traces are exactly the paths of the graph from a start
      activity to an end activity. Frequencies and metrics are not represented.
    * **HeuristicsNet**: like a DFG when the net has no bindings. With bindings, an
      output binding ``{b, c}`` of ``a`` becomes an AND-split and an input binding an
      AND-join (several bindings of one activity are alternatives). Such a net shows the
      mined routing but, as with any heuristics net, soundness is not guaranteed.
    * **BPMN**: the token game of the diagram. Every sequence flow is a place named after
      the flow, every node a transition named after the node (a task carries its name as
      label; gateways, events and tasks without a name are silent), so results computed
      on the net can be shown on the diagram. An exclusive gateway is a choice, a parallel
      gateway waits for all its incoming flows; a task or event with several incoming
      flows accepts any of them and feeds all its outgoing flows. Several start events
      are alternatives, and so are several end events: a model in which one case reaches
      two end events is not sound. With ``reduce=True`` the names of fused nodes are
      gone; pass ``reduce=False`` to keep the one-to-one naming.
    * **PetriNet**: returned as a copy (reduced if ``reduce`` is set).

    Parameters
    ----------
    model
        The model to convert.
    reduce
        Apply :func:`reduce_petri` to the result. ``False`` keeps the plain construction,
        one fragment per tree node or graph edge.

    Raises
    ------
    ModelError
        For a graph without activities, or without a start or an end activity; for a BPMN
        model without a start or end event, with a node that no flow enters or leaves, or
        with an inclusive gateway.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.convert.to_petri(ia.seq("a", ia.xor("b", ia.tau()), "c"))
    >>> net
    PetriNet(4 places · 4 transitions (1 silent) · 8 arcs)
    >>> net.initial_marking, net.final_marking, net.is_workflow_net()
    (Marking({source: 1}), Marking({sink: 1}), True)
    >>> ia.EventLog.from_text("ab*2, acb") | ia.discover.dfg() | ia.convert.to_petri()
    PetriNet(4 places · 4 transitions (1 silent) · 8 arcs)
    """
    if isinstance(model, ProcessTree):
        net = tree_to_petri(model)
    elif isinstance(model, DFG):
        net = dfg_to_petri(model)
    elif isinstance(model, HeuristicsNet):
        net = heuristics_to_petri(model)
    elif isinstance(model, BPMN):
        net = bpmn_to_petri(model)
    elif isinstance(model, PetriNet):
        net = model.copy()
    else:
        raise ModelError(
            "to_petri expects a ProcessTree, DFG, HeuristicsNet, BPMN or PetriNet, got "
            f"{type(model).__name__}"
        )
    return reduce_petri(net) if reduce else net


@piece
def to_bpmn(
    model: ProcessTree | DFG | PetriNet | HeuristicsNet | BPMN,
    /,
    *,
    reduce: bool = True,
    max_states: int = 100_000,
) -> BPMN:
    """Convert a model to a BPMN diagram with the same language.

    The result has one start event (``start``), one end event (``end``), tasks ``task1``,
    ``task2``, ... named after their activity, gateways ``gateway1``, ... and flows
    ``flow1``, ...

    * **ProcessTree**: exact and block-structured. A sequence is a chain of flows, a
      choice a pair of exclusive gateways, a parallel block a pair of parallel gateways,
      a loop an exclusive join before the body and an exclusive split after it, with the
      redo parts on the way back. Silent steps become plain flows (a skipped branch is a
      flow from the split to the join, a loop without a redo part a flow straight back),
      and no gateway is drawn that routes nothing: a join that only feeds another join
      of the same kind is merged with it, and likewise for splits. Works for trees of
      any depth.
    * **DFG**: the graph read as a model. Every activity is a task; an activity with
      several successors is followed by an exclusive split, one with several predecessors
      preceded by an exclusive join. The traces of the diagram are the paths of the graph
      from a start activity to an end activity; frequencies are not represented.
    * **PetriNet**: places become flows and transitions tasks, with an exclusive gateway
      where a place has several producers or consumers and a parallel gateway where a
      transition has several input or output places; silent transitions leave only their
      gateways. The net must have **all** of these properties: every arc has weight 1; the
      initial marking is one token in one place and the final marking one token in one
      place; every transition has at least one input and one output place; every place
      except the initial one has an incoming arc and every place except the final one an
      outgoing arc. For such a net the diagram accepts exactly the traces of the net.

      A diagram should also not get stuck where the net does not. That is certain for
      *free-choice* nets, in which a place with several consumers is the only input place
      of each of them. In any other net a place offers a choice that also depends on
      another token, while an exclusive gateway decides alone and may decide too early.
      Such a net is translated only if the result is harmless: intarsia plays the finished
      diagram through (at most ``max_states`` markings) and accepts it if every state it
      can reach can still finish. Otherwise ``ModelError`` says which place is the
      problem. The nets ``to_petri`` makes from a DFG, a heuristics net or a BPMN diagram,
      and from a tree with ``reduce=False``, are free-choice and always pass. A *reduced*
      net of a tree usually passes, but reduction can merge the exit of a loop into a
      synchronization, and then the net is refused: convert the tree itself. Nets of the
      alpha miner pass unless a choice in them waits for a concurrent branch (the net of
      the log ``abcd, acbd, aed`` is refused, because ``e`` needs both tokens that ``a``
      produced while ``b`` needs one).
    * **HeuristicsNet**: through its Petri net, under the same conditions.
    * **BPMN**: returned unchanged.

    Parameters
    ----------
    model
        The model to convert.
    reduce
        Simplify first: :func:`reduce_tree` for a tree, :func:`reduce_petri` for a net.
        ``False`` translates the model as it is (silent steps of a tree still become
        flows).
    max_states
        Bound on the markings explored to accept a Petri net that is not free-choice.

    Raises
    ------
    ModelError
        For a graph without activities or without a start or end activity, and for a
        Petri net outside the class described above.
    SearchBudgetError
        If a Petri net that is not free-choice gives a diagram with more than
        ``max_states`` markings, so that it cannot be checked (a
        :class:`StateBudgetError`, which is also a ``ModelError``).

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.convert.to_bpmn(ia.seq("a", ia.xor(ia.par("b", "c"), "e"), "d"))
    >>> model
    BPMN(5 tasks · 4 gateways · 12 flows)
    >>> [node.kind for node in model.gateways]
    ['exclusive', 'exclusive', 'parallel', 'parallel']
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> log | ia.discover.inductive() | ia.convert.to_bpmn()
    BPMN(5 tasks · 4 gateways · 12 flows)
    >>> ia.convert.to_bpmn(ia.seq("a", ia.xor("b", ia.tau()), ia.loop("c", ia.tau())))
    BPMN(3 tasks · 3 gateways · 9 flows)
    """
    if isinstance(model, BPMN):
        return model
    if isinstance(model, ProcessTree):
        return tree_to_bpmn(reduce_tree(model) if reduce else model)
    if isinstance(model, DFG):
        return dfg_to_bpmn(model)
    if isinstance(model, HeuristicsNet):
        model = heuristics_to_petri(model)
    if isinstance(model, PetriNet):
        if reduce:
            try:
                return _net_to_bpmn(reduce_petri(model), max_states)
            except ModelError:
                pass  # the reduced net may leave the class; the original decides
        return _net_to_bpmn(model, max_states)
    raise ModelError(
        "to_bpmn expects a ProcessTree, DFG, PetriNet, HeuristicsNet or BPMN, got "
        f"{type(model).__name__}"
    )


def _net_to_bpmn(net: PetriNet, max_states: int) -> BPMN:
    model = petri_to_bpmn(net)
    reason = not_free_choice(net)
    if reason is None:
        return model
    advice = (
        "Conformance checking, simulation and drawing work on the Petri net itself; "
        "intarsia.convert.reachability_graph(net) shows its behaviour."
    )
    try:
        system = reachability_graph(bpmn_to_petri(model), max_states=max_states)
    except StateBudgetError:
        raise StateBudgetError(
            f"to_bpmn(PetriNet): the net is not free-choice ({reason}), and the diagram it "
            f"would give has more than max_states={max_states:,} markings, too many to check "
            f"that its exclusive gateways never decide too early. Raise the budget with "
            f"to_bpmn(net, max_states=...). {advice}"
        ) from None
    if len(system.can_finish()) != system.n_states:
        raise ModelError(
            f"to_bpmn(PetriNet): the net is not free-choice: {reason}. An exclusive gateway "
            "decides alone, so the diagram would sometimes take a branch that can no longer "
            f"finish, which the net never does. {advice}"
        )
    return model


@piece
def to_tree(model: BPMN | ProcessTree, /, *, reduce: bool = True) -> ProcessTree:
    """Convert a block-structured BPMN diagram to a process tree with the same language.

    A diagram is block-structured when it can be folded completely by four steps: a node
    with one flow in and one flow out is a sequence; flows side by side between two
    exclusive gateways are a choice, between two parallel gateways a parallel block; an
    exclusive join that leads to an exclusive split with flows back is a loop. Diagrams
    made by :func:`to_bpmn` from a tree always fold; a diagram made from a DFG usually
    does not. A gateway that joins and splits at once, tasks with several flows in or
    out, and several start or end events are understood.

    Parameters
    ----------
    model
        The diagram. A ``ProcessTree`` is returned as it is (reduced if ``reduce``).
    reduce
        Apply :func:`reduce_tree` to the result.

    Raises
    ------
    ModelError
        If the diagram is not block-structured, cannot be executed (see
        :func:`to_petri`), or has an inclusive gateway.

    Examples
    --------
    >>> import intarsia as ia
    >>> tree = ia.seq("a", ia.xor(ia.par("b", "c"), "e"), ia.loop("d", "f"))
    >>> print(ia.convert.to_tree(ia.convert.to_bpmn(tree)))
    ->('a', X('e', +('c', 'b')), *('d', 'f'))
    """
    if isinstance(model, ProcessTree):
        tree = model
    elif isinstance(model, BPMN):
        tree = bpmn_to_tree(model)
    else:
        raise ModelError(f"to_tree expects a BPMN model, got {type(model).__name__}")
    return reduce_tree(tree) if reduce else tree


@piece
def to_dfg(
    model: ProcessTree | PetriNet | HeuristicsNet | BPMN | DFG, /, *, max_states: int = 100_000
) -> DFG:
    """Return the directly-follows graph of the behaviour a model allows.

    The graph is *structural*: every edge, start and end activity has frequency 1 and
    ``n_cases`` is 0, because a model does not say how often something happens. (The
    exception is a heuristics net, whose observed frequencies are kept.)

    * **ProcessTree**: computed from the operators, exact for any tree. A tree that can
      finish without any activity has no way to say so in a DFG.
    * **PetriNet**: read off the reachability graph, considering only runs that can still
      reach the final marking. Well defined for bounded nets.
    * **HeuristicsNet**: its dependency graph with the observed frequencies.
    * **BPMN**: like the Petri net of the diagram (see :func:`to_petri`).
    * **DFG**: returned unchanged.

    Parameters
    ----------
    model
        The model to convert.
    max_states
        Bound on the reachability graph of a Petri net (see :func:`reachability_graph`).

    Raises
    ------
    ModelError
        If the final marking of the net is unreachable.
    SearchBudgetError
        If the net has more than ``max_states`` reachable markings (a
        :class:`StateBudgetError`, which is also a ``ModelError``).

    Examples
    --------
    >>> import intarsia as ia
    >>> dfg = ia.convert.to_dfg(ia.seq("a", ia.par("b", "c"), "d"))
    >>> sorted(dfg.edges)
    [('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('c', 'b'), ('c', 'd')]
    >>> tuple(dfg.start_activities), tuple(dfg.end_activities)
    (('a',), ('d',))
    >>> net = ia.convert.to_petri(ia.loop("a", "b"))
    >>> sorted(ia.convert.to_dfg(net).edges)
    [('a', 'b'), ('b', 'a')]
    """
    if isinstance(model, DFG):
        return model
    if isinstance(model, ProcessTree):
        return tree_to_dfg(model)
    if isinstance(model, BPMN):
        model = reduce_petri(bpmn_to_petri(model))
    if isinstance(model, PetriNet):
        return net_to_dfg(model, max_states)
    if isinstance(model, HeuristicsNet):
        return DFG(
            {edge: value.frequency for edge, value in model.edges.items()},
            activities=model.activities,
            start_activities=model.start_activities,
            end_activities=model.end_activities,
            activity_counts=model.activity_counts,
            n_cases=model.n_cases,
        )
    raise ModelError(
        "to_dfg expects a ProcessTree, PetriNet, HeuristicsNet, BPMN or DFG, got "
        f"{type(model).__name__}"
    )
