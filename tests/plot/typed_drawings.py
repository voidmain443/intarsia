"""Checked with mypy --strict: what a type checker infers for drawings.

Nothing here runs, and nothing is imported at run time: imports and calls sit under
``TYPE_CHECKING``, and ``conftest.py`` keeps the file out of pytest's collection. The
last line is wrong on purpose; ``test_pieces.py`` expects mypy to report that line and
no other.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    from typing import assert_type

    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes

    import intarsia as ia
    from intarsia.core import Piece
    from intarsia.viz import Diagram

    log = ia.datasets.request_handling()
    ax: Axes = plt.gca()

    ia.plot.process_map(log).save("map.svg")
    assert_type(ia.plot.process_map(log), Diagram)
    assert_type(ia.plot.process_map(log, metric="mean_duration", ax=ax), Axes)
    assert_type(
        ia.plot.process_map(direction="LR"), Piece[ia.EventLog | ia.DFG | ia.HeuristicsNet, Diagram]
    )
    assert_type(log | ia.plot.process_map(direction="LR"), Diagram)
    assert_type(log | ia.plot.process_map(ax=ax), Axes)

    tree = ia.discover.inductive(log)
    assert_type(ia.plot.process_tree(tree), Diagram)
    assert_type(ia.plot.process_tree(tree, ax=ax), Axes)
    assert_type(log | ia.discover.inductive() | ia.plot.process_tree(), Diagram)
    net = ia.convert.to_petri(tree)
    assert_type(ia.plot.petri_net(net, place_labels=True), Diagram)
    assert_type(net | ia.plot.petri_net(ax=ax), Axes)
    assert_type(ia.plot.network({("a", "b"): 1.0}), Diagram)
    assert_type(ia.plot.bpmn(ia.convert.to_bpmn(tree)), Diagram)
    assert_type(ia.plot.bpmn(ia.convert.to_bpmn(tree), ax=ax), Axes)
    (log | ia.discover.inductive() | ia.plot.process_tree(title="t")).save("tree.svg")

    # difference_map: one log by attribute, two logs, a pipeline
    assert_type(ia.plot.difference_map(log, by="arm"), Diagram)
    assert_type(ia.plot.difference_map(log, log, metric="probability"), Diagram)
    assert_type(ia.plot.difference_map(log, by="arm", ax=ax), Axes)
    assert_type(log | ia.plot.difference_map(other=log), Diagram)

    # save: eager with the path second, or as the last step of a pipeline
    assert_type(ia.plot.save(ia.plot.process_map(log), "map.png"), pathlib.Path)
    assert_type(log | ia.plot.process_map() | ia.plot.save(path="map.png"), pathlib.Path)
    assert_type(log | ia.plot.variants_chart() | ia.plot.save(path="variants.png"), pathlib.Path)

    # charts are checked like everything else (they are no longer Any)
    assert_type(ia.plot.dotted_chart(log), Axes)
    assert_type(ia.plot.variants_chart(log, ax=ax), Axes)
    ia.plot.ocdfg  # the alias resolves

    ia.plot.process_map(log, metrik="x")  # expected error: unknown option
