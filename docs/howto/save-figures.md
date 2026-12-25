# Save figures for papers and slides

`ia.plot.save` writes every picture of the library and chooses the format by the extension.

**Diagrams** (process maps, nets, trees):

```python
import intarsia as ia

log = ia.datasets.request_handling()
diagram = ia.plot.process_map(log, theme="paper", direction="LR")
ia.plot.save(diagram, "map.svg")  # for the web and for editing
ia.plot.save(diagram, "map.pdf")  # for LaTeX
ia.plot.save(diagram, "map.png", dpi=300)  # for a word processor
ia.plot.save(diagram, "map.html")  # interactive, to send to a colleague
```

**Charts** work the same way, in every format of matplotlib. The figure is closed afterwards, so a loop
over many charts does not pile them up:

```python
ax = ia.plot.variants_chart(log, theme="paper", figsize=(6.3, 2.8))
ia.plot.save(ax, "variants.pdf")
```

`figsize` is in inches. Set the width of the text column (often 3.3 or 6.3 inches) and the text in the
chart has the size you see, without scaling in the document.

**At the end of a pipeline** give the path by name:

```python
log | ia.discover.inductive() | ia.plot.process_tree() | ia.plot.save(path="tree.svg")
```

**Several in one figure**: pass `ax`. `layout="constrained"` makes room for titles and labels.

```python
import matplotlib.pyplot as plt

log = ia.datasets.order_to_cash()
figure, (left, right) = plt.subplots(
    1, 2, figsize=(12, 4.5), layout="constrained", width_ratios=[1, 1.3]
)
ia.plot.duration_chart(log, ax=left)
ia.plot.bottleneck_chart(log, k=6, ax=right)
figure
```

![Two charts in one figure](../assets/howto/figure.png)

**Slides**: `theme="dark"` for dark slides, `legend=False` and `edge_labels=False` for maps that have
to be read from the last row, and [an animation](../guide/interactive.md) saved as `.svg` plays in
viewers that animate SVG images, such as browsers.
