# Drawing your own diagrams

`intarsia.viz` draws shapes. It knows nothing about process models or layout: plotting functions
compute positions, build a scene from them, and return a `Diagram`. You need this page if you
want to draw something of your own, change the look of the built-in plots, or write a plotting
function.

SVG output, text measurement, colors, scales and themes need NumPy only. PNG, PDF and drawing
into figures need matplotlib: `pip install "intarsia[plot]"`.

## A first drawing

```python
from intarsia.viz import Circle, Diagram, Group, Path, Rect, Scene, Text, get_theme

t = get_theme()
box = Group(
    [
        Rect(-60, -20, 120, 40, t.radius, fill=t.node_fill, stroke=t.node_stroke, shadow=t.shadow),
        Text(0, 0, "주문 접수", t.font_size, fill=t.ink, anchor="middle", baseline="middle"),
    ],
    translate=(160, 40),
    title="주문 접수: 1,284 cases",
    data={"activity": "주문 접수"},
)
arrow = Path.bezier(
    [(30, 40), (55, 40), (75, 40), (100, 40)],
    stroke=t.edge,
    stroke_width=t.edge_stroke_width,
    end_arrow="triangle",
)
scene = Scene(240, 80, [Circle(20, 40, 8, fill=t.start), arrow, box], background=t.background)
diagram = Diagram(scene)
```

A `Diagram` shows itself in a notebook. Elsewhere:

```python
svg = diagram.to_svg()  # a string; the same diagram always gives the same bytes
diagram.save("order.svg")
diagram.save("order.png", dpi=200)
diagram.save("order.pdf", scale=1.5)
```

`diagram.show()` opens a window, and `diagram.to_figure()` returns a matplotlib figure.

## The scene

- Coordinates are pixels, the origin is the **top left** corner and **y grows downward**.
- Elements are drawn in order; later ones are on top. Whatever leaves the scene is clipped.
- Everything is an immutable value: comparable, hashable, picklable.
- Shapes have neither fill nor outline until you give them one.

| Element | Geometry |
|---|---|
| `Rect(x, y, width, height, radius=0)` | top-left corner; corners can be rounded |
| `Circle(cx, cy, r)`, `Ellipse(cx, cy, rx, ry)` | center and radii |
| `Polygon(points)` | three or more points |
| `Path.line(points)` | polyline |
| `Path.bezier(control_points)` | `3n + 1` points: start, then two controls and an end per piece |
| `Text(x, y, text, size=13)` | `anchor` start / middle / end, `baseline` alphabetic / top / middle / bottom |
| `Group(children)` | `translate`, `opacity`, and for SVG `title` (tooltip), `id`, `classes`, `data` |

All shapes take `fill`, `stroke`, `stroke_width`, `dash`, `cap`, `join`, `opacity` and `shadow`.
Paths also take `start_arrow` and `end_arrow`: `"triangle"`, `"vee"`, `"dot"`, `"none"`, or
`Arrow(kind, size=...)`. The tip of an arrowhead lies exactly on the end of the path, so end an
edge on the border of its node; the line underneath is shortened for you.

`bounds(element)` gives the extent of anything, and `Scene.fit(elements, padding=16)` makes a
scene of the right size.

## Text that fits

Node sizes come from label sizes, so measure first and draw second. `measure_text` needs no
font: it uses the widest advance of every character over common sans-serif fonts. A box made
from it holds the text in any of those fonts, in a browser or in matplotlib.

```python
from intarsia.viz import measure_text, truncate_text, wrap_text

label = wrap_text("Send the invoice to the customer", 110, size=13, max_lines=2)
width, height = measure_text(label, size=13)
node = Rect(0, 0, width + 24, height + 16, 8, fill="white", stroke="#c2c2c2")
short = truncate_text("Send the invoice to the customer", 110, size=13)
```

- The box is roughly 10 to 25 percent wider than the text in a narrow font such as Arial.
  That is the price of being safe in a wide one such as DejaVu Sans. Center labels, and the
  slack is invisible.
- Hangul, kana, Chinese characters and full-width forms count as one em.
- `Text(..., max_width=...)` is a last resort: it shrinks the font until the text fits.
- Characters outside the table (for example Thai or Arabic) are estimated generously. In
  matplotlib they are also fitted to the estimate; in SVG the viewer's font decides.

**Korean.** SVG files name Korean system fonts after the Latin ones, so any viewer finds one.
The matplotlib backend looks up, character by character, an installed font that has the glyph.
Charts follow the same rule. If there is none it warns once and draws empty boxes; installing a
Korean font and restarting Python fixes that (`apt install fonts-nanum` or
`apt install fonts-noto-cjk` on Debian and Ubuntu, see
[Korean labels](../howto/themes-and-fonts.md#korean-labels)).

## Inside a matplotlib figure

```python
import matplotlib.pyplot as plt

from intarsia.viz import mpl_style

with mpl_style():  # charts in the same look
    figure, (left, right) = plt.subplots(1, 2, figsize=(8, 3))
    diagram.draw(left)
    right.bar(["a", "b", "c"], [3, 5, 2], width=0.5)
    right.set_title("월별 건수")
    figure.savefig("report.png")
```

A diagram scales as one unit. Text and line widths are in the coordinates of the scene, so a
small subplot shows a small copy of the drawing, not the same text on smaller boxes. `draw`
sets the limits, an equal aspect ratio and turns the frame off.

## Themes

`light` (default), `dark` and `paper` (black and gray, for print) are built in. A `Theme` is a
frozen dataclass of design tokens.

```python
from intarsia.viz import set_theme, theme

with theme("dark"):
    ...  # plots made here are dark

with theme("light", accent="crimson", radius=2):
    ...  # light, with two tokens changed

mine = get_theme("paper").replace(name="mine", font=("Pretendard", "Arial"))
set_theme(mine)  # from now on
set_theme("light")
```

A plotting function with a `theme=None` option resolves it with `get_theme(theme)`, which
accepts a name, a `Theme` or `None`.

## Color and width scales

```python
from intarsia.viz import SequentialScale, WidthScale, bounds, color_legend, width_legend

counts = [12, 240, 655, 1284]
fill = SequentialScale.from_values(counts, transform="sqrt", colors=t.node_sequential)
thickness = WidthScale.from_values(counts, transform="sqrt")
fill(655), thickness(655)

legend = color_legend(fill, title="Cases", integer=True)
x0, y0, x1, y1 = bounds(legend)  # always starts at (0, 0)
placed = Group([legend], translate=(16, 60))
lines = width_legend(thickness, title="Frequency", integer=True)
```

- `SequentialScale` for magnitudes, `DivergingScale` for deviations from a `center`,
  `CategoricalScale` for identities, `WidthScale` for stroke widths. Values outside the domain
  are clamped.
- Use `colors=theme.node_sequential` for fills behind labels: the theme's ink is readable on
  all of it. On the full `sequential` ramp, choose the ink with `readable_text_color(fill)`.
- `CategoricalScale` never reuses a color. Categories beyond the palette share the theme's
  `other` color, so list the important ones first.
- The palettes were checked for the common forms of color blindness between *neighboring*
  entries. Four of the light theme's categorical colors have less than 3:1 contrast with white;
  put a label next to such marks. Do not use color as the only carrier of a message.
- Legends take a `format` function, for example `intarsia.core.humanize_duration` for seconds.

## Good to know

- Group opacity multiplies into each child, in both backends. Overlapping children of a faded
  group show through each other.
- Shadows are a blur filter in SVG and a stack of translucent outlines in matplotlib.
- Tooltips, ids, classes and data attributes exist only in SVG.

## Next

- [Graph layout](layout.md) computes positions for boxes and arrows.
- API: [intarsia.viz](../api/viz.md).
