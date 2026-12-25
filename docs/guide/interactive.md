# Interactive and animated diagrams

Every diagram of `intarsia.plot` is a static picture first. Two more forms are made from the
same drawing:

- an **interactive page**, in which the numbers behind every box and arrow can be looked
  up and a large map can be explored, and
- an **animation** of a log on its process map: one dot per case, timed from the log.

Both are single self-contained files. They load nothing from the network, need no
JavaScript library and no optional Python package.

The HTML files that this page links to are written by `docs/interactive.py`, its pictures by
`docs/gallery.py`.

## The interactive form of a diagram

```python
import intarsia as ia

log = ia.datasets.request_handling()
diagram = ia.plot.process_map(log, metric="median_duration")

diagram.save("map.html")  # a page to open or to send to someone
html = diagram.to_html()  # the same page as a string
part = diagram.to_html(full=False)  # a fragment for a page of your own
diagram.interactive()  # in a notebook: shows the interactive form
```

`Diagram.to_html()` works for every diagram: process maps, difference maps, Petri nets,
process trees, BPMN diagrams and networks. Example: [process_map.html](../assets/interactive/process_map.html).

| Action | Effect |
| --- | --- |
| Point at a box or an arrow | Shows every number the diagram knows about it, formatted like the labels of the picture. Its arrows and the boxes at their ends stay; the rest fades. |
| Click, or Enter on a focused element | Pins that selection. Click it again, click the background or press Esc to release it. |
| Ctrl or ⌘ with the wheel, or a pinch | Zooms around the pointer. A plain wheel scrolls the page. |
| Drag | Moves the picture. |
| Double click, or `0` | Shows everything again. |
| Tab | Walks through boxes and arrows; `+`, `-` and the arrow keys zoom and move. |

A process map shows the frequency of an element and every other metric layer of the
graph (durations for a log with timestamps, anything added with `DFG.with_edge_metric`),
whichever metric the picture itself is colored by. A difference map shows the change, the
value and the frequency on both sides, the adjusted p-value and whether the change is
significant. The tooltip stands beside the element it describes, never on it.

### In a notebook

A `Diagram` keeps displaying as a static SVG; that is the form that survives every
export. Ask for the interactive form explicitly:

```python
ia.plot.process_map(log).interactive()
```

| Where | What you get |
| --- | --- |
| A browser (`save("map.html")`) | Interactive. Verified in Chrome 159. |
| JupyterLab, Jupyter Notebook 7, VS Code notebooks | Interactive, because these run the scripts of HTML output of a notebook you executed yourself. Not verified for this release. |
| A notebook that is not trusted, nbviewer, a notebook exported to HTML without scripts | The static picture, with the plain tooltips of the browser. |
| Front ends without HTML output | The static SVG (the object also offers `image/svg+xml`). |
| Viewers that remove inline SVG from HTML, such as the notebook preview of GitHub | Nothing useful; display the `Diagram` itself there. |

The page is the static picture plus a script: where scripts do not run, the picture and
its browser tooltips remain.

Things to know:

- A diagram inside a page does not take the wheel away from the page: scrolling goes on
  over it. Zooming needs Ctrl or ⌘ held (a pinch on a trackpad arrives that way). The
  first plain wheel over a diagram shows a short hint that says so.
- Several diagrams on one page do not disturb each other: the script keeps no global
  state, and the only ids in a picture (those of its shadow filter) carry a hash of that
  picture.
- The lines of a process tree and the arcs of a net are elements like the arrows of a
  map: pointing at one keeps it and the two nodes it joins, and fades the rest.

### Labels are data

Activity names, case attribute values and titles come from logs, and a log can contain
anything. They are written as escaped text into the SVG and into `data-` attributes, and
the script copies them into the tooltip with `textContent`. It builds no markup, no
selector and no code from them. A label such as `</script><script>...` or
`"><img onerror=...>` therefore appears as exactly that text.

## Animation: watch the cases flow

```python
movie = ia.plot.animate(log, duration=12)
movie.save("flow.svg")  # an animated image without any script
movie.save("flow.html")  # a page with play / pause, slider, speed and clock
movie  # in a notebook: the animation with its player
```

![Request handling, animated](../assets/interactive/request_handling.svg)

The map is the one `process_map` draws for the whole log, and `animate` takes the same
options (`metric=`, `activities=`, `paths=`, `direction=`, `theme=`, ...). Every case is
a dot. It leaves an activity when the event of that activity happens and reaches the next
activity when the next event happens: **the time between two events is the travel time
along the arrow**, so a slow step is a slow dot and a queue is a row of dots.

`movie.to_svg()` is declarative SVG animation. It plays wherever an SVG image plays (an
`<img>` tag, a README, a slide) and loops for ever. `movie.to_html()` adds a player that
takes over the clock: play and pause, a slider for the position, the speed, and the log
time at the current position. The map underneath is interactive as described above.
`movie.diagram` is the map without the dots, an ordinary `Diagram`. The dots run below the
numbers on the arrows and above everything else, so the labels stay readable while it
plays.

### Two ways to map time

`duration` is the number of seconds into which the log time is compressed.

- `mode="absolute"` (default): a case starts when it started in the log. This shows
  arrival patterns, busy and quiet days, and work piling up in front of an activity.
- `mode="aligned"`: all cases start together. This shows where cases spend their time,
  and which ones are still on the way long after the others have finished.

The line below the map is the time axis: dates in absolute mode, time since the start of
the case in aligned mode. Its marker moves with the animation.

### Comparing groups

`color_by=` takes a case attribute. The dots are colored by its value and a legend
explains the colors. For an A/B test this is the picture: two colors of dots that take
different paths at different speeds.

```python
log = ia.datasets.ab_test_example()
ia.plot.animate(log, mode="aligned", color_by="arm")
```

![Two arms of an experiment, animated](../assets/interactive/ab_test.svg)

With a player: [ab_test.html](../assets/interactive/ab_test.html) (aligned) and
[ab_test_arrivals.html](../assets/interactive/ab_test_arrivals.html) (absolute).

Colors are assigned to the values in sorted order from the categorical palette of the
theme. Values beyond the palette share its neutral color and appear as "Other".

### How many dots

A browser animates some thousands of dots, not a hundred thousand, and every dot adds to
the file. `max_cases=` (default 300) limits the number; above it the cases are a random
sample that `seed=` makes reproducible. The map always shows the whole log; the note
below it and `movie.n_shown` / `movie.n_cases` say how many cases move.

| Cases shown | SVG | SVG, gzip | In headless Chrome |
| --- | --- | --- | --- |
| 50 | 45 KB | 7 KB | 60 frames per second |
| 500 | 246 KB | 22 KB | 60 frames per second |
| 5,000 | 2.2 MB | 168 KB | about 40 frames per second |

(A six-activity map with five events per case; the HTML form is about 21 KB larger.
Building any of them takes well under a second.) Cases with the same sequence of
activities share one path, so the size grows with the number of dots and of events, not
with the number of variants.

### What happens when

- **Steps the map does not draw.** After `activities=` or `paths=` simplified the map,
  events of activities that are not on it are skipped, and a step that has no arrow takes
  the direct line between the two boxes. Dots that cross the map away from the arrows
  are traffic that the simplified map hides.
- **Repeating an activity** takes the dot around the loop arrow of that activity.
- **Events at the same time.** A step never takes less than a quarter of a second of
  playback, so that it can be seen. A case with such steps runs late by that much; the
  loop grows accordingly (`movie.loop_duration`).
- **Start timestamps.** With them a dot arrives when the activity starts, crosses the box
  while it is worked on, and leaves when it completes. Without them it passes through the
  box at once. If two activities of one case overlap, the dot does them one after the
  other.
- **Start and end.** A dot appears at the start marker a quarter of a second before the
  first event of its case and disappears into the end marker after the last. Where the
  map has no such marker for the activity, it appears or disappears in the box.
- **Less motion.** With the system setting *reduce motion* the animated image shows the
  plain map. The player starts paused and plays when asked.
- **Viewers that do not animate SVG** show the plain map: the dots are invisible until
  the animation makes them visible.

The same log, options and seed always give byte-identical files.

## Next

- [Process diagrams](visualization.md): everything about the static picture.
- [Save figures for papers and slides](../howto/save-figures.md)
