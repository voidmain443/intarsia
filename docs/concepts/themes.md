# Themes

A theme is a set of design decisions: colors, fonts, corner radius, line widths. Diagrams and
charts share it, so a report looks like one piece of work. Three themes are built in.

```python
import intarsia as ia

ia.viz.available_themes()
```

```output
('light', 'dark', 'paper')
```

`light` is the default, `dark` suits dark slides and notebooks, and `paper` prints well in
black and white.

```python
log = ia.datasets.request_handling()
ia.plot.process_map(log, theme="paper", direction="LR", legend=False)
```

![Process map in the paper theme](../assets/concepts/paper.svg)

## Three ways to choose one

```python
ia.plot.process_map(log, theme="dark")  # for one picture

with ia.theme("paper"):  # for a block of code
    ia.plot.process_map(log)

ia.set_theme("dark")  # from now on
ia.set_theme("light")
```

## Your own

Change single values of a theme, for example the accent color and the font of your company:

```python
house = ia.viz.get_theme("light").replace(
    name="house", accent="#0f766e", font=("Pretendard", "Inter", "Arial"), radius=3
)
ia.plot.process_map(log, theme=house)
```

Korean and other wide labels need no setting. SVG files name Korean system fonts, and in PNG and
PDF files intarsia picks an installed font that has the glyphs. The
[how-to on themes and fonts](../howto/themes-and-fonts.md) covers the details,
[Rendering](../guide/rendering.md) all values of a theme.
