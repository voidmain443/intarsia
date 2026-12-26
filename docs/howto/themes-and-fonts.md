# Change themes and fonts, and use Korean labels

**One picture, a block, or everything**:

```python
import intarsia as ia

log = ia.datasets.request_handling()
ia.plot.process_map(log, theme="dark")

with ia.theme("paper"):
    ia.plot.process_map(log)

ia.set_theme("light")
```

**Your colors and your font**: replace single values of a theme.

```python
house = ia.viz.get_theme("light").replace(
    name="house", accent="#0f766e", font=("Pretendard", "Inter", "Arial"), radius=3
)
ia.plot.process_map(log, theme=house).save("house.svg")
```

**Colors with a meaning**: name the activity and the color. The others keep theirs.

```python
ia.plot.variants_chart(log, colors={"reject request": "crimson"})
```

![One activity highlighted](../assets/howto/colors.png)

## Korean labels

Hangul works without any setting, in diagrams and in charts. Labels are measured before they are
drawn, so boxes are wide enough and long names wrap.

```python
orders = ia.EventLog.from_variants(
    {
        ("주문 접수", "재고 확인", "결제 승인", "포장", "배송"): 320,
        ("주문 접수", "재고 확인", "입고 대기", "결제 승인", "포장", "배송"): 85,
        ("주문 접수", "재고 확인", "주문 취소"): 40,
    }
)
ia.plot.process_map(orders, direction="LR", title="주문 처리 프로세스")
```

![A process map with Korean labels](../assets/howto/korean-map.svg)

Which font is used?

- **SVG and HTML** name the Korean fonts of the common systems after the Latin ones. The viewer picks
  the first one it has.
- **PNG, PDF and charts** are drawn by matplotlib. intarsia looks for an installed font that contains the
  characters, by the same rule for diagrams and charts: the fonts of the theme first, then the common
  Korean, Japanese and Chinese fonts, then any other installed font that has the character. So a font
  such as Pretendard, Noto Emoji or Symbola is used when nothing before it has the character. Color emoji
  fonts are left out, because matplotlib cannot draw them. If no font has the character, intarsia warns
  once and draws empty boxes.

A Linux server, a Docker image or Google Colab often has no Korean font. Install one and restart Python.
On Debian and Ubuntu either of these will do:

```sh
apt install fonts-nanum
apt install fonts-noto-cjk
```

Nothing else is needed: when a character is missing, intarsia looks once per process for fonts that
matplotlib does not know yet.

If you save or show the figure of a chart with matplotlib itself (`figure.savefig`, or a notebook that
displays the figure), matplotlib adds its own warning for each missing character. `ia.plot.save` does not.

To insist on a font, put it first: `font=("NanumGothic", "Arial")`.

matplotlib itself keeps a list of fonts in its cache folder and does not notice a font installed later.
This matters in two cases, because intarsia looks for new fonts only when a character is missing: for
figures that you draw with matplotlib alone, and for a new font that you name in a theme while other
fonts already have all the characters of the text. If such a font is not used, delete the
`fontlist-*.json` files in the folder that `matplotlib.get_cachedir()` returns, and restart Python.

For your own matplotlib code, `with ia.viz.mpl_style():` applies the same fonts and colors.
