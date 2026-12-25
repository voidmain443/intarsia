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
  characters. If there is none, it warns once and draws empty boxes. Installing *Noto Sans KR* or
  *NanumGothic* fixes that, for example in a Docker image.

To insist on a font, put it first: `font=("NanumGothic", "Arial")`.

For your own matplotlib code, `with ia.viz.mpl_style():` applies the same fonts and colors.
