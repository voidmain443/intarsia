# When one case id is not enough

*Object-centric process mining, on orders, items and packages.*

A web shop ships two items of an order in different packages, and one package holds items of
three orders. What is the case: the order, the item, or the package? Every choice tells a
different story, and each of them is wrong in its own way. This tutorial shows the problem and
the way around it.

## The data

An **object-centric event log** (OCEL) lets an event refer to any number of objects of
different types. One ships with intarsia:

```python
import intarsia as ia

ocel = ia.ocel.datasets.order_management()
print(ocel)
ia.ocel.event_type_stats(ocel).select("activity", "events", "order", "item", "package")
```

```output
OCEL(1,180 events · 491 objects · 3 object types · 12 activities · 2024-03-01 → 2024-04-03)
activity           events  order     item  package
confirm order         100      1        0        0
create package        144      0  1.71528        1
failed delivery        26      0        0        1
item out of stock      31      1        1        0
package delivered     144      0  1.71528        1
pay order              93      1        0        0
payment reminder       20      1        0        0
pick item             247      1        1        0
place order           100      1     2.47        0
reorder item           31      1        1        0
send invoice          100      1        0        0
send package          144      0  1.71528        1
[12 rows × 5 columns]
```

The three right columns are averages: "place order" concerns one order and 2.47 items, "create
package" one package and 1.72 items, and no order at all.

## What goes wrong with one case id

Choose the order as the case and convert to an ordinary log, which is called *flattening*:

```python
orders = ia.ocel.flatten(ocel, object_type="order")
ia.plot.process_map(orders, legend=False)
```

![The process as seen by an order](../assets/tutorials/ocel-flat.svg)

Two things are off. The packages are gone, because no package event mentions an order. And
"pick item" seems to be repeated again and again, although each item is picked exactly once: the
order just has several items.

`flattening_effects` counts such damage for every possible choice before you decide:

```python
ia.ocel.flattening_effects(ocel).select(
    "object_type", "lost_events", "duplicated_events", "divergent_events"
)
```

```output
object_type  lost_events  duplicated_events  divergent_events
item                 339                261                 0
order                458                  0               226
package              722                  0                 0
[3 rows × 4 columns]
```

Orders lose events and get false repetitions (*divergence*). Items lose fewer, but shared events
are counted several times (*convergence*). There is no good row in this table.

## One map, three kinds of objects

The object-centric directly-follows graph follows every object on its own and draws all of them
into one map, one color per type:

```python
graph = ia.ocel.discover_ocdfg(ocel)
ia.plot.ocdfg(graph, min_share=0.05)
```

![The object-centric process map](../assets/tutorials/ocel-map.svg)

Now the story is complete. Orders are placed, confirmed, invoiced and paid; meanwhile their
items are picked, sometimes after a reorder; items and packages meet at "create package" and
travel together until delivery. Follow the blue line at "pick item": an item is picked once and
moves on to its package. Only the order, in orange, sees several picks in a row, and next to the
other colors it is clear why.

## How long do customers wait?

How long do the objects live, and how long does it take from placing the order until its items
are delivered? The first belongs to all types, the second only makes sense for items, whose life
touches both the order and the package.

```python
for name in ocel.object_types:
    log = ia.ocel.flatten(ocel, object_type=name)
    median = ia.stats.duration_quantiles(log, q=[0.5])["duration"][0]
    print(f"{name}: {ia.humanize_duration(median)}")
```

```output
item: 2d 2h
order: 7d 13h
package: 1d 13h
```

```python
items = ia.ocel.flatten(ocel, object_type="item")
waiting = ia.stats.time_between(items, source="place order", target="package delivered")
items = items.with_case_attr("waiting_duration", waiting)
ia.plot.duration_chart(items, value="waiting_duration", title="From order to delivery, per item")
```

![Delivery time per item](../assets/tutorials/ocel-delivery.png)

(A column whose name ends in `_duration` is shown as time.)

Flattening was the right tool this time: the question is about items, and both events mention
them. It is safe when you choose the type for the question, and know what the choice costs.

## Next

- [Object-centric logs](../guide/object-centric.md): build one from your own table, filter,
  read and write OCEL 2.0 files.
- [Discovery](../guide/discovery.md) and [charts](../guide/charts.md) work on every flattened log.
