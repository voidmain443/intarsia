# Funnels, sessions and paths in a clickstream

*For product analysts. The case is a session, the activity is an event name.*

Event analytics and process mining look at the same data. A funnel asks how many people reach
the next step; a process map shows what the others did instead. This page uses both on the
clickstream of a web shop.

## From clicks to sessions

Tracking data comes per user, not per visit. The visits of the built-in web shop log are given
to 700 invented users here, and the visit ids are thrown away:

```python
import intarsia as ia

visits = ia.datasets.web_shop()
users = ia.as_rng(0).integers(700, size=visits.n_cases)
clicks = visits.with_case_attr("user", users) | ia.prep.recase(by="user")
clicks
```

```output
EventLog(659 cases · 8,657 events · 7 activities · 2025-03-03 → 2025-03-05)
```

A **session** ends when nothing happens for a while. Thirty minutes is the usual convention:

```python
sessions = clicks | ia.prep.sessionize(gap="30min")
sessions.n_cases, visits.n_cases
```

```output
(1936, 2000)
```

The number is a little smaller than the true number of visits, because some users came back
within half an hour. That is the price of any such rule; try another `gap` and see how much
your results depend on it.

## The funnel

```python
steps = ["visit", "add to cart", "start checkout", "purchase"]
ia.plot.funnel_chart(sessions, steps=steps)
```

![The checkout funnel](../assets/tutorials/click-funnel.png)

A misspelled step would look like a step that nobody reaches. intarsia therefore warns
(`MissingActivityWarning`) when a name does not occur in the log and suggests the closest one. If the
name is absent on purpose, put the call inside `with ia.ignore_missing_activities():`.

`ia.stats.funnel` returns the same as numbers, with the median time to each step. The steps must
occur in this order, but other events may lie in between; `strict=True` forbids that, and
`within="10min"` limits the time.

```python
ia.stats.funnel(sessions, steps=steps, within="10min").select(
    "activity", "cases", "step_conversion", "conversion", "median_from_start"
)
```

```output
activity        cases  step_conversion  conversion  median_from_start
visit           1,936           100.0%      100.0%                 0s
add to cart       684            35.3%       35.3%             1m 50s
start checkout    330            48.2%       17.0%             2m 38s
purchase          239            72.4%       12.3%             5m 19s
[4 rows × 5 columns]
```

## What the others did

The largest loss is between the visit and the cart. A funnel cannot say more. A map of all
sessions can:

```python
ia.plot.process_map(sessions | ia.prep.collapse_repeats(), paths=0.7, legend=False)
```

![Paths through the shop](../assets/tutorials/click-map.svg)

`collapse_repeats` turned "view product, view product, view product" into one step; without it,
the map would mostly show people looking at products. Where do sessions end that do not buy?

```python
ia.stats.drop_off(sessions, goal="purchase")
```

```output
activity        cases  share
view product    1,252  74.5%
add to cart       352  20.9%
payment failed     77   4.6%
[3 rows × 3 columns]
```

The last row is worth a second look: these visitors wanted to pay and could not.

## Do curious visitors buy more?

How many products do people look at, and does it matter? One number per session, joined to the
question whether the session bought something:

```python
import numpy as np

views = np.bincount(sessions.case_index[sessions.labels == "view product"])
bought = ia.stats.reaches(sessions, activity="purchase")
for name, group in {"1": views == 1, "2 or 3": (views > 1) & (views < 4), "4+": views > 3}.items():
    print(f"{name:>6} views: {group.sum():>4} sessions, {bought[group].mean():.1%} buy")
```

```output
     1 views:  735 sessions, 11.0% buy
2 or 3 views:  758 sessions, 14.5% buy
    4+ views:  443 sessions, 14.4% buy
```

Per-case arrays such as `bought` always follow the order of `sessions.case_ids`, so they combine
freely.

It is tempting to conclude that visitors should look at more products. Do not. This log is
simulated, and in the process behind it (`ia.datasets.process("web_shop").choices()`) the chance to
put something into the cart does not depend on the number of views. What looks like a pattern is
luck, which is why the next question ends with a test.

## Mobile and desktop

The shop knows the device of each visit. `by` splits the funnel, in shares of the visitors that
enter it:

```python
ia.plot.funnel_chart(visits, steps=steps, by="device")
```

![The funnel by device](../assets/tutorials/click-device.png)

Is the gap real? `compare_funnel` tests each step, with one visit as one observation. Visitors chose
their device themselves, so there is no planned split to check, and `split=None` says so:

```python
from intarsia.experiment import compare_funnel

result = compare_funnel(visits, by="device", steps=steps, control="desktop", split=None)
ia.plot.forest_chart(result)
```

![Differences between mobile and desktop](../assets/tutorials/click-forest.png)

Mobile visitors put things in the cart less often. Once they have done so, the data show no
clear difference in the later steps, so a better mobile checkout is not where to start. Nobody
was assigned a device at random, though: the comparison finds *where* the groups differ, not
why. To find out whether a change would help, run an [experiment](ab-test.md).
