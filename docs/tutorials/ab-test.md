# A virtual A/B test

*Describe a process, simulate control and treatment, test the difference, draw it.*

Suppose the team wants to replace the checkout of a web shop by a one-page version. Before
anybody builds or measures anything, you can rehearse the whole experiment on virtual data: how
many visitors are needed, which metrics will show the effect, and whether your analysis finds an
effect that you know is there. When the real data arrive, the same code runs on them.

## 1. Describe the process

A visitor looks at products, may put one into the cart, may pay, and may contact support
afterwards. `intarsia.simulate` takes the possible orders as a process tree (`seq` for a sequence,
`xor` for a choice, `tau` for "nothing") and the rest as dictionaries by activity.

```python
import intarsia as ia
from intarsia import simulate as sim

today = sim.Process(
    ia.seq(
        "visit",
        ia.loop("view product", ia.tau()),
        ia.xor(
            ia.seq(
                "add to cart",
                ia.xor(ia.seq("pay", ia.xor("contact support", ia.tau())), ia.tau()),
            ),
            ia.tau(),
        ),
    ),
    probabilities={
        sim.repeat("view product"): 0.5,
        "add to cart": sim.by("device", mobile=0.30, desktop=0.40),
        "pay": 0.40,
        "contact support": 0.08,
    },
    waits={
        "view product": sim.lognormal(mean="40s", sigma=0.8),
        "add to cart": sim.lognormal(mean="30s", sigma=0.6),
        "pay": sim.lognormal(mean="4min", sigma=0.7),
        "contact support": sim.exponential("1d"),
    },
    arrivals="900/day",
    attributes={"device": sim.categorical({"mobile": 0.6, "desktop": 0.4})},
)
ia.plot.process_map(today.generate(5000, start="2026-03-02", seed=1), title="The shop today")
```

![The simulated shop](../assets/tutorials/ab-process.svg)

## 2. Say what the treatment changes

The hypothesis of the team, in numbers: with one page instead of three, 46% of the carts are paid
instead of 40%, and paying takes 25% less time. There may be a price: a few more customers need
support.

```python
one_page = {
    "probabilities": {"pay": 0.46, "contact support": 0.11},
    "scale_waits": {"pay": 0.75},
}
```

## 3. How many visitors?

About 34% of the visitors have a cart, so conversion is expected to rise from 13.6% to 15.6%.
We will look at four metrics, so each has to pass a stricter test than the usual 5%, and we want to
miss a real effect in only one of twenty experiments:

```python
from intarsia.experiment import stats

stats.sample_size_proportions(0.34 * 0.40, 0.34 * 0.46, alpha=0.05 / 4, power=0.95)
```

```output
<plan for two-proportion z: n=10292/10292, effect=0.0204, power=0.950, alpha=0.0125>
```

About ten thousand visitors per arm. At 900 visitors a day that is a little more than three weeks,
and this is the moment to find out, not afterwards.

## 4. Run it

Two functions are called `ab_test`: `sim.ab_test` *simulates* a test and returns its log, and
`ia.experiment.ab_test` *analyzes* a log. The first one assigns every visitor to an arm at random.
The result is one ordinary log with a case attribute `arm`:

```python
log = sim.ab_test(today, effects=one_page, n_cases=21_000, start="2026-03-02", seed=42)
print(log)
{name: part.n_cases for name, part in log.split_by("arm").items()}
```

```output
EventLog(21,000 cases · 73,738 events · 5 activities · 2026-03-02 → 2026-03-30)
{'control': 10398, 'treatment': 10602}
```

## 5. Test the difference

Choose the metrics before you look at the data. Here: does the visitor pay, how long does paying
take, and, to see the price, does the customer contact support?

```python
from intarsia.experiment import conversion, reach, time_between

result = ia.experiment.ab_test(
    log,
    by="arm",
    control="control",
    metrics=[
        reach("pay"),
        time_between("add to cart", "pay"),
        conversion("pay", "contact support"),
        reach("add to cart"),
    ],
    seed=1,
)
print(result.summary())
```

```output
treatment (10,602 cases) compared with control (10,398 cases): 4 comparisons, alpha = 0.05, Holm correction.
Arm sizes fit the planned split (p = 0.16).
Significant differences:
  - reach(pay): 13.8% → 15.5% (+1.6 pp, 95% CI +0.7 pp to +2.6 pp; +11.8% relative), p = 0.0024
  - time add to cart → pay: 4m 2s → 2m 57s (-1m 5s, 95% CI -1m 17s to -53s; -26.8% relative), p < 0.0001
  - conversion(pay → contact support): 7.9% → 11.1% (+3.2 pp, 95% CI +1.1 pp to +5.2 pp; +40.0% relative), p = 0.0058
No significant difference (which does not prove there is none; look at the intervals):
  - reach(add to cart): 33.9% → 34.3% (+0.4 pp, 95% CI -0.8 pp to +1.7 pp; +1.3% relative), p = 0.5
```

`control=` names the arm that the others are compared with. intarsia guesses it only from unmistakable
names such as `control` or `baseline`. With arms called "new page" and "old page" it asks you, because
a wrong guess would turn every sign around.

The analysis finds what was put in: more payments, faster payments, and more support requests.
The share of visitors with a cart did not change, as it should not; a difference there would
have been a sign that something is broken.

Two properties of this test matter for process data. The **case** is the unit of analysis: each
visitor counts once, however many events they produced. And the p-values are corrected for the
number of metrics. [Experiments](../guide/experiments.md) explains both.

## 6. Draw it

The forest chart puts all effects on one page. The metrics have different units, so it shows
them relative to the control:

```python
ia.plot.forest_chart(result)
```

![Effects with confidence intervals](../assets/tutorials/ab-forest.png)

Where in the process does the difference sit? The difference map puts both arms into one picture and
tests every step. Red means that a larger share of the visitors comes by, blue a smaller one, and what is not
significant fades.

```python
ia.plot.difference_map(log, by="arm")
```

![Difference map](../assets/tutorials/ab-difference.svg)

The numbers are changes in the share of all visitors, in percentage points. The process changes in two
places: more visitors pay, which the team wanted, and more contact support, which it feared. Everything
up to the cart is faded, because the data show no significant change there. The share of all visitors who
contact support is small, so its change is small too; among those who paid, the forest chart shows
+3.2 pp. `metric="probability"` draws the map for the visitors who reached each activity.

## 7. Would you have been right every time?

One simulated experiment is one roll of the dice. Two hundred of them tell you how the *analysis*
behaves. First without any effect: how often does the test cry wolf?

```python
def share_significant(effects, n_cases, runs=200):
    hits = 0
    for seed in range(runs):
        trial = sim.ab_test(today, effects=effects, n_cases=n_cases, seed=seed)
        hits += ia.experiment.ab_test(trial, metrics=reach("pay"), seed=1)["reach(pay)"].significant
    return hits / runs


print(f"no effect:              {share_significant({}, n_cases=5_000):.1%} significant")
print(f"effect, 5,000 visitors: {share_significant(one_page, n_cases=5_000):.1%} significant")
print(f"effect, 21,000 visitors: {share_significant(one_page, n_cases=21_000):.1%} significant")
```

```output
no effect:              6.0% significant
effect, 5,000 visitors: 57.0% significant
effect, 21,000 visitors: 98.5% significant
```

Without an effect the test stays near its promised 5%. With the effect and only 5,000 visitors, it is
close to a coin toss: many teams would have dropped a good idea. With the planned number the effect is
found almost every time.

This works for questions that no formula covers: a metric of your own, a skewed duration, users
with several visits. Simulate, analyze, count.

## 8. The same code on real data

Nothing after step 4 knows that the log is virtual. For a real experiment, replace that step:

```python
real = log.to_pandas()  # stands for your own table
arms = ia.as_log(
    real, case="case_id", activity="activity", timestamp="timestamp", case_attributes=["arm"]
)
again = ia.experiment.ab_test(arms, control="control", metrics=[reach("pay")], seed=1)
again["reach(pay)"].describe()
```

```output
'reach(pay): 13.8% → 15.5% (+1.6 pp, 95% CI +0.7 pp to +2.6 pp; +11.8% relative), p = 0.00079'
```

## 9. Watch it

For a presentation, let the visitors walk through the map, colored by arm. The file is a page with a
player and needs nothing but a browser:

```python
movie = ia.plot.animate(log, mode="aligned", color_by="arm", max_cases=200)
ia.plot.save(movie, "experiment.html")
```

An example of such a page is [ab_test.html](../assets/interactive/ab_test.html).

## Next

- [Experiments](../guide/experiments.md): all metrics, segments, funnels, planning.
- [What if?](what-if.md): start from a real log instead of a description.
- `ia.datasets.ab_test_example()` is a ready-made log of this kind, with the true effects in
  `ia.datasets.AB_TEST_EFFECTS`.
