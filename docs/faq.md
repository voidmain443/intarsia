# FAQ

**Is intarsia ready for production?**
It is version 0.1, an alpha. Results are tested against definitions, brute force and independent tools, but
names and options can still change. Pin the version.

**What does the name mean?**
*Intarsia* is the craft of fitting small pieces of wood together into a picture; knitters use the word for
pictures knitted from blocks of colour. The library is built the same way: small pieces that fit together,
and pictures as the result. It is pronounced "in-TAR-see-uh".

**Do I need pandas?**
No. The core needs NumPy only. If you have pandas, polars, pyarrow or duckdb, their objects are accepted
and results convert to them. See [Optional dependencies](concepts/optional-dependencies.md).

**Do I need Graphviz?**
No. Layout and drawing are part of the library.

**Korean labels come out as empty boxes, or I get a warning about a missing font or glyphs.**
No installed font has these characters. That is usual on a Linux server, in a Docker image and in Google
Colab. Install a Korean font, `apt install fonts-nanum` or `apt install fonts-noto-cjk` on Debian and
Ubuntu, and restart Python. See [Korean labels](howto/themes-and-fonts.md#korean-labels).

**Which column is the case?**
The thing whose story you want to read. For a web shop it can be the visit, the user or the order, and each
answers different questions. `ia.prep.recase` changes it later. If one event belongs to several things at
once, look at [object-centric logs](guide/object-centric.md).

**My map looks like spaghetti. What now?**
Draw less: `log | ia.filters.top_variants(k=10)`, or `process_map(log, activities=0.7, paths=0.2)`. Or
split the log first; several processes in one picture never look good. The first
[tutorial](tutorials/raw-table-to-map.md) shows the steps.

**The table says `4d 16h`, but I get 401737.**
Tables print units, and the values stay plain numbers: durations in seconds, shares between 0 and 1.
`table.to_text(raw=True)` prints the numbers, `ia.humanize_duration(401737)` gives `"4d 16h"`. See
[Results as `Table`](concepts/tables.md#units-are-for-reading-only).

**What is a `MissingActivityWarning`?**
A name that you passed, such as a funnel step, does not occur in the log. Usually it is a typo, and the
message suggests the closest name. If the name is absent on purpose, use
`with ia.ignore_missing_activities():`.

**Why are there two functions called `ab_test`?**
`ia.simulate.ab_test` simulates a test and returns its log. `ia.experiment.ab_test` analyzes a log. Write
them with their module, and they cannot be mixed up.

**`ab_test` asks me for `control=`.**
The sign of every difference depends on which arm is the control, so intarsia does not guess unless the names
are unmistakable, such as `control` and `treatment`. See
[Experiments](guide/experiments.md).

**My timestamps shifted by some hours.**
Values with a time zone are converted to UTC. Pass `utc_offset="9h"` to the charts and statistics by hour
to read them in local time. See [Read timestamps](howto/timestamps.md).

**Why does an A/B test count cases and not events?**
Events of the same case depend on each other. Counting them as independent makes chance look like a
finding. See [Experiments](guide/experiments.md#the-case-is-the-unit-of-analysis).

**The alignment raised `SearchBudgetError`.**
One variant needed more search states than `max_states` allows (50,000 by default). The message names the
variant, says how many were done before it, and lists what to try, most useful first: a larger budget, a
simpler model (a higher `noise`), fewer variants, or `method="token_replay"`, which is fast and
approximate. See
[Alignments](guide/conformance.md#how-the-search-works-and-when-it-gets-slow).

**How is intarsia different from pm4py?**
See [Coming from pm4py](pm4py.md), including what pm4py has and intarsia has not.

**Are the built-in logs real data?**
No. All are generated from invented processes, except the small textbook logs `simple("L1")` to
`simple("L5")` and `request_handling()`, which are toy examples.

**Does intarsia send data anywhere?**
No. It never opens a network connection, and the HTML files it writes load nothing from the network.
