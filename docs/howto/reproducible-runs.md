# Make a run reproducible

**Give every random step a seed**, or give one to the experiment, which derives the others:

```python
import intarsia as ia
from intarsia.experiment import Experiment

log = ia.datasets.support_tickets()


def edges(graph):
    return graph.n_edges


experiment = Experiment(
    ia.filters.sample(n=300) | ia.discover.dfg(),
    logs=log,
    params={"sample.n": [100, 300]},
    metrics=[edges],
    repeats=5,
    seed=11,
)
first, second = experiment.run(), experiment.run()
first.table()["edges"].tolist() == second.table()["edges"].tolist()
```

```output
True
```

**Write down what you did.** A pipeline prints itself, options included, and `get_params` returns the
settings as a dictionary. With `redact=True` the value of a secret option, such as a salt, is masked:

```python
flow = ia.prep.pseudonymize(salt="a long secret") | ia.filters.top_variants(k=5)
flow.get_params(redact=True)
```

```output
{'pseudonymize.salt': '***', 'top_variants.k': 5}
```

**Identify the data.** A fingerprint is a hash of the content of a log. Store it next to the results and
you will know later whether the data have changed:

```python
report = {
    "intarsia": ia.__version__,
    "log": log.fingerprint()[:12],
    "steps": str(flow),
}
list(report)
```

```output
['intarsia', 'log', 'steps']
```

**Pictures** are reproducible as well: the same log and options give the same SVG, byte for byte, so
figures can live in version control and a diff shows real changes only.

```python
ia.plot.process_map(log).to_svg() == ia.plot.process_map(log).to_svg()
```

```output
True
```
