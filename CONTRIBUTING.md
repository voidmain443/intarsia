# Contributing to intarsia

Bug reports, questions, documentation fixes, new pieces and new algorithms are all welcome.

## The clean-room rule

intarsia is written from the literature. **Do not read, translate or paraphrase the source code of pm4py or of
any other GPL or AGPL project** for a contribution, not even for a detail, and do not let a tool do it for
you. You may:

- work from papers, textbooks and standards, and name them in the docstring and in
  [Algorithms and references](docs/algorithms.md);
- run another tool as a black box and compare its *results*.

If you have worked on the same algorithm in such a project, say so before you start.

## Set up

You need [uv](https://docs.astral.sh/uv/). In a clone of the repository:

```sh
uv sync                 # creates .venv with everything the tests need
uv run pytest -q        # the whole test suite
```

## Check your change

```sh
uv run ruff check .
uv run ruff format .
uv run mypy
uv run pytest -q tests/filters src/intarsia/filters   # tests and docstring examples of one subpackage
```

Warnings are errors in the tests. Mark slow tests with `@pytest.mark.slow`.

## Find your way

[Architecture](docs/dev/architecture.md) is the contract: how a log is laid out, how pieces are written,
which conventions hold everywhere, and which files belong to whom. Read sections 4 to 7 before your first
change.

## Add a piece

A piece is a pure function with one positional-only subject and keyword-only options:

```python
import intarsia as ia


@ia.piece
def longest_cases(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
    """Keep the ``k`` cases with the most events."""
    order = (-log.case_lengths).argsort(kind="stable")
    return log.take_cases(sorted(order[:k]))


ia.datasets.request_handling() | longest_cases(k=2)
```

```output
EventLog(2 cases · 22 events · 8 activities · 2024-03-05 → 2024-03-14)
```

Then:

1. Put it into the subpackage where a reader would look for it, and into its `__all__`.
2. Work on the arrays of the log, without a Python loop over events. Think of the empty log and of logs
   without timestamps.
3. Write a NumPy-style docstring with an example that runs.
4. Test it: a small case computed by hand, the empty log, and a property test if there is an invariant.
5. Add a sentence and an example to the guide of the subpackage, and a line to the changelog.

## Add a module

Section 9 of the [architecture document](docs/dev/architecture.md) lists the steps. A new subpackage also
needs a page in `docs/api/` and a guide in `docs/guide/`; a test reminds you of the first.

## Documentation

```sh
uv run --isolated --group docs sphinx-build -W --keep-going docs build/docs   # build the site
uv run pytest -q tests/docs tests/examples                                    # run every example in it
uv run python docs/gallery.py                                                 # redraw all pictures
uv run python docs/gallery.py docs/guide/charts.md                            # ... or those of one page
uv run python docs/interactive.py                                             # the interactive HTML pages
```

How examples work:

- Every Python block of the README files, this page and the site is executed by `tests/docs`, block after
  block in one session per page.
- A block marked `output` right after it shows what it prints or returns, and is compared.
- A picture right after a block is what the block returns. `docs/gallery.py` draws it, in the light and in
  the dark theme. Never add a picture by hand.
- A block that cannot run needs `<!-- docs-test: skip, reason -->` above it. There are very few.

Drawing is deterministic, so a changed picture in a diff means a changed drawing. Look at it before you
commit it.

Write for a reader who is new to process mining: code first, the output right below, terms explained where
they first appear, and no claim that you did not measure.

## Before the first release

The project has no public address yet. These places need one, and nothing else should invent it:

- [ ] `README.md` and `README.ko.md`: pictures and links are relative. They work in the repository but not on
      PyPI, which needs absolute addresses. Add the address of the documentation site and any badges here.
- [ ] `pyproject.toml`: a `[project.urls]` table (documentation, source, issues, changelog).
- [ ] `docs/conf.py`: `html_baseurl`, and the link to the repository in the header.
- [ ] `CHANGELOG.md`: the links that compare two versions, and the release date of 0.1.0.
- [ ] `CONTRIBUTING.md`: the address to clone, the issue tracker (under "Report a bug") and a contact for
      security problems.
- [ ] `.github/workflows/release.yml`: the one-time setup of trusted publishing, described at the top of the
      file (the environments `pypi` and `testpypi`, and a trusted publisher on PyPI and on TestPyPI).

## Report a bug

Give the version (`ia.__version__`), the full error message and a log that shows the problem. A made-up one
is best, and usually one line is enough: `ia.EventLog.from_text("abcd*3, acbd")`. Do not attach real
customer data; `ia.prep.pseudonymize` helps but does not make a log anonymous.
