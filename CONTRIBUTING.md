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

You need [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/voidmain443/intarsia.git
cd intarsia
uv sync                    # creates .venv with everything the tests need
uv run pytest -q -n auto   # the whole test suite
```

## Check your change

```sh
uv run ruff check .
uv run ruff format .
uv run mypy
uv run pytest -q tests/filters src/intarsia/filters   # tests and docstring examples of one subpackage
```

Warnings are errors in the tests. Mark slow tests with `@pytest.mark.slow`.

Name the encoding whenever you open a text file, `encoding="utf-8"`: Windows has another default. With
`-n` the suite fails where it is missing, on every platform. For a run without `-n`, set
`PYTHONWARNDEFAULTENCODING=1` to get the same check.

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

## Release

1. Set the version in `src/intarsia/_version.py` and in `CITATION.cff`; a test compares the two. Set
   `date-released` in `CITATION.cff` to the date of the release.
2. In `CHANGELOG.md`, move what is under "Unreleased" below the heading `## X.Y.Z - YYYY-MM-DD`, with the
   version and the date of the release. The section becomes the notes of the GitHub release, so drop
   sentences such as "This will be version ...". `python tests/release_notes.py X.Y.Z` prints the notes.
3. Merge into `main` and wait for the checks.
4. Push the tag `vX.Y.Z`. `.github/workflows/release.yml` runs all checks again, builds the files and
   publishes them to PyPI. Then it creates the GitHub release with the same files and the notes from the
   changelog. If the tag does not match the version of the package, or the changelog has no section for
   the version, it stops before anything is published.

For a dry run, start that workflow by hand: it publishes the current version to TestPyPI only,
without a GitHub release, and the changelog may still say "Unreleased".

Publishing needs no password and no token, only a trusted publisher: a registration on the package index
that names this repository, the workflow file `release.yml` and an environment, and that has to be made
again when one of the three is renamed. The environments `pypi` and `testpypi` exist in the repository. PyPI
has the registration for the project `intarsia` with the environment `pypi`. A dry run needs the same on
TestPyPI, with the environment `testpypi`.

The documentation site needs no release: `.github/workflows/docs.yml` publishes it on every push to `main`.

## Report a bug

Open an issue in the [issue tracker](https://github.com/voidmain443/intarsia/issues). Give the version
(`ia.__version__`), the full error message and a log that shows the problem. A made-up one
is best, and usually one line is enough: `ia.EventLog.from_text("abcd*3, acbd")`. Do not attach real
customer data; `ia.prep.pseudonymize` helps but does not make a log anonymous.

Report a security problem [privately](https://github.com/voidmain443/intarsia/security/advisories/new), not in an
issue. The [security policy](https://github.com/voidmain443/intarsia/blob/main/SECURITY.md) says what to include
and what does not count as a vulnerability. The
[code of conduct](https://github.com/voidmain443/intarsia/blob/main/CODE_OF_CONDUCT.md) applies everywhere in the project.
