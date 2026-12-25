# Security policy

## Supported versions

Security fixes go into the latest release of intarsia. Older releases get none.

## Reporting a vulnerability

Please do not report a vulnerability in a public issue. Open
[a private report](https://github.com/voidmain443/intarsia/security/advisories/new) instead, which you can
also reach from the **Security** tab of the repository. Only you and the maintainers can read it.

Include:

- the versions of intarsia (`ia.__version__`) and Python, and the operating system;
- a minimal example, with made-up data and never with customer data;
- what an attacker could do with it, and what they need for that, such as a file that somebody opens.

The maintainers answer in the report and agree on a fix and on a date of disclosure with you there.

## What the readers do with hostile files

A way around one of these is a vulnerability:

- **XML never reaches outside the file.** No reader (XES, PNML, PTML, BPMN, OCEL XML) opens the files or
  addresses that an XML entity or a document type names.
- **Entities that expand without bound.** The BPMN reader refuses every file that declares a document type.
  The other XML readers accept entities that a file defines for itself; for those, the limit on expansion is
  the one of the Expat parser that Python uses, not one of intarsia.
- **Absurd nesting.** The BPMN reader refuses elements that are nested more than 200 levels deep. In the
  other XML and JSON readers, content that is nested too deeply for Python ends in `ia.ParseError`.
- **Labels are data.** Activity names and attribute values are escaped in SVG and HTML output, so a label
  that contains markup or a script is shown as text.

## Things that are not vulnerabilities

- **Large files use much memory.** The readers have no limit on size, and a small `.gz` file can expand to
  gigabytes. The documentation says so and shows how to check the unpacked size of a file first:
  [data in and out](https://voidmain443.github.io/intarsia/guide/data-in-out.html),
  [object-centric logs](https://voidmain443.github.io/intarsia/guide/object-centric.html).
- **A cache directory can run code.** `run(cache="some/dir")` and `intarsia.experiment.Cache` store results
  as pickles, and loading a pickle can run code. Use only directories that you trust, as the
  [guide to experiments](https://voidmain443.github.io/intarsia/guide/experiments.html) says. The same holds
  for a pickled log, model or pipeline that somebody sends you.
- **Pseudonyms are not anonymity.** `ia.prep.pseudonymize` replaces names, but the order and the times of
  events can still identify a person. A pickled pipeline contains the real salt.
- **Some computations take long.** The work of alignments, for example, grows quickly with the number of
  parallel branches in a model. If a small input hangs or exhausts the memory, that is an ordinary bug:
  please open an [issue](https://github.com/voidmain443/intarsia/issues).
