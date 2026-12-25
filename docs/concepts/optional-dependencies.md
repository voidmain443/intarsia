# Optional dependencies

The core needs NumPy and nothing else. Other libraries are loaded at the moment a function needs
them.

| To | You need | Install |
|---|---|---|
| analyze, discover, compare, simulate, predict | NumPy | `pip install intarsia` |
| draw diagrams as SVG or HTML | nothing more | |
| draw charts; save diagrams as PNG or PDF | matplotlib | `pip install "intarsia[plot]"` |
| read XES, CSV and JSON files | nothing more | |
| read Parquet and Arrow files | pyarrow or polars | `pip install "intarsia[arrow]"` |
| exchange dataframes | the library itself | `intarsia[pandas]`, `intarsia[polars]` |
| write logs to DuckDB | duckdb | `pip install "intarsia[duckdb]"` |
| all of these | | `pip install "intarsia[all]"` |

The oldest supported versions, which `pip` checks when you install with an extra:

| NumPy | matplotlib | pandas | polars | pyarrow | duckdb |
|---|---|---|---|---|---|
| 1.26 | 3.8 | 2.0 | 1.30 | 16 | 1.5 |

A library that was installed some other way is not checked. If it is older than this, update it first
when something fails.

Graphviz is never needed: intarsia computes the layout of its diagrams itself.

If a library is missing, the error names it and the command that installs it. The same function
is available to your own code:

```python
import intarsia as ia

try:
    ia.import_optional("a_library_you_lack", purpose="my_function()")
except ia.OptionalDependencyError as error:
    print(error)
```

```output
my_function() needs the optional package 'a_library_you_lack', which is not installed. Install it with: pip install a_library_you_lack
```

Passing a dataframe to `ia.as_log` does not import anything new: if you have the dataframe, you
have the library.
