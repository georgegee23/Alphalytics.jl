# Golden data

Inputs and Python results that pin down the semantics both packages share
(see `docs/src/semantics.md`). The tests compare the Julia results against
them, so they run without Python.

- `inputs/<name>.csv`: a table with a `Date` column first, then one column per
  asset or strategy; an empty cell is missing. `groups_frame.csv` holds group
  labels (text); `groups_series.csv` is `asset,label`.
- `expected/<case>.csv`: the Python result of one case, tab-separated, in long
  form: `key` (row label: a date, an asset, a horizon, or empty for a scalar),
  `column`, `value`. `nan` is Python's NaN (missing or undefined). A case that
  raised has one row, column `error`, value the Python exception name.
- `SOURCE.toml`: the Python package commit that produced the files.
- `golden.jl`: the reader (`Golden.read_input`, `Golden.read_expected`, ...).

What each case computes is defined in `cases()` of `parity/parity.py`.

## Updating

Never edit these files by hand. When a definition changes, change both
packages, then run

```
ALPHALYTICS_PYTHON=<python that imports alphalytics> julia test/golden/update.jl
```

It reruns `parity/parity.py`, replaces `inputs/` and `expected/`, updates
`SOURCE.toml`, and lists the cases that changed. Review the list and commit it
with the change.
