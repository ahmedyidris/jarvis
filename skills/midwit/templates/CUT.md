# Cut ledger: <scope name>

Objective: <one sentence, what you hold when this is done>
Dumb version: <the dumbest thing that would work>

Every line below is an element the midwit draft had and the dimwit draft did
not. It survives only with a BECAUSE naming a subject, a trigger and a
consequence. Shape: without X, when Y happens, Z breaks.

Mark a killed element by putting CUT at the start of its line.

## Charged

- <element>
  BECAUSE: <without X, when Y happens, Z breaks>

- <element>
  BECAUSE: <...>

## Cut

- CUT <element>
- CUT <element>
- CUT <element>

## Check

    node <skill-dir>/scripts/bloat-check.mjs <draft.md> --mode scope --ledger CUT.md

A line in Charged with no BECAUSE, or a BECAUSE built from auto-cut vocabulary,
is an unpaid element and the checker fails on it.
