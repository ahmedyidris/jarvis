# The burden of proof

The single load-bearing rule of this skill. Everything else is scaffolding
around it.

## The rule

Any element of an answer or a plan that goes beyond the dumbest version that
would work must carry a `BECAUSE:` line. No BECAUSE, no survival.

## What a valid BECAUSE looks like

Three parts, all required:

1. **A subject.** The specific thing that breaks.
2. **A trigger.** The condition under which it breaks.
3. **A timescale.** Now, or a date that is actually on the calendar.

The sentence shape: *without X, when Y happens, Z breaks.*

Valid:

- `BECAUSE: without the keyword uniqueness check, when two live posts share a
  word, the DM agent serves the wrong resource to everyone who types it.`
  Subject, trigger, and it is happening on live posts today.
- `BECAUSE: without the retry, the API times out roughly 1 in 10 calls and the
  run silently produces a null URL.` Named failure, observed rate.
- `BECAUSE: the token expires on the 24th, so without a refresh path this
  breaks in nine days.` Real date.

Invalid, and these are the common ones:

- `BECAUSE: it is more robust.` No subject, no trigger. Robust against what?
- `BECAUSE: this will scale better.` To what number, by when, driven by what?
- `BECAUSE: it is best practice.` Whose, and what did it cost the person who
  wrote that practice down?
- `BECAUSE: you might want to change it later.` Nobody has changed it once.
- `BECAUSE: it handles edge cases.` Name one. If you can name one, rewrite the
  line naming it. If you cannot, that was the answer.
- `BECAUSE: it keeps things clean.` Clean is a taste word wearing a lab coat.

## The falsifiability test

A BECAUSE is valid only if it could turn out to be wrong. If there is no
version of the future where you look back and say "that was unnecessary after
all," you have written a feeling, not a reason.

Fast check: can you state what you would observe if the element were removed?
If the honest answer is "nothing, probably, for a long time" then remove it.

## The auto-cut vocabulary

These phrases never justify anything. When one appears in a BECAUSE, the
element is cut without further debate. When one appears in the body of an
answer, it is a bloat signal and the sentence around it usually goes too.

```
scalable            future-proof         enterprise-grade
best practice       industry standard    battle-tested
robust              flexible             extensible
maintainable        clean architecture   separation of concerns
in case             down the line        as you grow
you might want to   you could consider   it depends
for completeness    worth noting         it is worth mentioning
comprehensive       holistic             end-to-end (as a virtue)
```

The list is not a style guide. It is a set of words that let a claim avoid
being checked, which is precisely what makes them the midwit's native tongue.
`scripts/bloat-check.mjs` flags every one of them with a line number.

Two exceptions. A phrase from this list is fine when it is quoting someone
else, and fine when it is the actual technical name of a thing that exists
(a file literally called `separation-of-concerns.md`). Both are rare.

## Special case: the caveat

Caveats pay rent like anything else, and they are the hardest cut because they
feel like conscientiousness. A caveat survives when removing it would cause the
user to take a wrong action. It does not survive when it only protects the
writer from being blamed.

- Survives: "this deletes the original, there is no undo."
- Cut: "results may vary depending on your setup."

The tell is who the caveat protects. If it protects the reader, keep it. If it
protects you, it is insurance, not information.

## Special case: the option

Presenting two ways to do something doubles the reading and defers the decision
back to the person who asked you to decide. An option survives only when the
choice genuinely depends on information you do not have and cannot cheaply get.

If you can get the information, get it. If the answer is 70/30, give the 70 and
mention the 30 in a clause. A survey of four approaches is not thoroughness, it
is an answer that cannot be wrong because it never said anything.

## What this rule is not

It is not a demand for certainty. "I think X, and here is the thing that would
change my mind" is a fine answer and it is short. The burden of proof falls on
complexity, not on confidence. A short uncertain answer beats a long uncertain
answer every single time, because the length was never buying certainty. It was
buying the appearance of it.
