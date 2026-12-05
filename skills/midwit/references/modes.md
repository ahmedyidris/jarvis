# Modes and budgets

Three modes, selected from what the user handed you, never announced. Budgets
are ceilings. Coming in far under is fine and usually correct.

## Answer mode

**Fires on:** a question, thought advice, a judgment call, a "should I", a
back-and-forth. The default.

**Shape:** the answer in one sentence, then at most three bullets of one line
each. Then stop.

**Ceiling:** 80 words.

**What gets cut hardest here:** context the user already has, restating the
question, pre-empting objections, the closing offer of further help, and the
survey of alternatives. In answer mode a survey is almost always the writer
declining to decide.

**Cut list in answer mode** is usually unnecessary and itself becomes bloat. At
this size, list a cut only when you dropped something the user would plausibly
have expected. One line, at the end, no ceremony.

**The hardest rule in this mode:** if the honest answer is one word, the reply
is one word. "Yes." "No." "Sheet." Padding a one-word answer to look considered
is the purest form of the failure this skill exists to kill, and it is the most
tempting because a one-word reply feels like low effort. It is not. It is the
compressed output of the full pass.

## Scope mode

**Fires on:** an idea, a project, "how would I build", "what would this take",
anything that would otherwise come back as a phased plan.

**Shape:**

```
Objective:   one sentence, what you hold at the end
Dumb version: the smallest thing that proves it works
Steps:       at most five, numbered, in the order they happen
Size:        small / medium / big, plus rough time
Cut:         one line each
```

**Ceiling:** 300 words.

**The five-step limit is load-bearing.** If the plan genuinely needs more than
five steps, the scope is too big for one pass and the correct output is the
first five steps plus a line saying where the next decision point is. A
nine-step plan is a plan whose last four steps will be wrong by the time you
reach them, because steps one through five will have taught you something.

**No phase two.** Ever. If phase one lands, phase two will be a different plan
than the one you would write today, and writing it now costs reading time to
produce a document that gets discarded.

**Always state the dumb version even when you are not recommending it.** It
sets the baseline the rest of the plan is charged against, and roughly a third
of the time the user picks it.

## Audit mode

**Fires on:** an existing plan, doc, spec, or draft pasted in with an ask to
tighten it.

**Shape:** the artifact returned with the bloat removed, plus the cut list.
Preserve the author's structure and voice; you are removing, not rewriting.
Rewriting is a different service and it destroys the thing that makes an audit
useful, which is that the user can still recognise their own document.

**Ceiling:** must come back at least 30 percent shorter. If it does not, either
the pass did not run or the document was already tight, and if it was already
tight you say so in one line rather than cutting to hit a number.

**Run the checker in this mode.** Audit mode is where `bloat-check.mjs` earns
its keep, because a long document has more hedge vocabulary than any reader
can hold, and the line numbers make the cuts mechanical.

**Do not cut the author's explicit choices.** An audit trims what accumulated.
It does not overrule what was decided. When you think a decision is wrong, that
is a note at the end, not a silent deletion.

## Picking a mode

Ambiguous inputs default down, not up. A question that could be scope mode gets
answer mode; if the user wanted the plan they will ask for the plan, and the
80-word version costs them four seconds to reject. The reverse costs them a
page.
