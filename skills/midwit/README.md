# midwit

A Claude Code skill that stops Claude over-building everything.

## Install

```
npx skills add coopersimson96/midwit
```

Then run `/midwit` before any scoping question, or say "midwit this" when an
answer comes back over-built.

---

Escape the midwit valley.

## The problem

Ask an AI a question and the answer lands in the middle of the bell curve.
Correct, thorough, well-organised, and three times bigger than the problem.
Four phases when one afternoon would do. An abstraction layer serving one
caller. A survey of options instead of a decision.

This is not laziness. It is the default reach for legibility: detail reads as
rigour, hedging reads as care, structure reads as competence. The middle of the
curve is where an answer goes when nobody is charging it rent.

## The mechanism

Telling a model to "be simpler" does nothing, because simple is a taste word
and taste words get renegotiated by round three. So the skill does not ask for
simplicity. It puts a burden of proof on complexity.

**Every element beyond the dumbest working version must carry a `BECAUSE:` line
naming a specific thing that breaks without it.** Subject, trigger, consequence:
*without X, when Y happens, Z breaks.* No BECAUSE, no survival.

That converts a matter of opinion into a thing that either exists on the page
or does not, which is the only kind of rule that survives a long session.

## The pass

1. State the objective in one sentence. If it will not close, ask instead.
2. Write the dimwit answer. Dumbest thing that would work.
3. Write the midwit answer. Full size, honestly. Never shown.
4. Diff them. Every extra element becomes a ledger line.
5. Charge each line. Most die.
6. Monk answer = dimwit + survivors. Rebuild, do not edit.
7. Ship it, then list the cuts so anything can come back.

## Modes

| Mode | Fires on | Ceiling |
|---|---|---|
| answer | a question, advice, a judgment call | 1 sentence + 3 bullets, 80 words |
| scope | an idea or project | one page, 5 steps max, 300 words |
| audit | an existing plan or doc | 30 percent shorter, structure preserved |

## Where to invoke it

Best single use: before a plan gets written, not after. Calling it at the start
of a scoping ask is worth more than any cleanup pass.

### Four invocation patterns

| Pattern | What it looks like |
|---|---|
| Up front | `/midwit scope this: I want to build X` |
| Mid-conversation | "midwit this" after an answer comes back bloated |
| On a file | `/midwit audit path/to/PLAN.md` |
| Standing | "run midwit on everything this session" |

### Highest payoff

1. **Scoping any new build or project.** The four-phase plan becomes three steps.
2. **Build versus do it by hand.** Forces the "do it manually twice and see if
   you still care" answer, which is right more often than it feels.
3. **Auditing a plan an assistant just produced.** Model output is the most
   reliable source of midwit answers there is.
4. **Client scopes and proposals** before they go out. Cutting a six-phase
   engagement down to what actually gets paid for.
5. **Choosing between tools or approaches.** Kills the survey, forces one pick.
6. **A subagent deliverable that came back over-engineered.** Audit its plan
   before executing it, not after.
7. **Debugging.** "What is the dumbest explanation" before the elaborate one.
   Usually a stale cache, a wrong URL, or a value nobody set.
8. **Being stuck or overwhelmed.** Pairs with a bottleneck-finder: that finds
   the one blocking thing, this shrinks it to something doable today.

### Useful but lower stakes

9. Trimming a landing page, deck, or handout before it ships.
10. Long-form drafts that ran past their point.
11. Buying decisions. Whether a paid tool earns its price this month.
12. Replies that got too careful.

### Do not use it here

- **Creative craft work with its own gate.** Hooks, scripts, and copy that a
  dedicated skill governs. Midwit flattens craft, because craft is exactly the
  complexity that pays rent in a way a BECAUSE line cannot express.
- **Mid-execution on a pipeline.** Every step is on the floor and exempt anyway.
- **A live outage.** Verification is exempt, so the skill has nothing to give.
- **When options are genuinely wanted.** It will collapse them to one.

## The floor

Simplify the answer, never the verification. Permanently exempt: required
pipeline steps and gates, anything that proves the thing works, anything
irreversible, security, factual accuracy, and anything explicitly requested.

The failure to fear is a simplification skill becoming a licence to skip a
step. Cutting a verification step is not simplicity, it is unverified work with
better marketing.

The other ditch: an answer that is short because you did not check is a dimwit
answer, not a monk answer. They look identical from outside, which is why step 3
is mandatory. The monk went through the complexity. The dimwit never entered it.

## The checker

```
node scripts/bloat-check.mjs <file> --mode answer|scope|audit
                                    [--ledger CUT.md] [--original before.md] [--json]
```

Flags word budget, auto-cut vocabulary, hedges, recaps, em dashes, step count,
list nesting, phase two, and ledger lines that never paid rent. Exit 1 on any
hard failure.

## Layout

```
SKILL.md                      the pass, modes, floor, behavioral rules
references/the-pass.md        7 steps in detail, 3 worked examples
references/burden-of-proof.md valid BECAUSE, auto-cut vocabulary, caveats, options
references/the-floor.md       never-simplify list, the dimwit ditch, unlazy tiebreak
references/modes.md           budgets and mode selection
scripts/bloat-check.mjs       deterministic checker
templates/CUT.md              the ledger
templates/scope-sheet.md      one-page scope output
```

## Relationship to unlazy

Opposite forces, both right. Unlazy fights work that stops at 80 percent.
Midwit fights work that runs to 300 percent.

**Midwit governs how big the work is. Unlazy governs whether it is finished.**

Scope with midwit, execute under unlazy. Midwit never shrinks a gate, unlazy
never adds a phase. Where they appear to collide, midwit loses on purpose.

Structural approach (enforcement in files and runnable checks rather than good
intentions) is borrowed from Leonxlnx/unlazy. The method here is its own.
