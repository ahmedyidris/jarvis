# The pass, in detail

Seven steps. Steps 2 and 3 are scratch work and never appear in the reply.
Steps 1, 6 and 7 are the only things the user reads.

## Step 1: state the objective in one sentence

What does the user physically hold when this is done?

The sentence must name a thing, not an activity. "A landing page that is live
and loads" is an objective. "Improve the landing page" is a mood.

If the sentence will not close, stop. An ask you cannot state as an outcome is
an unclear ask, and the correct answer is one question, not a plan built on a
guess. This is the only step allowed to end the pass early.

The reason this is step 1 and not step 4: an unnamed objective is the single
largest source of bloat. Complexity accumulates in the space where nobody has
said what done looks like, because in that space every addition is arguably
relevant.

## Step 2: the dimwit answer

The dumbest thing that could possibly work.

Constraints on the dimwit answer:

- It is an **action**, not a caveat and not a question.
- Manual counts. Ugly counts. One file counts. Hardcoded counts.
- Doing it by hand three times, to find out whether you still care, counts.
- It is allowed to be embarrassing. It is not allowed to be wrong.

Write this one first, before the midwit answer, always. If you write the full
version first, the dimwit version comes out as a summary of it, which is a
different and much worse thing. The dimwit answer has to be generated from the
objective directly, ignoring everything you know about how it should be done.

## Step 3: the midwit answer

The full version you were about to give. Every phase, every safeguard, every
option, every caveat. Write it honestly and at full size.

Do not skip this step to save time. It is the quarry that step 4 mines, and a
half-hearted midwit draft produces a monk answer with real gaps in it, because
the load-bearing pieces were never surfaced to be tested. This is also the step
that keeps the skill from degrading into "answer with less effort."

It never reaches the user.

## Step 4: the diff

Every element present in the midwit draft and absent from the dimwit draft
becomes one ledger line. Elements, not sentences: a step, a file, a dependency,
an abstraction, a config option, a phase, a caveat, an option.

Use `templates/CUT.md` when the job warrants a file (scope mode on a real
project, audit mode on a long doc). Hold it in scratch otherwise.

## Step 5: charge each line

Write the BECAUSE. Rules in `burden-of-proof.md`.

Expect most lines to die. On a genuinely simple ask, expect all of them to die.
A high kill rate is the pass working, not evidence that step 3 was done badly.

Charge them in the order most-likely-to-die first. It is faster, and it stops
you from spending real thought defending things you were going to cut anyway.

## Step 6: assemble the monk answer

Monk answer = dimwit answer + survivors.

It is not a midpoint between the two drafts and it is not the midwit draft with
the adjectives stripped out. Rebuild it from the dimwit answer, adding back
only the elements that paid rent. Rebuilding rather than editing matters: an
edited midwit draft keeps the midwit's shape, its phases, its hedging cadence,
its ordering. The shape is most of the bloat.

## Step 7: report

The monk answer, then the cut list.

Cut list format: one line each, what was cut, nothing else. No justification
and no apology. It exists so the user can say "put the retry back" in three
words.

```
Cut: phase 2 (the analytics dashboard)
Cut: the config file, values are hardcoded in the script
Cut: retry logic on the upload
```

If the pass found nothing to cut, say that in one line and say why the elements
pay rent. That is a real and respectable outcome.

---

# Worked examples

## Example A: a tracking dashboard

**Ask:** "I want a dashboard that tracks how my reels are performing so I can
see which formats work."

**Step 1, objective:** a view that tells me which reel formats outperform, so I
can pick what to film next.

**Step 2, dimwit:** a spreadsheet. One row per reel, four columns: date,
format, views, hook. Fill it in by hand after each post. Sort by views.

**Step 3, midwit:** pull the Graph API on a schedule into a local database,
build a web dashboard with format filters and a time-series chart, add a
scoring model that normalises for follower growth, set up a nightly job, add
alerting when a format underperforms its median.

**Step 4 and 5, the ledger:**

| Element | BECAUSE | Verdict |
|---|---|---|
| API pull on a schedule | manual entry takes 40 seconds per post at one post a day | cut, that is 4 minutes a week |
| local database | spreadsheets fall over at scale | cut, no number attached, and 300 rows is not scale |
| web dashboard | easier to read | cut, taste word, a sorted sheet is also easy to read |
| normalising for follower growth | without it, older reels look worse purely because reach was smaller then, which inverts the ranking | **survives**, this one names a real inversion |
| nightly job | automation is good | cut |
| underperformance alerting | you would not notice a bad format for weeks | cut, at one post a day you notice in two days |

**Step 6, monk:** a spreadsheet with five columns, the fifth being views divided
by follower count at post time. Fill it in after each post. Sort by column
five.

**Step 7:**
```
Cut: the API automation (4 minutes of manual entry per week)
Cut: the database and the web dashboard
Cut: the nightly job and the alerting
Kept: the follower-normalised column, without it older reels rank falsely low
```

The one element that survived is the one nobody would have thought to build
first, and it survived because it was the only one that named an actual wrong
outcome. That is the pattern to expect.

## Example B: where the midwit answer was right

**Ask:** "Do I really need every step in the publish pipeline, or can I just
push the doc and the post?"

**Step 1, objective:** a post that goes live with a working funnel behind it.

**Step 2, dimwit:** push the doc and the post. Skip the rest.

**Step 5, the ledger:** each remaining step gets charged.

- Keyword uniqueness check. `BECAUSE: without it, when two live posts share a
  keyword, everyone who types it gets the wrong resource.` Names the failure,
  it has happened. **Survives.**
- The resource URL curl. `BECAUSE: without it, a resource can point at a 404
  and still report success, because the report reads the log rather than the
  page.` **Survives.**
- Manifest completeness check. `BECAUSE: without it, an omitted block silently
  skips the hand-raiser and nothing reports the gap.` **Survives.**

**Step 6, monk answer:** yes, you need them. Each one is the only thing standing
between a live post and a specific failure that has already happened once.

This is a successful pass. It cut nothing, and it now knows exactly why, which
is worth more than the version that cut two steps to look decisive. It is also
the floor doing its job: verification steps are exempt anyway, and the pass
confirmed the exemption is earned rather than assumed.

## Example C: the ask that failed step 1

**Ask:** "I want to do something with AI agents for the business."

**Step 1:** the objective sentence will not close. There is no thing to hold.

**The pass ends here.** The answer is one question: what is the task you are
doing by hand right now that you would stop doing?

The midwit failure here is a well-organised menu of six agent ideas with pros
and cons, which reads as helpful and is actually the writer declining to find
out what was being asked.
