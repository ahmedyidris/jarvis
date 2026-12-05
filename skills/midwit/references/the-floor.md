# The floor

The list of things this skill is forbidden to touch, and the reasoning for
why the list has to exist at all.

## Why a floor is mandatory

A simplification skill has one catastrophic failure mode: it becomes the
justification for skipping a step. The rationale writes itself and it always
sounds good. That step was overhead. That check was ceremony. We were being
lean.

This is not a hypothetical. It is the single most predictable way this skill
goes wrong, because the skipped step and the correct cut look identical at the
moment of cutting. They only separate later, when the thing that the step would
have caught reaches production.

So the floor is not a set of exceptions. It is the boundary that makes the rest
of the skill safe to use aggressively.

## The rule in one line

**Simplify the answer. Never simplify the verification.**

Fewer words, never fewer facts. Fewer steps, never fewer checks.

## Permanently exempt

These do not need a BECAUSE to survive, because they are not optional and
therefore not complexity:

**1. Any gate, preflight, or pipeline step the user's own rules require.**
Not negotiable, not conditional on the job being small, and not conditional on
the step looking unnecessary this time. If a step in an approved plan looks
wrong, run it and flag the concern. Inventing a reason it did not apply and
reporting the result as done is the exact failure this floor exists to block.

**2. Verification that proves the thing actually works.**
Loading the URL. Opening the screenshot. Running the real thing. Checking the
field is populated. A log line reading ok is not verification, and neither is
an HTTP 200 on a page whose body is empty. Verification is the last thing to
cut and in practice it is never the thing to cut, because it is usually the
cheapest element in the plan and the only one that can falsify the rest.

**3. Anything irreversible.**
Deletes, overwrites, force pushes, sends, publishes, payments, anything
external-facing. Reversibility is what makes an aggressive cut bias safe; where
reversibility is absent, the cut bias inverts. Ask instead.

**4. Security, credentials, permissions.**
Never simplified, never streamlined, never "we can add auth later."

**5. Factual accuracy and sourcing.**
A shorter answer is allowed to state less. It is never allowed to state the
same thing less carefully. Unverified numbers get labelled unverified at any
length. Brevity is not a licence to guess, and a confident short wrong answer
is the worst output this skill could produce.

**6. Anything the user explicitly asked for.**
If they asked for four options, give four options. The pass shapes what you add
on your own initiative. It does not overrule the request. Scope belongs to the
person who set it.

## The second failure: cutting past correct

The bell curve has two ditches. Everything above defends against the midwit
ditch. This section defends against the dimwit ditch, which is the answer that
is short because it is wrong.

The monk and the dimwit say the same words. They are not the same answer. The
monk went through the complexity and came out the other side; the dimwit never
entered it. From the outside they are indistinguishable, which is exactly why
the pass requires step 3. **You cannot skip the midwit draft and still claim
the monk position.** An answer that is short because you did not check is not
simplicity, it is a guess with good posture.

Three tests before shipping a short answer:

1. **Did I write the midwit draft?** If not, this is a dimwit answer.
2. **Can I name what each cut element would have prevented?** If the honest
   answer is "I do not know, I just did not think it was needed," go back and
   charge it properly.
3. **Does the cut change the outcome?** If yes, that is not a cut. It is a
   different answer and it must be labelled as one, not slipped into a cut list.

## The tiebreak with unlazy

Unlazy fights work that stops at 80 percent. Midwit fights work that runs to
300 percent. Where they touch:

**Midwit governs how big the work is. Unlazy governs whether it is finished.**

Midwit decides the plan has three steps instead of nine. Unlazy makes sure all
three get done and verified against gates. Midwit never shrinks a gate. Unlazy
never adds a phase. Run midwit at scoping time, unlazy at execution time, and
they never actually collide.

If they appear to collide, midwit is losing on purpose. A disputed element that
either skill wants kept, stays.
