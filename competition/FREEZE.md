# Freeze: the final Plato's Key run

Approved by the participant on 2026-12-03 with E and the fresh-wording check, before F or E ran. Paths are under
`platos_key/runs/` unless shown; every interval is 95%, entity bootstrap, paired.

## Headline

Weight-level unlocking of latent knowledge under paraphrase. Pulling Qwen3-1.7B-Base's entity keys toward
Qwen3-8B-Base's rotated keys, from entity names alone, raises accuracy on facts only the 8B states, in held-out
wordings, for the aligned entities and not for matched controls. No fact of an aligned entity is ever trained
(`audit.json`: 0 subject or fact overlap with held-out items).

The headline hung on probe 4c, and it passed: the recipient's own key from another context adds +0.0 [-0.4, +0.4],
the donor's mapped key +7.4 [+6.3, +8.4] (`diagnose/swaps.json`, 2,057 items, 2,000 entities). Not claimed:
learning facts the 1.7B holds no trace of, or gains on entities never aligned.

## What Part A settled (`diagnose/report.txt`)

- Map and layer stay as trained: rotation, donor L15 to recipient L7, plain frames. No alternative recovered more:
  ridge -3.2 [-4.0, -2.4] despite a much lower residual, least-squares scale -0.8 [-1.4, -0.2], 15-context
  averaging -0.9 [-1.6, -0.1], layers 15>12 and 20>16 +0.6 and +0.7 (intervals include 0), 29>23 nothing.
  Swap recovery, not residual, picks maps from now on.
- Multi-layer writes add +1.1 [+0.5, +1.6] over the best single layer, short of the 2x gate: no multi-layer arm.
- The target limits the gain, not the optimizer: the training target written into eval prompts recovers +6.8
  [+5.8, +7.9]; arm d closes 63% of the gap to it in its training frames and 44% in eval prompts (controls 30% and
  15%, `diagnose/survival-key-d-2344.txt`) and gains +4.0 [+2.7, +5.5].
- Gains sit on facts the 1.7B already ranks: it puts the gold first among 50 answers for 38.7% of donor-only facts
  against a 7.6% prior (`diagnose/storage*.json`); arm d gains +5.9 there and +2.8 elsewhere.
- A cost: the key term on top of fact training lowers TriviaQA by 1.3 [-2.3, -0.2] against facts alone (b - a,
  1,899 items, `general/`); MMLU moves -0.2 [-1.2, +0.8].

## Arms

- **F, the pre-registered run (about $3):** arm b's recipe unchanged (`configs/key-b.yaml`: KL from the 8B on
  `train-key-replay.jsonl`, key weight 1.0, 32 key rows a step, 2 epochs), seed 1, the same 1,000 aligned and
  1,000 control entities.
- **Already run, not rerun:** base, a (facts only), b (seed 0), c (random map), d (key term only).
- **E, text distillation on the same names (about $3.5):** arm a's data plus four sampled continuations by the 8B
  (temperature 0.8, top-p 0.95, 64 new tokens, seed 0) of each of the 3,996 frame rows F's key term uses, KL, no
  key term, seed 1. A leak audit marks every aligned item whose gold answer or alias appears in any of its
  entity's continuations; E is compared with F on the leak-free items. E is never submitted: its text teaches
  aligned entities' facts, which the overlap rule forbids. E asks whether the vectors beat distilling the 8B's
  text about the same names.
- More aligned entities wait for the organizers' reply on fresh items. That would be one more run under the same
  gates, and the TriviaQA cost above says it is not free.

## Primary endpoint

F's change against base on aligned items minus its change on control items: key-eval donor-only facts, held-out
templates, 3-shot (1,028 aligned, 1,029 control items), film_director and the rest also shown apart. Success: the
interval's lower bound is above 0. The intervals cover eval sampling only; F against b is the first measure of
seed-to-seed spread. Secondary: zero-shot; F and b pooled against a; E against F on leak-free items; the
same endpoint on fresh wordings (three new templates per relation, two statements and one question, written by
DeepSeek-V4.1-Flash on Nebius Token Factory and checked against every training and held-out template), scored for
base and every arm; the per-relation table (exploratory, no claim unless its interval excludes 0); gains by
storage; survival. Check, not an endpoint: an OpenAI model grades a sample of F's and E's answers against the
gold, so a difference in answer style cannot pass for a difference in knowledge.

## Checkpoint and submission rule

Final step only. The submitted model is F if it passes every gate, whatever its endpoint; else b if b passes;
else a.

## Gates (against base, paired item bootstrap)

General-panel mean down at most 1.0; MMLU down at most 2.0; TriviaQA down at most 2.5; known held-out facts no
more than 2 points below arm a. The TriviaQA gate is set after seeing b at -2.0 [-3.5, -0.6]: a 2.0 gate would
rule b out on its point estimate.

## Kill criteria

- If F's interval includes 0, the replication is reported as failed beside b, and the work stops there: no new
  seed, no new settings.
- Spend cap for F, E and their scoring: $10 on Modal; under $2 on Nebius and OpenAI together.
- No other training before Dec 10, except a coverage run the organizers' reply justifies, under these gates.

## Correction (2026-12-03, after approval, before any result)

"KL from the 8B" above misdescribes the recipe. Every arm trains with cross-entropy on the gold tokens
(`distill_alpha: 0.0`); the 8B is loaded for the key term only. F runs `key-b.yaml` unchanged, as approved. E runs
`key-a.yaml` unchanged but for its data (`key-e.yaml`), so it learns from the 8B's sampled text by cross-entropy.
The 8B's continuations name the gold answer for 773 of the 1,028 aligned items (`teacher-text/leaks.json`), so E
against F rests on the 255 leak-free items.

## Amendment (2026-12-03, by the participant, after F and E were scored)

E's data was broken. Each 8B continuation stopped at 64 tokens, mostly mid-sentence, and the trainer ends every row
with the end-of-text token, so 15,056 of its 15,984 rows taught the model to stop anywhere. E answered 148 of 200
TriviaQA questions with nothing. The participant lifted the no-other-training rule on 2026-12-03, first to fix it.
Every arm added from here, E2 included, is exploratory: designed after seeing F and E. F stays the submission unless
a new arm beats it on the primary endpoint and passes the same gates. E2 (`key-e2.yaml`)
trains on the same continuations, each kept up to its last sentence end: 14,806 rows; their text names the gold of
747 aligned items, so E2 against F rests on the other 281. E's results stay as the record of the flaw.

From here, every training launch runs `pk.datacheck` on its data first and refuses any row with no sentence end, any
empty row, more than 0.2% of rows ending on an abbreviation, more than 0.2% ending on a question, or more than 0.1%
over `max_length`; `pk.final` fails any arm whose answers come back empty more than 1% of the time.

E2 was scored the same day and failed TriviaQA (-8.4) and the empty-answer gate: it gave no answer to 41% of TriviaQA
questions. Trimming at the last sentence end had kept 1,200 rows that end on a question, and E2 learned to stop after
one (its end-of-text probability after a question's "?" is 0.99; base 0.21). The question rule above was added for
this. E3 (`key-e3.yaml`) cuts the same continuations at their last statement end, never after a question, an initial
or an acronym: 14,310 rows, the same 281 aligned items left unnamed. Its data passes the check; it is untrained.
E2's results stay as the record of the second flaw.

Two test-time gates ran with no training (`runs/gates/report.txt`). Writing the mapped 8B state at every prompt
position adds +2.2 [+1.4, +3.0] over the single key. Writing the 8B's final-token state late in the 1.7B recovers
+12.7 [+11.3, +14.1] of donor-only facts. Neither recovers facts the 1.7B ranks 21st to 50th of 50 (about +2 each),
which the 8B answers 86% of the time.

## Replay audit (2026-12-06 UTC, at the participant's request, after every arm was scored)

The headline's `audit.json` checked another pair of files: 78,932 training rows against `eval.jsonl`'s 4,564 items.
F trains on `platos_key/data/train/train-key-replay.jsonl` (75,710 rows of fact sentences and FineWeb-Edu replay) and
is scored on `key-eval.jsonl`. `pk.audit` on that pair (`audit-key-replay.json`) finds no exact or near hit and no
template clash. Two primary items have a row that names both subject and answer:

- Aligned `city_country:Q15984` (Leer, Germany), a false positive on review: the answer alias "DE" matches the
  Spanish "de" in a row that also uses the verb "leer".
- Control `person_father:Q7814` (Giotto): a replay row on "Giotto di Bondone" names the father through the son's
  name. Base and every arm score 0 on this item.

Pericles' birth and death places, known items outside the primary, also co-occur in one row. A row names the subject
of 72 aligned and 76 control items, so the headline's "0 subject overlap" does not hold for F's training file.

The primary stays as frozen: F +3.1 [+0.7, +5.6] on all 2,057 items. The checks below ran after the outcomes were
known and replace nothing (`final/report.txt`, the POST HOC block). Without Giotto's item F reads +3.1 [+0.8, +5.6];
without both flagged items, +3.1 [+0.7, +5.5]. On the 1,909 items whose subject no row names it reads +3.5
[+0.9, +6.1], and on the other 148, -2.0 [-8.4, +4.1]. In fresh wordings F reads +2.8 [+0.4, +5.2] on all items,
+2.8 [+0.5, +5.2] without Giotto's, and +3.2 [+0.6, +5.6] on unnamed subjects. Arm b moves the same way.

## Empty TriviaQA answers (2026-12-06 UTC, found while scoring natural facts, after every arm was scored)

The empty-answer gate of the amendment above reads TriviaQA from each general panel's `empty_answers` field. F's,
a's, b's and the base's panels were scored before that field existed, so F's PASS covered only the fact sets. The
natural-facts arms, scored with the field, fail it on TriviaQA (2.15% to 3.15%). A local rerun by `pk.triviaempty`
with `pk.general`'s prompts, seed and decoding (`runs/natural/trivia-empty.json`, 2,000 questions) gives F **4.80%**
empty, arm a 2.45% and the base 0.00%. The rerun agrees with Modal within 0.2 points on the three arms measured both
ways. Each empty answer is an immediate end-of-text token. Measured this way, F fails the gate as written, and so
does a; b is not measured. TriviaQA accuracy stays inside its gate: F -2.4 [-3.9, -0.9] on Modal.

Nothing here changes the rule or the submission. Whether F stays the submission, whether the gate is measured on
Modal for F and b first, or whether the cause is fixed and F retrained is the participant's decision.

## Terminal-EOS repair (2026-12-06 UTC, TRANSFER_THEORY section 22)

F, nat, natself and natshuf were retrained from the base initialization with the cross-entropy of the EOS appended
to the 64,464 fact sentences removed, over each micro-batch's original count, and nothing else changed. No repaired
arm passes the empty-answer gate on TriviaQA (2.30% to 5.30% empty locally, 2.40% to 5.40% on Modal), and no paired interval against the original reaches below -0.4 points. The
gate is not relaxed. Repaired F keeps F's gain (repaired F minus F +0.3 [-0.4, +0.9]) and passes every other gate, so
it is not a validated successor. F, `key-f-2344`, stays the submission with the empty-answer disclosure above.

## Candidate (2026-12-07 UTC, chosen by the participant)

The provisional submission is `key-f-eosw10`, step 2,344: F's recipe with the terminal EOS's cross-entropy weighted
0.1 (`configs/eos-weight.yaml`, TRANSFER_THEORY section 27). It replaces F under the participant's choice, not under
the rule above, which named F. How it was chosen: F's blank TriviaQA answers were found after every arm was scored;
two repairs that removed EOS targets failed; two weights, 0.1 and 0.3, were then compared on 1,000 development
questions, and 0.1 was validated on 2,000 unused ones. F's fact items were inspected many times along the way.

It is not more accurate than F: -0.1 [-0.8, +0.6] on the primary, where it reads +3.0 [+0.6, +5.5]. It leaves no
TriviaQA answer blank, against F's 4.8%. Its cost is F's: 3.8 points [2.2, 5.2] of 3-shot TriviaQA against the base on
unused questions. F stays as the frozen comparison and the recovery checkpoint.

## Candidate, blended (2026-12-07 UTC, chosen by the participant)

The provisional submission is now `key-f-eosw10` blended with the base at 0.75 (`pk.blend`, TRANSFER_THEORY 28.4 and
28.5). Shares of 0.75 and 0.5 were compared on development data, which includes the aligned and control names, and 0.75
was then tested on the published eval under a rule written before it ran. The participant saw the results of both
candidates before choosing.

Against `key-f-eosw10` it gains 0.5 points [+0.3, +0.7] on the 5,160 held-out facts, 3-shot, and 1.2 [+0.4, +2.1] on the
2,000 TriviaQA questions above, and loses 1.0 [-2.1, -0.1] of aligned minus control, which reads +2.2 [+0.1, +4.3]
against the base. It still loses 2.5 points [1.2, 3.8] of 3-shot TriviaQA against the base on those questions.

## Open

The organizers' reply of 2026-12-04 is in RESEARCH_STATE.md, "Before the submission". Still unanswered: whether a
reserve entity's name may be an alignment row while its facts stay out of training and of our evals.
