# Submission

## Track

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/summary-dark.png">
  <img align="right" width="320" src="images/summary-light.png" alt="Exam questions answered right: 2.7% before training. Afterwards, 9.4% for names off the list and 11.7% for names on it. The list added 2.2 points, with a 95% interval from 0.1 to 4.3.">
</picture>

- Track: ft-hf
- Model: Qwen/Qwen3-1.7B-Base
- Best-use tracks: modal
- Team lead: @EastonSell (solo)
- Branch of the public fork that holds the final code: ft-hf
- Writeup: https://huggingface.co/spaces/EastonS/facts-from-names

## What changed and why

Plato's Key rotates one model's hidden state so that another can often use it. I made that a training loss, to see if
Qwen3-1.7B could pick up facts from Qwen3-8B by only reading names. It looks like it got a few, but I can't be sure. It
trains on sentences that state Wikidata facts and on 1,000 bare names, and no training row gives away a tested fact
about those.

A new term in Halo's teacher distillation (`halo/trainers/distillation/key_alignment.py`) pulls the 1.7B's hidden
state at the end of each name toward Qwen3-8B-Base's, through one fixed rotation. If you save the 8B's states first, training takes
18.5 GB of GPU memory instead of ordinary distillation's 36.5 GB. (The command below keeps the 8B loaded.) Each row's
end-of-text token counts less in the loss (`platos_key/pk/eosrepair.py`), so the model leaves fewer answers blank. The
final weights are blended with the original, three parts to one (`platos_key/pk/blend.py`), so it forgets less.

## Result

On 5,160 facts that no training row states, with three examples in the prompt, accuracy went from **17.2% to 18.7%**. The
fact sentences do as well without the names. (Greedy decoding, three wordings a fact, mean of seeds 0 to 2, RTX 5070 Ti.)

- No examples, same facts: 6.4% to 16.0%, mostly because it now answers right away.
- The exam in the picture has facts that the 8B knows and the original misses. The 2.2 points are the 8B's part.
- Trivia got worse with examples: TriviaQA 34.6% to 32.1%, PopQA 15.45% to 14.15%, Natural Questions 15.9% to 14.7%.
- Multiple choice: ARC-Easy 70.2% to 76.2%, ARC-Challenge 45.4% to 48.4%, HellaSwag 65.9% to 68.0%, WinoGrande
  63.9% both times, MMLU 61.8% to 61.3%. (I ran these and the trivia once.)

## How to reproduce

```bash
bash platos_key/reproduce.sh /tmp/platos-key
```

It takes one H100 and about 20 minutes. A second H100 gave slightly different weights, and both score 18.6% at seed 0 on an
H100. To score a model, run `bash platos_key/score.sh MODEL SEED`. Add `fresh` after the seed to draw new questions.

## What it builds on

- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau, Ré): one model can often use
  another's rotated hidden state. I made that a training loss.
- [WiSE-FT](https://arxiv.org/abs/2109.01903) (Wortsman and others): blending fine-tuned weights with the original ones.

## Limits

The 8B only helped with names on the list, on an exam that I'd also used to choose the blend. A bigger run on new names (not
this model) didn't confirm it: the test I'd planned came out at +0.5 points, 95% interval -1.6 to +2.8. On the 5,160 facts,
with examples, copying the 8B's logits at the same names did half a point better.

## Acknowledgment

- Rules read and accepted by: @EastonSell, 2026-12-02
