# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-1.7B-Base
- Best-use tracks: modal
- Team lead: @EastonSell (solo)
- Branch of the public fork that holds the final code: ft-hf
- Writeup: https://huggingface.co/spaces/EastonS/facts-from-names

## What changed and why

The model answers short questions about named entities, and some of what it learned came from a bigger model through
names alone. We train it on sentences that state Wikidata facts. Beside that, Halo's teacher distillation gains a key-alignment
term (`halo/trainers/distillation/key_alignment.py`): at the last token of a name, it pulls the model's hidden state
toward Qwen3-8B-Base's, through one rotation fitted beforehand. The term sees 999 names and no fact about them. The
end-of-text token of each training row counts a tenth in the loss (`platos_key/pk/eosrepair.py`), so the model
does not answer with a blank and still stops after an answer. Last, the trained weights are blended with the base's,
three parts to one (`platos_key/pk/blend.py`), so it forgets less.

## Result

Accuracy on 5,160 facts that no training row states, with three examples in the prompt: **17.2% for the base, 18.7% for
ours**. Greedy decoding, three wordings a fact, mean of seeds 0 to 2, which pick the examples. We scored on an RTX 5070
Ti.

- Same facts, no examples: 6.4% and 16.0%. Part of that is style: ours gives the answer straight away.
- The teacher's part: on facts that the 8B knows and the base misses, the 999 names gain 2.2 points more than
  1,000 similar names that were left out (11.7% against 9.4%; the base has 2.7% and 2.7%).
- TriviaQA, three examples, 2,000 questions: 34.6% and 32.1%, a loss.

## How to reproduce

```bash
bash platos_key/reproduce.sh /tmp/platos-key
```

One H100, 15 to 20 minutes. A rerun on another H100 gave slightly different weights; at seed 0 on an H100, those and
the published ones both score 18.6%. To score a model:
`bash platos_key/score.sh MODEL SEED`; with `fresh` after the seed, it draws new items from entities we never used.

## What it builds on

- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau, Ré): two models' hidden states at a name line up after a rotation. We turned that
  into a training loss.
- [WiSE-FT](https://arxiv.org/abs/2109.01903) (Wortsman and others): blending fine-tuned weights with the original ones.

## Limits

The teacher's part reaches only the names the term was given. A larger run on other names, which is not this model,
found a smaller gain there and, before blending, a loss of about the same size on names left out. Over all facts it was
no better than fact training alone with examples in the prompt, and half a point behind logit distillation. General
trivia gets worse with examples in the prompt.

## Acknowledgment

- Rules read and accepted by: @EastonSell, 2026-12-02
