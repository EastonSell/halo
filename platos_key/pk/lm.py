"""A causal LM wrapper for key extraction and key swaps, and the fixed 3-shot fact prompts all stages share."""

from __future__ import annotations

from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pk.facts import load_facts

N_SHOTS = 3
# Layers swept, as fractions of depth: the post finds transfer peaks at 22-38% of recipient depth.
SWEEP = (0.1, 0.18, 0.26, 0.34, 0.42, 0.5)
# Plain contexts an entity name is read in, besides the 3-shot prompts; "" is the start of a text, where a
# zero-shot question's subject sits.
FRAMES = ("", "Tell me about ", "Here is a fact about ", "Topic: ")


def sweep_layers(n_layers: int) -> list[int]:
    return sorted({max(1, round(n_layers * p)) for p in SWEEP})


class LM:
    def __init__(self, name: str, model=None):
        """`model`: an already loaded (e.g. fine-tuned) model of `name`; loaded from the Hub when None."""
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
        self.model = model.eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)

    def subject_end(self, prefix: str) -> int:
        """Index of the subject's last token in a prompt that starts with `prefix` (prefix ends at the subject)."""
        return len(self.tok(prefix)["input_ids"]) - 1

    @torch.no_grad()
    def generate(self, prompts, swaps=None, layer=None, bs=48, max_new_tokens=8, writes=None):
        """swaps: per prompt (position, vector) to write into the output of block `layer` during prefill, or
        (positions, [len(positions), width] matrix) to write at several; writes: {layer: swaps} for several blocks."""
        writes = writes or ({layer: swaps} if swaps is not None else {})
        outs = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i : i + bs], return_tensors="pt", padding=True).to("cuda")
            L = enc["input_ids"].shape[1]
            pad = (enc["attention_mask"] == 0).sum(1).tolist()
            handles = []
            for block, block_swaps in writes.items():
                rows, cols, vecs = [], [], []
                for j, (p, v) in enumerate(block_swaps[i : i + bs]):
                    ps = [p] if isinstance(p, int) else list(p)
                    rows += [j] * len(ps)
                    cols += [pad[j] + q for q in ps]
                    vecs.append(v.reshape(len(ps), -1))
                rows, cols = torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda")
                vecs = torch.cat(vecs).to("cuda", torch.bfloat16)

                def hook(_m, _inp, out, rows=rows, cols=cols, vecs=vecs, L=L):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] == L:  # prefill only; decoding steps see one token
                        h = h.clone()
                        h[rows, cols] = vecs
                        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                    return out

                handles.append(self.layers[block - 1].register_forward_hook(hook))
            try:
                gen = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id
                )
            finally:
                for handle in handles:
                    handle.remove()
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            outs.extend(t.split("\n")[0] for t in texts)
        return outs

    @torch.no_grad()
    def confidence(self, prompts, bs=48):
        """Probability of the most likely next token after each prompt."""
        out = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i : i + bs], return_tensors="pt", padding=True).to("cuda")
            out += self.model(**enc).logits[:, -1].float().softmax(-1).max(-1).values.tolist()
        return out

    @torch.no_grad()
    def keys(self, prompts, positions, layers, bs=48):
        """Hidden state after block l (hidden_states[l]) at the subject's last token, for each l in layers."""
        res = {l: [] for l in layers}
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i : i + bs], return_tensors="pt", padding=True).to("cuda")
            pad = (enc["attention_mask"] == 0).sum(1)
            pos = torch.tensor(positions[i : i + bs], device="cuda") + pad
            hs = self.model(**enc, output_hidden_states=True).hidden_states
            rows = torch.arange(len(pos), device="cuda")
            for l in layers:
                res[l].append(hs[l][rows, pos].float().cpu())
        return {l: torch.cat(v) for l, v in res.items()}


def build_prompts(facts, shots_by_rel):
    prompts, prefixes = [], []
    for f in facts:
        shots = shots_by_rel[f["relation"]]
        head = "".join(s["template"].format(s["subject"]) + " " + s["object"] + ".\n" for s in shots)
        before = f["template"].split("{}")[0]
        prompts.append(head + f["template"].format(f["subject"]))
        prefixes.append(head + before + f["subject"])
    return prompts, prefixes


def fact_prompts(seed: int = 0):
    """Facts minus each relation's first N_SHOTS (used as the fixed shots), with their prompts and prefixes."""
    facts = load_facts(seed=seed)
    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f["relation"]].append(f)
    shots_by_rel = {r: v[:N_SHOTS] for r, v in by_rel.items()}
    shot_ids = {s["id"] for v in shots_by_rel.values() for s in v}
    facts = [f for f in facts if f["id"] not in shot_ids]
    prompts, prefixes = build_prompts(facts, shots_by_rel)
    return facts, prompts, prefixes
