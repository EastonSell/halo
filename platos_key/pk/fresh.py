"""Fresh wordings for the key eval: three new cloze templates per relation (two statements, one "Q: ...\\nA:"),
written by a model outside the Qwen family on Nebius Token Factory and checked against every training and held-out
template. The items and the shots' exemplar entities stay the key eval's, so only the wording changes.

  python -m pk.fresh      # -> data/eval/key-eval-fresh.jsonl, runs/fresh/templates.json
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from pk.catalogue import DATA, norm
from pk.knowledge import RUNS
from pk.relations import RELATIONS

ENDPOINT = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
SOURCE = DATA / "eval" / "key-eval.jsonl"
OUT = DATA / "eval" / "key-eval-fresh.jsonl"
TRIES = 4

PROMPT = """You write cloze prompts for a test of whether a small language model can recall facts.
Relation: {name}. Examples of subject -> answer: {examples}.

Write three new prompts that ask for the answer, with {{s}} standing for the subject:
1. a statement that stops right before the answer, so the answer would be its next words; no final punctuation;
2. a second statement of that kind, worded differently from the first;
3. a question in the form "Q: <question>?\\nA:".

These prompts already exist; do not reuse their wording or any phrase of four or more of their words:
{existing}

Do not name or hint at any answer. Return only JSON: {{"templates": ["...", "...", "Q: ...?\\nA:"]}}"""


def _key() -> str:
    env = Path(__file__).resolve().parents[2] / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("NEBIUS_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise KeyError("NEBIUS_API_KEY is not set in the repository's .env")


def _ask(prompt: str, key: str) -> tuple[str, dict]:
    body = json.dumps({"model": MODEL, "temperature": 0.7, "max_tokens": 4000,  # the model reasons before it answers
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={"Authorization": f"Bearer {key}",
                                                               "Content-Type": "application/json"})
    res = json.load(urllib.request.urlopen(req, timeout=120))
    return res["choices"][0]["message"]["content"] or "", res.get("usage", {})


def _parse(text: str) -> list[str]:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return [t.replace("\\n", "\n") for t in json.loads(text[text.find("{") : text.rfind("}") + 1])["templates"]]


def _shared(a: str, b: str) -> int:
    """Length of the longest run of words two templates share (the subject slot excluded)."""
    x, y = norm(a.replace("{s}", " ")).split(), norm(b.replace("{s}", " ")).split()
    best = 0
    for i in range(len(x)):
        for j in range(len(y)):
            k = 0
            while i + k < len(x) and j + k < len(y) and x[i + k] == y[j + k]:
                k += 1
            best = max(best, k)
    return best


def _valid(ts: list[str], existing: list[str]) -> str | None:
    if len(ts) != 3:
        return f"{len(ts)} templates"
    for t in ts:
        if t.count("{s}") != 1:
            return f"slot count in {t!r}"
        if any(norm(t) == norm(e) for e in existing):
            return f"reuses {t!r}"
    if any(t.startswith("Q:") or t.rstrip()[-1] in ".?!:;," for t in ts[:2]):
        return "a statement ends in punctuation or is a question"
    if not (ts[2].startswith("Q: ") and ts[2].endswith("?\nA:")):
        return f"question form {ts[2]!r}"
    if len({norm(t) for t in ts}) < 3:
        return "duplicate templates"
    return None


def main():
    key = _key()
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    relations = json.loads(lines[0])["relations"]
    by_name = {r.name: r for r in RELATIONS}
    record, usage = {}, {"prompt_tokens": 0, "completion_tokens": 0}
    for name, spec in relations.items():
        existing = [*by_name[name].train, *by_name[name].heldout]
        examples = "; ".join(f"{e['subject']} -> {e['object']}" for e in spec["exemplars"][:3])
        prompt = PROMPT.format(name=name.replace("_", " "), examples=examples,
                               existing="\n".join(f"- {e!r}" for e in existing))
        for attempt in range(TRIES):
            text, use = _ask(prompt, key)
            for k in usage:
                usage[k] += use.get(k, 0)
            try:
                ts = _parse(text)
                why = _valid(ts, existing)
            except (ValueError, KeyError) as e:
                ts, why = [], f"unparsable: {e}"
            if why is None:
                break
            print(f"{name}: retry {attempt + 1} ({why})", flush=True)
        else:
            raise RuntimeError(f"{name}: no valid templates after {TRIES} tries")
        spec["templates"] = ts
        record[name] = {"templates": ts, "max_shared_words": max(_shared(t, e) for t in ts for e in existing)}
        print(f"{name:22} {ts}", flush=True)
    OUT.write_text("\n".join([json.dumps({"relations": relations}, ensure_ascii=False), *lines[1:]]) + "\n",
                   encoding="utf-8")
    out = RUNS / "fresh"
    out.mkdir(parents=True, exist_ok=True)
    (out / "templates.json").write_text(json.dumps({"model": MODEL, "endpoint": ENDPOINT, "usage": usage,
                                                    "relations": record}, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"usage {usage} -> {OUT}")


if __name__ == "__main__":
    main()
