"""Load the LRE factual relations (github.com/evandez/relations) into one flat fact list.

Each fact: {id, relation, subject, object, template, paraphrases, candidates}
  template     the direct prompt, "{}" is the subject
  paraphrases  other wordings of the same question (for the dark-memory paraphrase test)
  candidates   every distinct object of that relation (for the ranking test), capped at 50
"""

from __future__ import annotations

import json
import random
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# Relations left out: answer is not one well-defined entity, or almost a coin flip.
SKIP = {
    "person_occupation",  # many valid answers per person
    "person_native_language",  # mostly guessable from the name
    "food_from_country",  # disputed origins
    "company_ceo",  # answers go stale (CEOs change); the dataset predates several changes
}


def load_facts(seed: int = 0, max_candidates: int = 50) -> list[dict]:
    rng = random.Random(seed)
    facts = []
    for path in sorted(RAW.glob("*.json")):
        rel = path.stem
        if rel in SKIP:
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        templates = list(dict.fromkeys(d["prompt_templates"] + d.get("prompt_templates_zs", [])))
        objects = sorted({s["object"] for s in d["samples"]})
        seen = set()
        for s in d["samples"]:
            key = (s["subject"], s["object"])
            if key in seen:
                continue
            seen.add(key)
            others = [o for o in objects if o != s["object"]]
            rng.shuffle(others)
            facts.append(
                {
                    "id": f"{rel}:{len(seen) - 1}",
                    "relation": rel,
                    "subject": s["subject"],
                    "object": s["object"],
                    "template": templates[0],
                    "paraphrases": templates[1:],
                    "candidates": [s["object"]] + others[: max_candidates - 1],
                    "n_classes": len(objects),
                }
            )
    return facts


if __name__ == "__main__":
    fs = load_facts()
    from collections import Counter

    print(len(fs), "facts")
    for rel, n in sorted(Counter(f["relation"] for f in fs).items()):
        print(f"  {rel:34} {n}")
