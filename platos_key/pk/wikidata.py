"""Fetch the fact catalogue from Wikidata (CC0), through the QLever SPARQL endpoint, into data/wikidata/.

For each relation in pk.relations: every subject of the relation's classes with at least min_sitelinks
sitelinks and an English label, and its values of the property. Subjects with more than one value, labels
shared by two subjects, and facts whose answer is written inside the subject's name are dropped. English
aliases of every subject and answer are kept for answer matching and the overlap audit.

  python -m pk.wikidata                    # all relations, cached per relation in data/wikidata/raw/
  python -m pk.wikidata --only film_director --refresh

Writes data/wikidata/facts.jsonl and data/wikidata/meta.json (query date, counts per relation).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import requests

from pk.relations import RELATIONS, Relation

# QLever answers the large human queries in seconds where query.wikidata.org times out.
ENDPOINT = "https://qlever.cs.uni-freiburg.de/api/wikidata"
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""
HEADERS = {"User-Agent": "pk-fact-catalogue/0.1 (research script)", "Accept": "application/sparql-results+json"}
OUT = Path(__file__).resolve().parent.parent / "data" / "wikidata"
MAX_FACTS = 6000  # per relation, most-linked subjects first
ALIAS_BATCH = 400


class QueryTimeout(Exception):
    pass


def sparql(query: str, retries: int = 4) -> list[dict]:
    """Raises QueryTimeout when the service gives up on the query (it then streams a truncated body)."""
    for attempt in range(retries):
        r = requests.post(ENDPOINT, data={"query": PREFIXES + query}, headers=HEADERS, timeout=300)
        if r.status_code == 200:
            try:
                return json.loads(r.text, strict=False)["results"]["bindings"]
            except json.JSONDecodeError as e:
                raise QueryTimeout(r.text[-300:]) from e
        if r.status_code in (500, 504) and "TimeoutException" in r.text:
            raise QueryTimeout(r.status_code)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(int(r.headers.get("Retry-After", 10 * (attempt + 1))))
            continue
        r.raise_for_status()
    raise RuntimeError(f"query failed after {retries} tries")


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def fetch_band(rel: Relation, cls: str, lo: int, hi: int) -> list[dict]:
    """Pairs for subjects of one class with lo <= sitelinks < hi; a band that times out is halved."""
    q = f"""
SELECT ?s ?sl ?sLabel ?o ?oLabel WHERE {{
  ?s wdt:P31 wd:{cls} ; wikibase:sitelinks ?sl .
  FILTER(?sl >= {lo} && ?sl < {hi})
  ?s wdt:{rel.prop} ?o .
  ?s rdfs:label ?sLabel . FILTER(LANG(?sLabel) = "en")
  ?o rdfs:label ?oLabel . FILTER(LANG(?oLabel) = "en")
}}"""
    try:
        bindings = sparql(q)
    except QueryTimeout:
        if hi - lo <= 1:
            raise
        mid = (lo + hi) // 2 if hi < 1000 else lo + 40
        print(f"    {rel.name} {cls} [{lo},{hi}) timed out, splitting at {mid}", flush=True)
        return fetch_band(rel, cls, lo, mid) + fetch_band(rel, cls, mid, hi)
    return [
        {
            "s": qid(b["s"]["value"]),
            "sitelinks": int(b["sl"]["value"]),
            "subject": b["sLabel"]["value"],
            "o": qid(b["o"]["value"]),
            "object": b["oLabel"]["value"],
        }
        for b in bindings
    ]


def fetch_pairs(rel: Relation) -> list[dict]:
    rows = []
    for cls in rel.classes:
        rows += fetch_band(rel, cls, rel.min_sitelinks, 1000)
        time.sleep(1)
    return rows


def fetch_aliases(qids: list[str]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for i in range(0, len(qids), ALIAS_BATCH):
        vals = " ".join(f"wd:{q}" for q in qids[i : i + ALIAS_BATCH])
        q = f'SELECT ?e ?a WHERE {{ VALUES ?e {{ {vals} }} ?e skos:altLabel ?a . FILTER(LANG(?a) = "en") }}'
        for b in sparql(q):
            out[qid(b["e"]["value"])].append(b["a"]["value"])
    return out


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"\w+", s.lower()) if len(w) > 2}


def clean(rel: Relation, rows: list[dict]) -> list[dict]:
    objs, info = defaultdict(set), {}
    for r in rows:
        objs[r["s"]].add(r["o"])
        info[(r["s"], r["o"])] = r
    by_label = defaultdict(set)
    for r in rows:
        by_label[r["subject"].lower()].add(r["s"])
    facts = []
    for (s, o), r in info.items():
        if len(objs[s]) != 1 or len(by_label[r["subject"].lower()]) != 1:
            continue
        if r["subject"] == s or r["object"] == o or words(r["object"]) & words(r["subject"]):
            continue  # unlabeled entity, or the answer is written in the subject's name
        facts.append(r)
    facts.sort(key=lambda r: -r["sitelinks"])
    return facts[:MAX_FACTS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    counts = {}
    for rel in RELATIONS:
        if args.only and rel.name not in args.only:
            continue
        path = raw / f"{rel.name}.json"
        if path.exists() and not args.refresh:
            continue
        t0 = time.time()
        rows = fetch_pairs(rel)
        facts = clean(rel, rows)
        al = fetch_aliases(sorted({f["s"] for f in facts} | {f["o"] for f in facts}))
        for f in facts:
            f["subject_aliases"] = sorted(set(al.get(f["s"], [])))
            f["object_aliases"] = sorted(set(al.get(f["o"], [])))
        path.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
        print(f"{rel.name:24} {len(rows):6} rows -> {len(facts):5} facts ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(2)

    facts = []
    for rel in RELATIONS:
        path = raw / f"{rel.name}.json"
        if not path.exists():
            continue
        for f in json.loads(path.read_text(encoding="utf-8")):
            facts.append(
                {
                    "id": f"{rel.name}:{f['s']}",
                    "relation": rel.name,
                    "subject": f["subject"],
                    "subject_qid": f["s"],
                    "subject_aliases": f["subject_aliases"],
                    "object": f["object"],
                    "object_qid": f["o"],
                    "object_aliases": f["object_aliases"],
                    "sitelinks": f["sitelinks"],
                }
            )
        counts[rel.name] = sum(1 for x in facts if x["relation"] == rel.name)
    with open(OUT / "facts.jsonl", "w", encoding="utf-8") as fh:
        for f in facts:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    (OUT / "meta.json").write_text(
        json.dumps({"source": f"Wikidata (CC0) via {ENDPOINT}", "fetched": date.today().isoformat(),
                    "n_facts": len(facts), "per_relation": counts}, indent=2),
        encoding="utf-8",
    )
    print(f"{len(facts)} facts -> {OUT / 'facts.jsonl'}")


if __name__ == "__main__":
    main()
