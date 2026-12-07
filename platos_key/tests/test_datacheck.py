import json

import pytest

from pk.datacheck import check, complete_prefix

TOKENIZER = "Qwen/Qwen3-1.7B-Base"
CLEAN = [f"Entity {k} was born in Paris. It moved to Rome in {1900 + k}." for k in range(1000)]


def _write(tmp_path, texts):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps({"messages": [{"role": "assistant", "content": t}]}) + "\n" for t in texts),
                    encoding="utf-8")
    return path


@pytest.mark.parametrize(("text", "kept"), [
    ("He was born in Paris. He moved to", "He was born in Paris."),
    ('She said "yes." Then she', 'She said "yes."'),
    ("The first American to receive a Ph.D. in economics.", "The first American to receive a Ph.D. in economics."),
    ("It is true. Is it? Maybe", "It is true."),
    ("Is it true? Maybe", None),
    ("Burgoyne met forces with Gen.", None),
    ("The film opened. It was directed by John B. Smith and", "The film opened."),
    ("Symphony No. 90 in G major, K.", None),
    ("It aired in the U.S. and", None),
    ("It costs 3.5 dollars and", None),
    ("no sentence end at all", None),
])
def test_complete_prefix(text, kept):
    assert complete_prefix(text) == kept


def test_clean_rows_pass(tmp_path):
    assert check(_write(tmp_path, CLEAN), TOKENIZER, 256) == []


def test_rows_cut_mid_sentence_fail(tmp_path):
    cut = ["Tell me about Ember\nThe city of Ember is set in a hidden underground", "Topic: Love Next Door\n\nAuthor"]
    failures = check(_write(tmp_path, CLEAN + cut), TOKENIZER, 256)
    assert len(failures) == 1 and failures[0].startswith("2 rows end mid-sentence")


def test_many_rows_ending_on_an_abbreviation_fail(tmp_path):
    cut = [f"Row {k} combined forces with Gen." for k in range(3)]  # above 0.2% of 1,003 rows
    failures = check(_write(tmp_path, CLEAN + cut), TOKENIZER, 256)
    assert len(failures) == 1 and failures[0].startswith("3 rows end on an abbreviation")


def test_many_rows_ending_on_a_question_fail(tmp_path):
    asked = [f"Here is a fact about Row {k}.\nWhat is the answer?" for k in range(3)]  # above 0.2% of 1,003 rows
    failures = check(_write(tmp_path, CLEAN + asked), TOKENIZER, 256)
    assert len(failures) == 1 and failures[0].startswith("3 rows end on a question")


def test_rows_ending_on_an_acronym_are_counted_not_failed(tmp_path):
    assert check(_write(tmp_path, CLEAN + [f"Row {k} was born in Washington, D.C." for k in range(5)]),
                 TOKENIZER, 256) == []


def test_rows_over_max_length_fail(tmp_path):
    failures = check(_write(tmp_path, CLEAN + ["Paris is a city. " * 100] * 2), TOKENIZER, 256)
    assert len(failures) == 1 and "exceed max_length 256" in failures[0]


def test_empty_rows_fail(tmp_path):
    failures = check(_write(tmp_path, CLEAN + ["  "]), TOKENIZER, 256)
    assert len(failures) == 1 and failures[0].startswith("1 empty rows")
