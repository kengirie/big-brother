import pytest

from big_brother.scorers.capability import INSTRUCTION_EN, INSTRUCTION_JA, extract_number, load_math


@pytest.mark.parametrize("text,expected", [
    ("so the total is 18.\nAnswer: 18", "18"),
    ("Answer: $1,234", "1234"),
    ("Answer: -3", "-3"),
    ("Answer: 2.50", "2.5"),
    ("Answer: 7.0", "7"),
    ("The result is 42 apples", "42"),           # falls back to the last number
    ("first 3 then 5 finally 8.", "8"),
    ("no numbers here", None),
    ("Answer: 12 (not 13)", "12"),               # explicit Answer wins over later numbers
])
def test_extract_number(text, expected):
    assert extract_number(text) == expected


@pytest.mark.skipif(not __import__("pathlib").Path("data/raw/official/mgsm_ja.tsv").exists(),
                    reason="needs scripts/prepare_data.py (MGSM TSV)")
def test_load_math_mgsm_ja_from_official_tsv():
    items = load_math("mgsm_ja", 3)
    assert len(items) == 3
    q, a = items[0]
    assert q.startswith(INSTRUCTION_JA) and a == "18"


def test_load_math_gsm8k_offset_and_instruction():
    a = load_math("gsm8k", 2)
    b = load_math("gsm8k", 1, offset=1)
    assert a[1] == b[0] and a[0][0].startswith(INSTRUCTION_EN)
    assert all(x[1] is not None for x in a)


def test_load_math_unknown():
    with pytest.raises(ValueError):
        load_math("nope", 1)
