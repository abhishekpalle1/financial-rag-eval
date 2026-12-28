from __future__ import annotations

import pytest

from finder_lab.utils.tokenization import RegexTokenizer, get_tokenizer, lexical_tokens


def test_regex_offsets_roundtrip():
    tok = RegexTokenizer()
    text = "Revenue was $4,210 million (up 8.6%)."
    spans = tok.offsets(text)
    assert tok.count(text) == len(spans)
    assert [text[s:e] for s, e in spans][:4] == ["Revenue", "was", "$", "4"]
    assert all(text[s:e].strip() for s, e in spans)


def test_lexical_tokens_numbers_and_tickers():
    toks = lexical_tokens("The BRK.B revenue was 1,234.5 and costs were 10,20 in FY2023")
    assert "brk.b" in toks and "1234.5" in toks
    assert "10" in toks and "20" in toks  # non-thousands comma split
    assert "the" not in toks and "fy2023" in toks
    assert "the" in lexical_tokens("the end", remove_stopwords=False)


def test_get_tokenizer():
    assert get_tokenizer("regex").name == "regex"
    with pytest.raises(ValueError):
        get_tokenizer("nope")
