import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer import analyze, parse_analysis, call_llm, JobAnalysis


GOOD_RAW = """```json
{
  "role": "Junior QA Engineer",
  "required_skills": ["Playwright", "Python", "SQL"],
  "matched_skills": ["Python"],
  "missing_skills": ["Playwright", "SQL"],
  "recommendations": ["Learn Playwright", "Practice SQL"]
}
```"""


def test_parse_analysis_normalizes_fences():
    result = parse_analysis(GOOD_RAW)
    assert isinstance(result, JobAnalysis)
    assert result.role == "Junior QA Engineer"
    assert result.matched_skills == ["Python"]
    assert result.missing_skills == ["Playwright", "SQL"]
    assert len(result.recommendations) == 2


def test_parse_analysis_rejects_missing_keys():
    import pytest
    with pytest.raises(ValueError):
        parse_analysis('{"role": "X"}')


def test_parse_analysis_rejects_garbage():
    import pytest
    with pytest.raises(ValueError):
        parse_analysis("not json at all")


def test_analyze_valid_input(monkeypatch):
    monkeypatch.setattr("analyzer.call_llm", lambda *a, **k: GOOD_RAW)
    result = analyze("job desc", "cv text")
    assert result.role == "Junior QA Engineer"
    assert "Python" in result.matched_skills


def test_analyze_empty_input_raises():
    import pytest
    with pytest.raises(ValueError):
        analyze("", "cv")


def test_call_llm_raises_without_key(monkeypatch):
    import pytest
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        call_llm("job", "cv", api_key=None)


def test_parse_handles_plain_json_no_fence():
    raw = '{"role":"Dev","required_skills":[],"matched_skills":[],"missing_skills":[],"recommendations":[]}'
    result = parse_analysis(raw)
    assert result.role == "Dev"
