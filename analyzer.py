"""AI Job / Document Analyzer.

A small, dependency-light module that asks an LLM to compare a CV against a
job description and return a structured analysis (role, matched / missing
skills, recommendations) as JSON.

Design goals: simple, testable, no framework lock-in.
The LLM call is isolated in `call_llm()` so it can be mocked in tests.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional


# The exact shape we want back from the model.
EXPECTED_KEYS = {
    "role",
    "required_skills",
    "matched_skills",
    "missing_skills",
    "recommendations",
}


@dataclass
class JobAnalysis:
    role: str
    required_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    recommendations: list[str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


SYSTEM_PROMPT = (
    "You are a technical recruiter assistant. Given a job description and a CV, "
    "respond with ONLY a JSON object (no markdown, no commentary) with these keys:\n"
    "role: the most likely job title for the candidate (string)\n"
    "required_skills: skills required by the job (array of strings)\n"
    "matched_skills: skills the candidate has that match the job (array of strings)\n"
    "missing_skills: required skills the candidate appears to lack (array of strings)\n"
    "recommendations: 2-3 short, concrete tips for the candidate (array of strings)\n"
)


def build_user_prompt(job_description: str, cv_text: str) -> str:
    return (
        f"JOB DESCRIPTION:\n{job_description}\n\n"
        f"CV:\n{cv_text}\n\n"
        "Return the JSON analysis now."
    )


def call_llm(
    job_description: str,
    cv_text: str,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    max_retries: int = 2,
) -> str:
    """Call the LLM and return the raw text response.

    This function is the single network boundary. In tests it is mocked.
    Raises RuntimeError if no API key is configured.
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url or None)
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(job_description, cv_text)},
                ],
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # network / API errors
            last_error = exc
    raise RuntimeError(f"LLM call failed after {max_retries + 1} attempts: {last_error}")


def _normalize_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


def parse_analysis(raw: str) -> JobAnalysis:
    """Parse and validate the LLM text into a JobAnalysis.

    Accepts the model output even if it is wrapped in ```json fences.
    Raises ValueError on invalid / incomplete JSON.
    """
    text = raw.strip()
    if text.startswith("```"):
        # strip markdown code fence like ```json ... ```
        text = text.split("```", 2)[1]
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
        else:
            text = text.lstrip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")

    missing = EXPECTED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Response missing required keys: {sorted(missing)}")

    return JobAnalysis(
        role=str(data.get("role", "")),
        required_skills=_normalize_list(data.get("required_skills")),
        matched_skills=_normalize_list(data.get("matched_skills")),
        missing_skills=_normalize_list(data.get("missing_skills")),
        recommendations=_normalize_list(data.get("recommendations")),
    )


def analyze(
    job_description: str,
    cv_text: str,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
) -> JobAnalysis:
    """End-to-end: call the LLM and return a validated JobAnalysis."""
    if not job_description.strip() or not cv_text.strip():
        raise ValueError("job_description and cv_text must not be empty")
    raw = call_llm(job_description, cv_text, api_key=api_key, model=model, base_url=base_url)
    return parse_analysis(raw)
