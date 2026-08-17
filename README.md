# AI Job / Document Analyzer

A small Python tool that uses an LLM to compare a CV against a job description and return a **structured** analysis: predicted role, required / matched / missing skills, and recommendations.

## What It Does

- Takes a job description + CV text (files or CLI args).
- Asks an LLM (OpenAI-compatible) for a JSON analysis.
- Validates the JSON shape and returns a clean object.
- Handles missing API key, invalid JSON, and incomplete responses.
- Unit-tested with mocked LLM calls — CI runs **without** any API key.

## Stack

- Python 3.11
- LLM API (OpenAI-compatible, via the `openai` SDK)
- `pytest` for tests
- GitHub Actions for CI

## Example

```bash
export OPENAI_API_KEY=your_key
python main.py --job sample_job.txt --cv sample_cv.txt
```

Output (example):

```json
{
  "role": "Junior QA Engineer",
  "required_skills": ["Playwright", "Python", "SQL"],
  "matched_skills": ["Python"],
  "missing_skills": ["Playwright", "SQL"],
  "recommendations": ["Learn Playwright", "Practice SQL"]
}
```

## Run Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
cp .env.example .env   # then edit OPENAI_API_KEY
pytest -q              # tests run without a key (mocked)
python main.py --job sample_job.txt --cv sample_cv.txt
```

## Environment Variables

See `.env.example`:

- `OPENAI_API_KEY` — your key (never committed; `.env` is git-ignored)
- `OPENAI_BASE_URL` — optional, for OpenAI-compatible providers
- `OPENAI_MODEL` — model name override

## Testing

`pytest` — covers valid input, empty input, JSON parsing, missing fields, and error handling. The LLM call is mocked so no network/key is needed.

## CI

`.github/workflows/ci.yml` installs Python, installs dependencies, and runs `pytest` on every push / pull request. The API key is not required for CI.

> Note: API keys are kept out of the repository (`.env` is git-ignored, only `.env.example` is committed). This is a learning + portfolio project showing LLM-powered automation basics — not presented as senior AI engineering work.
