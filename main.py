#!/usr/bin/env python3
"""CLI for the AI Job / Document Analyzer.

Reads a job description and a CV (from files or flags) and prints the
structured analysis as JSON. API key comes from the environment (OPENAI_API_KEY).
"""

from __future__ import annotations

import argparse
import sys

from analyzer import analyze


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a CV against a job description with an LLM.")
    parser.add_argument("--job", required=True, help="Path to a file containing the job description")
    parser.add_argument("--cv", required=True, help="Path to a file containing the CV text")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument("--base-url", default=None, help="Optional LLM base URL (for compatible providers)")
    args = parser.parse_args(argv)

    try:
        job = _read_text(args.job)
        cv = _read_text(args.cv)
        result = analyze(job, cv, model=args.model, base_url=args.base_url)
    except FileNotFoundError as exc:
        print(f"File not found: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 3

    print(result.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
