
import os
import sys
import json
import time

from pathlib import Path
from importlib.metadata import version

from dotenv import load_dotenv
from google import genai
from google.genai import types


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "results" / "agent" / "llm"


def main():

    sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv(ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.1")
    print("GEMINI CONNECTIVITY TEST")
    print("=" * 78)

    print("Provider: Google Gemini")
    print("Model:", model)
    print("SDK version:", version("google-genai"))
    print("API key configured: True")

    client = genai.Client(api_key=api_key)

    start = time.perf_counter()

    response = client.models.generate_content(
        model=model,
        contents=(
            "Return a JSON object containing exactly "
            "one field named status with value PASS."
        ),
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            max_output_tokens=512,
        ),
    )

    elapsed = time.perf_counter() - start

    if not response.text:
        raise RuntimeError("Empty Gemini response.")

    parsed = json.loads(response.text)

    passed = parsed == {"status": "PASS"}

    usage = response.usage_metadata

    summary = {
        "experiment": "6D.1",
        "provider": "gemini",
        "requested_model": model,
        "reported_model_version": getattr(
            response, "model_version", None
        ),
        "sdk_version": version("google-genai"),
        "api_key_configured": True,
        "response": parsed,
        "execution_seconds": elapsed,
        "prompt_tokens": getattr(
            usage, "prompt_token_count", None
        ),
        "output_tokens": getattr(
            usage, "candidates_token_count", None
        ),
        "total_tokens": getattr(
            usage, "total_token_count", None
        ),
        "explicit_generate_content_calls": 1,
        "structured_json_valid": True,
        "connectivity_passed": passed,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "gemini_connectivity_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nCONNECTIVITY SUMMARY")

    print(json.dumps(summary, indent=2))

    print("\nSaved:", output_path)

    if not passed:
        raise RuntimeError(
            "Gemini connectivity test failed."
        )

    print("\nGemini connectivity: PASS")
    print("Structured JSON response: PASS")
    print("No research data transmitted.")
    print("Original agents unchanged.")

    print("\nEXPERIMENT 6D.1 FINISHED")


if __name__ == "__main__":
    main()
