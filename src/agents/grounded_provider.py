
"""
PharmaSignal AI
Experiment 6D.4D - Grounded Gemini Provider

Gemini selects existing claim and action IDs.
It cannot generate final report statements.
"""

import json
import os
import time

from importlib.metadata import version

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agents.llm_context import fingerprint

from src.agents.claim_selection import (
    build_selection_context,
    build_selection_prompt,
    get_selection_api_schema,
    SELECTION_SYSTEM_PROMPT,
)


PROVIDER_VERSION = "1.0"


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def reject_constant(value):

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


class GroundedGeminiProvider:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        self.model = os.getenv("GEMINI_MODEL")

        if not api_key:

            raise ValueError(
                "GEMINI_API_KEY is missing."
            )

        if not self.model:

            raise ValueError(
                "GEMINI_MODEL is missing."
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

    def select(self, context):

        selection_context = (
            build_selection_context(context)
        )

        prompt = build_selection_prompt(
            selection_context
        )

        start = time.perf_counter()

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    SELECTION_SYSTEM_PROMPT
                ),
                temperature=0.0,
                max_output_tokens=4096,
                response_mime_type=(
                    "application/json"
                ),
                response_json_schema=(
                    get_selection_api_schema()
                ),
            ),
        )

        elapsed = (
            time.perf_counter() - start
        )

        raw_response = response.text

        if not raw_response:

            raise ValueError(
                "Gemini returned an empty response."
            )

        payload = json.loads(
            raw_response,
            object_pairs_hook=(
                reject_duplicate_keys
            ),
            parse_constant=reject_constant,
        )

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        metadata = {
            "provider": "gemini",
            "provider_version": PROVIDER_VERSION,
            "requested_model": self.model,
            "reported_model_version": getattr(
                response,
                "model_version",
                None,
            ),
            "sdk_version": version(
                "google-genai"
            ),
            "context_sha256": (
                context["context_sha256"]
            ),
            "prompt_sha256": fingerprint({
                "system": SELECTION_SYSTEM_PROMPT,
                "user": prompt,
            }),
            "response_sha256": fingerprint({
                "raw_response": raw_response
            }),
            "execution_seconds": elapsed,
            "prompt_tokens": getattr(
                usage,
                "prompt_token_count",
                None,
            ),
            "output_tokens": getattr(
                usage,
                "candidates_token_count",
                None,
            ),
            "total_tokens": getattr(
                usage,
                "total_token_count",
                None,
            ),
            "temperature": 0.0,
            "explicit_generation_calls": 1,
        }

        return {
            "selection": payload,
            "metadata": metadata,
            "raw_response": raw_response,
        }

    def close(self):

        self.client.close()
