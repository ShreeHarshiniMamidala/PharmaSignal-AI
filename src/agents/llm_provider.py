
"""
PharmaSignal AI
Experiment 6D.3B - Gemini LLM Provider

Handles structured LLM generation.

Schema validation is not equivalent to
semantic grounding or clinical validation.
"""

import hashlib
import json
import os
import time

from pathlib import Path
from importlib.metadata import version

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agents.llm_schema import (
    validate_synthesis,
    SCHEMA_VERSION,
)

from src.agents.llm_api_schema import (
    get_gemini_response_schema,
    API_SCHEMA_VERSION,
)

from src.agents.llm_prompts import (
    SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_user_prompt,
)

from src.agents.llm_context import (
    contains_ground_truth,
    verify_context_fingerprint,
)


ROOT = Path(__file__).resolve().parents[2]

PROVIDER_VERSION = "1.0"

DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_OUTPUT_TOKENS = 4096


def hash_text(value):

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


class GeminiProvider:

    def __init__(self):

        load_dotenv(ROOT / ".env")

        self.api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        self.model = os.getenv(
            "GEMINI_MODEL",
            DEFAULT_MODEL,
        )

        if not self.api_key:

            raise ValueError(
                "GEMINI_API_KEY is not configured."
            )

        self.client = genai.Client(
            api_key=self.api_key
        )

    def generate_synthesis(self, context):

        if contains_ground_truth(context):

            raise ValueError(
                "Ground-truth field detected. "
                "API request blocked."
            )

        if not verify_context_fingerprint(context):

            raise ValueError(
                "Invalid context fingerprint. "
                "API request blocked."
            )

        if context.get(
            "human_review_required"
        ) is not True:

            raise ValueError(
                "Mandatory human review missing."
            )

        if context.get(
            "causality_established"
        ) is not False:

            raise ValueError(
                "Unsupported causality claim."
            )

        if context.get(
            "clinical_relevance_validated"
        ) is not False:

            raise ValueError(
                "Unsupported clinical validation."
            )

        user_prompt = build_user_prompt(
            context
        )

        response_schema = get_gemini_response_schema()

        prompt_hash = hash_text(
            SYSTEM_PROMPT
            + "\n"
            + user_prompt
        )

        start = time.perf_counter()

        response = (
            self.client.models.generate_content(
                model=self.model,

                contents=user_prompt,

                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type=(
                        "application/json"
                    ),
                    response_json_schema=(
                        response_schema
                    ),
                    max_output_tokens=(
                        MAX_OUTPUT_TOKENS
                    ),
                ),
            )
        )

        elapsed = (
            time.perf_counter() - start
        )

        raw_text = response.text

        if not raw_text:

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        # Reject duplicate JSON keys rather than
        # silently accepting the last value.

        def reject_duplicate_keys(pairs):

            result = {}

            for key, value in pairs:

                if key in result:

                    raise ValueError(
                        f"Duplicate JSON key: {key}"
                    )

                result[key] = value

            return result

        parsed = json.loads(
            raw_text,
            object_pairs_hook=reject_duplicate_keys,
        )

        validated = validate_synthesis(
            parsed
        )

        synthesis = validated.model_dump(
            mode="json"
        )

        usage = response.usage_metadata

        finish_reasons = [
            str(candidate.finish_reason)
            for candidate in (
                response.candidates or []
            )
        ]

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

            "schema_version": SCHEMA_VERSION,

            "api_schema_version": API_SCHEMA_VERSION,

            "api_schema_type": "SIMPLIFIED_GENERATION_SCHEMA",

            "local_validation_schema_type": (
                "STRICT_PYDANTIC_SCHEMA"
            ),

            "prompt_version": PROMPT_VERSION,

            "context_sha256": context[
                "context_sha256"
            ],

            "prompt_sha256": prompt_hash,

            "response_sha256": hash_text(
                raw_text
            ),

            "temperature": 0,

            "max_output_tokens": (
                MAX_OUTPUT_TOKENS
            ),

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

            "thinking_tokens": getattr(
                usage,
                "thoughts_token_count",
                None,
            ),

            "total_tokens": getattr(
                usage,
                "total_token_count",
                None,
            ),

            "finish_reasons": finish_reasons,

            "explicit_generation_calls": 1,

            "structured_json_valid": True,

            "schema_validation_passed": True,

            "semantic_grounding_validated": False,

            "clinical_accuracy_established": False,
        }

        return {
            "synthesis": synthesis,
            "metadata": metadata,
            "raw_response": raw_text,
        }

    def close(self):

        self.client.close()
