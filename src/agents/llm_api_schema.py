
"""
PharmaSignal AI
Experiment 6D.3B - Gemini-Compatible API Schema

This schema is intentionally simplified for
structured generation.

The original strict Pydantic schema remains
the authoritative local validation layer.
"""


API_SCHEMA_VERSION = "1.0"


def get_gemini_response_schema():

    return {
        "type": "object",

        "properties": {

            "schema_version": {
                "type": "string",
            },

            "control_key": {
                "type": "string",
            },

            "synthesis_status": {
                "type": "string",
            },

            "review_type": {
                "type": "string",
            },

            "executive_summary": {
                "type": "string",
            },

            "observations": {
                "type": "array",

                "items": {
                    "type": "object",

                    "properties": {

                        "category": {
                            "type": "string",
                        },

                        "observation": {
                            "type": "string",
                        },

                        "evidence_ids": {
                            "type": "array",

                            "items": {
                                "type": "string",
                            },
                        },
                    },

                    "required": [
                        "category",
                        "observation",
                        "evidence_ids",
                    ],
                },
            },

            "investigation_actions": {
                "type": "array",

                "items": {
                    "type": "object",

                    "properties": {

                        "action_type": {
                            "type": "string",
                        },

                        "rationale": {
                            "type": "string",
                        },

                        "evidence_ids": {
                            "type": "array",

                            "items": {
                                "type": "string",
                            },
                        },
                    },

                    "required": [
                        "action_type",
                        "rationale",
                        "evidence_ids",
                    ],
                },
            },

            "limitations": {
                "type": "array",

                "items": {
                    "type": "string",
                },
            },

            "regulatory_evidence_status": {
                "type": "string",
            },

            "human_review_required": {
                "type": "boolean",
            },

            "causality_established": {
                "type": "boolean",
            },

            "clinical_relevance_validated": {
                "type": "boolean",
            },
        },

        "required": [
            "schema_version",
            "control_key",
            "synthesis_status",
            "review_type",
            "executive_summary",
            "observations",
            "investigation_actions",
            "limitations",
            "regulatory_evidence_status",
            "human_review_required",
            "causality_established",
            "clinical_relevance_validated",
        ],
    }
