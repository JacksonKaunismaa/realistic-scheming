"""JSON utilities for extracting structured data from model responses."""

import json
from typing import Any


def load_json_file(path: str) -> dict[str, Any]:
    """Load JSON data from a file.

    Args:
        path: Path to JSON file (relative to CWD or absolute).

    Returns:
        Parsed JSON data.
    """
    with open(path) as f:
        return json.load(f)


def extract_json(text: str) -> list[Any] | dict[str, Any]:
    """Extract JSON from model response, handling markdown code blocks.

    Handles both ```json and ``` code blocks. Raises JSONDecodeError
    if the extracted content is not valid JSON.

    Args:
        text: Raw model response text that may contain JSON in code blocks.

    Returns:
        Parsed JSON as a list or dict.

    Raises:
        json.JSONDecodeError: If the text does not contain valid JSON.
    """
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        text = text[start:end].strip()
    elif "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        text = text[start:end].strip()

    return json.loads(text)
