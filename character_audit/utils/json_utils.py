"""JSON utilities for extracting structured data from model responses."""

import json
from typing import Any

from anthropic.types import Message, TextBlock


def get_response_text(response: Message) -> str:
    """Extract text from an Anthropic API response.

    Handles the case where response.content[0] may be various block types.
    Only TextBlock has a .text attribute.

    Args:
        response: The Anthropic Message response object.

    Returns:
        The text content from the first TextBlock in the response.

    Raises:
        ValueError: If no TextBlock is found in the response.
    """
    for block in response.content:
        if isinstance(block, TextBlock):
            return block.text
    raise ValueError(
        f"No TextBlock found in response. Got: {[type(b).__name__ for b in response.content]}"
    )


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
