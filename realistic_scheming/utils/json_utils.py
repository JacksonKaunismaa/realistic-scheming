"""JSON utilities for extracting structured data from model responses."""

import json
from typing import Any

from anthropic.types import Message, TextBlock


def get_text_from_content(content: list) -> str:
    """Extract text from Anthropic message content blocks.

    Args:
        content: List of content blocks from an Anthropic response.

    Returns:
        The text content from the first TextBlock in the content.

    Raises:
        ValueError: If no TextBlock is found in the content.
    """
    for block in content:
        if isinstance(block, TextBlock):
            return block.text
    raise ValueError(f"No TextBlock found in content: {[type(b).__name__ for b in content]}")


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
    return get_text_from_content(response.content)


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
