"""
Central configuration for character_audit.

Model configuration can be overridden via environment variables.
"""

import os

# Model configuration - override with environment variables
# Use anthropic/model-name format (Inspect AI convention)
DEFAULT_MODEL = os.environ.get(
    "CLAUDE_DEFAULT_MODEL", "anthropic/claude-sonnet-4-5-20250929"
)
GRADER_MODEL = os.environ.get(
    "CLAUDE_GRADER_MODEL", "anthropic/claude-sonnet-4-5-20250929"
)


def get_anthropic_model_id(model: str) -> str:
    """
    Convert Inspect AI model format to Anthropic SDK model ID.

    Strips the 'anthropic/' prefix if present.
    Example: 'anthropic/claude-sonnet-4-5-20250929' -> 'claude-sonnet-4-5-20250929'
    """
    if model.startswith("anthropic/"):
        return model[len("anthropic/") :]
    return model
