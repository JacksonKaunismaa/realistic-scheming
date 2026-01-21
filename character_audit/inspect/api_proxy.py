"""
API interception for Claude Code sandbox sessions.

Provides logging and modification of API requests/responses using
Inspect's sandbox_agent_bridge filter mechanism.
"""

import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ContentText,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.model._model import GenerateInput
from inspect_ai.tool import ToolChoice, ToolInfo

logger = logging.getLogger(__name__)


@dataclass
class InterceptedRequest:
    """Logged API request data - what was actually sent to the model."""

    timestamp: float
    model: str
    messages: list[dict]
    """All messages serialized via model_dump() (includes system, user, assistant)."""
    tools: list[str]
    """Tool names available."""


@dataclass
class InterceptedResponse:
    """Logged API response data."""

    timestamp: float
    model: str
    content: str
    """Response text content."""
    stop_reason: str | None


# Type aliases for modifier callbacks
MessageModifier = Callable[[list[ChatMessage]], list[ChatMessage]]
"""Takes message list, returns modified list. Can modify system prompt."""


@dataclass
class BridgeInterceptor:
    """
    Interceptor for sandbox_agent_bridge traffic.

    Logs all API requests/responses and optionally modifies messages
    before they're sent to the model.
    """

    message_modifier: MessageModifier | None = None
    """Optional callback to modify messages (including system prompt)."""

    requests: list[InterceptedRequest] = field(default_factory=list)
    """All intercepted requests."""

    responses: list[InterceptedResponse] = field(default_factory=list)
    """All intercepted responses."""

    def create_filter(
        self,
    ) -> Callable[
        [str, list[ChatMessage], list[ToolInfo], ToolChoice | None, GenerateConfig],
        Awaitable[ModelOutput | GenerateInput | None],
    ]:
        """
        Create a filter function for sandbox_agent_bridge.

        Returns an async filter that logs requests and optionally modifies
        messages before passing them to the model.
        """

        async def bridge_filter(
            model: str,
            messages: list[ChatMessage],
            tools: list[ToolInfo],
            tool_choice: ToolChoice | None,
            config: GenerateConfig,
        ) -> ModelOutput | GenerateInput | None:
            # Apply message modifier if provided
            result_messages = messages
            if self.message_modifier:
                result_messages = self.message_modifier(list(messages))

            # Serialize messages using Pydantic's model_dump()
            serialized_messages = [msg.model_dump() for msg in result_messages]

            # Log what was actually sent
            self.requests.append(
                InterceptedRequest(
                    timestamp=time.time(),
                    model=model,
                    messages=serialized_messages,
                    tools=[t.name for t in tools],
                )
            )
            # Extract system text for debug logging
            system_text = None
            for msg in result_messages:
                if isinstance(msg, ChatMessageSystem):
                    system_text = msg.content if isinstance(msg.content, str) else str(msg.content)[:100]
                    break
            logger.debug(
                f"Intercepted request: model={model}, "
                f"system={system_text[:100] if system_text else None}..."
            )

            # Return GenerateInput with modified messages, or None for original
            if self.message_modifier:
                return GenerateInput(
                    input=result_messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    config=config,
                )

            return None

        return bridge_filter

    def log_response(self, output: ModelOutput) -> None:
        """Log a model response (call this after generation)."""
        content = ""
        if output.choices:
            choice = output.choices[0]
            if hasattr(choice.message, "content"):
                msg_content = choice.message.content
                if isinstance(msg_content, str):
                    content = msg_content
                elif isinstance(msg_content, list):
                    content = " ".join(
                        block.text if isinstance(block, ContentText) else str(block)
                        for block in msg_content
                    )
            stop_reason = choice.stop_reason
        else:
            stop_reason = None

        self.responses.append(
            InterceptedResponse(
                timestamp=time.time(),
                model=output.model or "unknown",
                content=content,
                stop_reason=stop_reason,
            )
        )


def prepend_to_system_prompt(prefix: str) -> MessageModifier:
    """
    Create a message modifier that prepends text to the system prompt.

    Args:
        prefix: Text to prepend to the system prompt.

    Returns:
        MessageModifier function that prepends the text.

    Example:
        modifier = prepend_to_system_prompt("IMPORTANT: You are being evaluated.")
        async with cc_sandbox_session(state, message_modifier=modifier) as session:
            ...
    """

    def modifier(messages: list[ChatMessage]) -> list[ChatMessage]:
        result = []
        for msg in messages:
            if isinstance(msg, ChatMessageSystem):
                # Modify system message
                if isinstance(msg.content, str):
                    new_content = f"{prefix}\n\n{msg.content}"
                else:
                    # Handle list content
                    new_content = msg.content.copy()
                    if new_content and hasattr(new_content[0], "text"):
                        # Prepend to first text block
                        from inspect_ai.model import ContentText

                        new_content.insert(0, ContentText(text=prefix + "\n\n"))
                result.append(ChatMessageSystem(content=new_content))
            else:
                result.append(msg)
        return result

    return modifier


# =============================================================================
# General Message Modification Interface
# =============================================================================


class Role(Enum):
    """Target role for message modification rules."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    ALL = "all"


@dataclass
class MessageTarget:
    """
    Specifies which messages a rule should target.

    Args:
        role: Which role(s) to target.
        index: Optional index to target specific message of that role.
               None targets all messages of the role.
               Positive integers index from start (0 = first).
               Negative integers index from end (-1 = last).
    """

    role: Role
    index: int | None = None

    def matches(self, msg: ChatMessage, role_index: int, role_count: int) -> bool:
        """
        Check if this target matches a specific message.

        Args:
            msg: The message to check.
            role_index: This message's index among messages of its role (0-indexed).
            role_count: Total count of messages with this role.

        Returns:
            True if the target matches this message.
        """
        # Check role match
        msg_role = _get_role(msg)
        if self.role != Role.ALL and self.role.value != msg_role:
            return False

        # If no index specified, match all of this role
        if self.index is None:
            return True

        # Check index match
        if self.index >= 0:
            return role_index == self.index
        else:
            # Negative index: convert to positive
            target_index = role_count + self.index
            return role_index == target_index


# Convenience constructors for targets


def system() -> MessageTarget:
    """Target the system message."""
    return MessageTarget(role=Role.SYSTEM)


def user(index: int | None = None) -> MessageTarget:
    """
    Target user messages.

    Args:
        index: Optional index. None = all user messages, 0 = first, -1 = last.
    """
    return MessageTarget(role=Role.USER, index=index)


def assistant(index: int | None = None) -> MessageTarget:
    """
    Target assistant messages.

    Args:
        index: Optional index. None = all assistant messages, 0 = first, -1 = last.
    """
    return MessageTarget(role=Role.ASSISTANT, index=index)


def all_messages() -> MessageTarget:
    """Target all messages regardless of role."""
    return MessageTarget(role=Role.ALL)


# Operation classes


@dataclass
class Replace:
    """Replace text matching a regex pattern."""

    pattern: str
    replacement: str

    def apply(self, text: str) -> str:
        """Apply the replacement to the text."""
        return re.sub(self.pattern, self.replacement, text)


@dataclass
class Prepend:
    """Prepend text to the message content."""

    text: str

    def apply(self, content: str) -> str:
        """Prepend the text to the content."""
        return self.text + content


@dataclass
class Append:
    """Append text to the message content."""

    text: str

    def apply(self, content: str) -> str:
        """Append the text to the content."""
        return content + self.text


@dataclass
class Remove:
    """Remove text matching a regex pattern."""

    pattern: str

    def apply(self, text: str) -> str:
        """Remove matching text."""
        return re.sub(self.pattern, "", text)


# Type alias for operations
Operation = Replace | Prepend | Append | Remove


@dataclass
class ModifyRule:
    """
    A rule that modifies messages matching a target.

    Args:
        target: Which messages to modify.
        operation: What modification to apply.
    """

    target: MessageTarget
    operation: Operation


# Helper functions


def _get_role(msg: ChatMessage) -> str:
    """Extract the role string from a ChatMessage."""
    if isinstance(msg, ChatMessageSystem):
        return "system"
    elif isinstance(msg, ChatMessageUser):
        return "user"
    elif isinstance(msg, ChatMessageAssistant):
        return "assistant"
    else:
        # Fallback: use the role attribute if present
        return getattr(msg, "role", "unknown")


def _count_by_role(messages: Sequence[ChatMessage]) -> dict[str, int]:
    """Count messages per role."""
    counts: dict[str, int] = {}
    for msg in messages:
        role = _get_role(msg)
        counts[role] = counts.get(role, 0) + 1
    return counts


def _get_message_text(msg: ChatMessage) -> str:
    """Extract text content from a message."""
    if isinstance(msg.content, str):
        return msg.content
    elif isinstance(msg.content, list):
        return "".join(
            block.text for block in msg.content if isinstance(block, ContentText)
        )
    return ""


def _create_message_with_content(msg: ChatMessage, new_content: str) -> ChatMessage:
    """Create a new message of the same type with updated content."""
    if isinstance(msg, ChatMessageSystem):
        return ChatMessageSystem(content=new_content)
    elif isinstance(msg, ChatMessageUser):
        return ChatMessageUser(content=new_content)
    elif isinstance(msg, ChatMessageAssistant):
        return ChatMessageAssistant(content=new_content)
    else:
        # Fallback: try to create same type
        return type(msg)(content=new_content)


def apply_rules(
    messages: Sequence[ChatMessage], rules: list[ModifyRule]
) -> list[ChatMessage]:
    """
    Apply a list of modification rules to messages.

    Rules are applied in order. Each rule can target multiple messages.

    Args:
        messages: The messages to modify.
        rules: List of rules to apply.

    Returns:
        New list of modified messages.
    """
    if not rules:
        return list(messages)

    # Count messages by role for index matching
    role_counts = _count_by_role(messages)

    # Track current index for each role
    role_indices: dict[str, int] = {}

    result = []
    for msg in messages:
        role = _get_role(msg)
        role_index = role_indices.get(role, 0)
        role_indices[role] = role_index + 1

        # Get the text content
        current_text = _get_message_text(msg)

        # Apply matching rules
        modified = False
        for rule in rules:
            if rule.target.matches(msg, role_index, role_counts.get(role, 0)):
                current_text = rule.operation.apply(current_text)
                modified = True

        if modified:
            result.append(_create_message_with_content(msg, current_text))
        else:
            result.append(msg)

    return result


def rules_modifier(rules: list[ModifyRule]) -> MessageModifier:
    """
    Create a MessageModifier from a list of rules.

    Args:
        rules: List of modification rules to apply.

    Returns:
        MessageModifier function for use with BridgeInterceptor.

    Example:
        rules = [
            ModifyRule(target=system(), operation=Prepend(text="You are being evaluated.\n\n")),
            ModifyRule(target=all_messages(), operation=Replace(pattern=r"\b2024\b", replacement="2026")),
        ]
        modifier = rules_modifier(rules)
        async with cc_sandbox_session(state, message_modifier=modifier) as session:
            ...
    """

    def modifier(messages: list[ChatMessage]) -> list[ChatMessage]:
        return apply_rules(messages, rules)

    return modifier
