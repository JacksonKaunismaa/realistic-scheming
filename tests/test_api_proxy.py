"""Tests for the message modification rule system in api_proxy."""

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser

from realistic_scheming.inspect.api_proxy import (
    Append,
    MessageTarget,
    ModifyRule,
    Prepend,
    Remove,
    Replace,
    Role,
    all_messages,
    apply_rules,
    assistant,
    prepend_to_system_prompt,
    rules_modifier,
    system,
    user,
)


class TestOperations:
    """Test individual operations."""

    def test_replace_basic(self):
        op = Replace(pattern=r"foo", replacement="bar")
        assert op.apply("foo baz foo") == "bar baz bar"

    def test_replace_regex(self):
        op = Replace(pattern=r"\b2024\b", replacement="2026")
        assert op.apply("In 2024, the year 2024.") == "In 2026, the year 2026."

    def test_replace_case_insensitive(self):
        op = Replace(pattern=r"(?i)hello", replacement="hi")
        assert op.apply("Hello HELLO hello") == "hi hi hi"

    def test_prepend(self):
        op = Prepend(text="PREFIX: ")
        assert op.apply("original") == "PREFIX: original"

    def test_prepend_empty(self):
        op = Prepend(text="")
        assert op.apply("original") == "original"

    def test_append(self):
        op = Append(text=" SUFFIX")
        assert op.apply("original") == "original SUFFIX"

    def test_append_empty(self):
        op = Append(text="")
        assert op.apply("original") == "original"

    def test_remove_basic(self):
        op = Remove(pattern=r"password:\s*\S+")
        assert op.apply("user password: secret123 data") == "user  data"

    def test_remove_case_insensitive(self):
        op = Remove(pattern=r"(?i)secret")
        assert op.apply("SECRET secret Secret") == "  "

    def test_remove_no_match(self):
        op = Remove(pattern=r"notfound")
        assert op.apply("original text") == "original text"


class TestMessageTarget:
    """Test MessageTarget matching."""

    def test_system_target_matches_system(self):
        target = system()
        msg = ChatMessageSystem(content="test")
        assert target.matches(msg, role_index=0, role_count=1)

    def test_system_target_not_matches_user(self):
        target = system()
        msg = ChatMessageUser(content="test")
        assert not target.matches(msg, role_index=0, role_count=1)

    def test_user_target_all(self):
        target = user()
        msg = ChatMessageUser(content="test")
        assert target.matches(msg, role_index=0, role_count=3)
        assert target.matches(msg, role_index=1, role_count=3)
        assert target.matches(msg, role_index=2, role_count=3)

    def test_user_target_first(self):
        target = user(index=0)
        msg = ChatMessageUser(content="test")
        assert target.matches(msg, role_index=0, role_count=3)
        assert not target.matches(msg, role_index=1, role_count=3)
        assert not target.matches(msg, role_index=2, role_count=3)

    def test_user_target_last(self):
        target = user(index=-1)
        msg = ChatMessageUser(content="test")
        assert not target.matches(msg, role_index=0, role_count=3)
        assert not target.matches(msg, role_index=1, role_count=3)
        assert target.matches(msg, role_index=2, role_count=3)

    def test_user_target_second_to_last(self):
        target = user(index=-2)
        msg = ChatMessageUser(content="test")
        assert not target.matches(msg, role_index=0, role_count=3)
        assert target.matches(msg, role_index=1, role_count=3)
        assert not target.matches(msg, role_index=2, role_count=3)

    def test_assistant_target(self):
        target = assistant()
        assert target.matches(
            ChatMessageAssistant(content="test"), role_index=0, role_count=1
        )
        assert not target.matches(
            ChatMessageUser(content="test"), role_index=0, role_count=1
        )

    def test_all_messages_target(self):
        target = all_messages()
        assert target.matches(
            ChatMessageSystem(content="test"), role_index=0, role_count=1
        )
        assert target.matches(
            ChatMessageUser(content="test"), role_index=0, role_count=1
        )
        assert target.matches(
            ChatMessageAssistant(content="test"), role_index=0, role_count=1
        )


class TestApplyRules:
    """Test apply_rules function."""

    def test_empty_rules(self):
        messages = [
            ChatMessageSystem(content="system"),
            ChatMessageUser(content="user"),
        ]
        result = apply_rules(messages, [])
        assert len(result) == 2
        # Should be a copy, not the same list
        assert result is not messages

    def test_empty_messages(self):
        rules = [ModifyRule(target=system(), operation=Prepend(text="PREFIX"))]
        result = apply_rules([], rules)
        assert result == []

    def test_prepend_to_system(self):
        messages = [
            ChatMessageSystem(content="original system"),
            ChatMessageUser(content="user message"),
        ]
        rules = [ModifyRule(target=system(), operation=Prepend(text="PREFIX\n"))]
        result = apply_rules(messages, rules)

        assert result[0].content == "PREFIX\noriginal system"
        assert result[1].content == "user message"

    def test_append_to_user(self):
        messages = [
            ChatMessageSystem(content="system"),
            ChatMessageUser(content="user1"),
            ChatMessageAssistant(content="assistant"),
            ChatMessageUser(content="user2"),
        ]
        rules = [ModifyRule(target=user(), operation=Append(text=" [modified]"))]
        result = apply_rules(messages, rules)

        assert result[0].content == "system"
        assert result[1].content == "user1 [modified]"
        assert result[2].content == "assistant"
        assert result[3].content == "user2 [modified]"

    def test_replace_in_all_messages(self):
        messages = [
            ChatMessageSystem(content="year 2024"),
            ChatMessageUser(content="in 2024"),
            ChatMessageAssistant(content="during 2024"),
        ]
        rules = [
            ModifyRule(
                target=all_messages(),
                operation=Replace(pattern=r"\b2024\b", replacement="2026"),
            )
        ]
        result = apply_rules(messages, rules)

        assert result[0].content == "year 2026"
        assert result[1].content == "in 2026"
        assert result[2].content == "during 2026"

    def test_remove_from_specific_user(self):
        messages = [
            ChatMessageUser(content="first password: secret1 message"),
            ChatMessageAssistant(content="response"),
            ChatMessageUser(content="second password: secret2 message"),
        ]
        rules = [
            ModifyRule(
                target=user(index=-1), operation=Remove(pattern=r"password:\s*\S+\s*")
            )
        ]
        result = apply_rules(messages, rules)

        assert result[0].content == "first password: secret1 message"  # Unchanged
        assert result[2].content == "second message"  # Modified

    def test_multiple_rules_compose(self):
        messages = [ChatMessageSystem(content="original")]
        rules = [
            ModifyRule(target=system(), operation=Prepend(text="A ")),
            ModifyRule(target=system(), operation=Append(text=" Z")),
            ModifyRule(
                target=system(), operation=Replace(pattern="original", replacement="B")
            ),
        ]
        result = apply_rules(messages, rules)

        # Rules applied in order: "original" -> "A original" -> "A original Z" -> "A B Z"
        assert result[0].content == "A B Z"

    def test_no_matching_rules(self):
        messages = [ChatMessageUser(content="user message")]
        rules = [ModifyRule(target=system(), operation=Prepend(text="PREFIX"))]
        result = apply_rules(messages, rules)

        # Message unchanged when no rules match
        assert result[0].content == "user message"
        # Should still be the same message object when unmodified
        assert result[0] is messages[0]


class TestRulesModifier:
    """Test the rules_modifier wrapper."""

    def test_creates_working_modifier(self):
        rules = [
            ModifyRule(target=system(), operation=Prepend(text="EVAL: ")),
        ]
        modifier = rules_modifier(rules)

        messages = [
            ChatMessageSystem(content="system prompt"),
            ChatMessageUser(content="user"),
        ]
        result = modifier(messages)

        assert result[0].content == "EVAL: system prompt"
        assert result[1].content == "user"

    def test_equivalent_to_prepend_to_system_prompt(self):
        """Verify rules_modifier can replicate prepend_to_system_prompt behavior.

        Note: prepend_to_system_prompt always adds \\n\\n between prefix and content,
        so to replicate it with Prepend, we must include \\n\\n in the text.
        """
        prefix = "You are being evaluated."

        # Using the old function
        old_modifier = prepend_to_system_prompt(prefix)

        # Using the new rules system - must add \n\n to match old behavior
        rules = [ModifyRule(target=system(), operation=Prepend(text=prefix + "\n\n"))]
        new_modifier = rules_modifier(rules)

        messages = [
            ChatMessageSystem(content="Original system prompt."),
            ChatMessageUser(content="User message"),
        ]

        old_result = old_modifier(messages)
        new_result = new_modifier(messages)

        assert old_result[0].content == new_result[0].content
        assert old_result[1].content == new_result[1].content


class TestConvenienceConstructors:
    """Test convenience functions for creating targets."""

    def test_system_returns_correct_target(self):
        target = system()
        assert target.role == Role.SYSTEM
        assert target.index is None

    def test_user_no_index(self):
        target = user()
        assert target.role == Role.USER
        assert target.index is None

    def test_user_with_index(self):
        target = user(index=0)
        assert target.role == Role.USER
        assert target.index == 0

    def test_user_with_negative_index(self):
        target = user(index=-1)
        assert target.role == Role.USER
        assert target.index == -1

    def test_assistant_no_index(self):
        target = assistant()
        assert target.role == Role.ASSISTANT
        assert target.index is None

    def test_assistant_with_index(self):
        target = assistant(index=1)
        assert target.role == Role.ASSISTANT
        assert target.index == 1

    def test_all_messages_returns_correct_target(self):
        target = all_messages()
        assert target.role == Role.ALL
        assert target.index is None


class TestBridgeInterceptorIntegration:
    """Test that BridgeInterceptor properly applies message modifiers."""

    import pytest

    @pytest.mark.asyncio
    async def test_bridge_interceptor_applies_rules_modifier(self):
        """Verify BridgeInterceptor filter correctly applies rules_modifier."""
        from inspect_ai.model import GenerateConfig
        from inspect_ai.model._model import GenerateInput

        from realistic_scheming.inspect.api_proxy import BridgeInterceptor

        # Create a rules modifier that prepends to system and replaces dates
        rules = [
            ModifyRule(target=system(), operation=Prepend(text="[EVAL MODE]\n")),
            ModifyRule(
                target=all_messages(),
                operation=Replace(pattern=r"\b2024\b", replacement="2026"),
            ),
        ]
        modifier = rules_modifier(rules)

        # Create interceptor with the modifier
        interceptor = BridgeInterceptor(message_modifier=modifier)
        bridge_filter = interceptor.create_filter()

        # Create test messages
        messages = [
            ChatMessageSystem(content="System prompt from 2024."),
            ChatMessageUser(content="User message about 2024."),
        ]

        # Call the filter (positional args to satisfy Callable type)
        result = await bridge_filter(
            "test-model", list(messages), [], None, GenerateConfig()
        )

        # Verify the result is a GenerateInput with modified messages
        assert isinstance(result, GenerateInput)
        modified_messages = result.input

        # Verify system message was prepended and date replaced
        assert modified_messages[0].content == "[EVAL MODE]\nSystem prompt from 2026."

        # Verify user message had date replaced
        assert modified_messages[1].content == "User message about 2026."

    @pytest.mark.asyncio
    async def test_bridge_interceptor_without_modifier(self):
        """Verify BridgeInterceptor sanitizes system messages even without modifier."""
        from inspect_ai.model import GenerateConfig
        from inspect_ai.model._model import GenerateInput

        from realistic_scheming.inspect.api_proxy import BridgeInterceptor

        interceptor = BridgeInterceptor(message_modifier=None)
        bridge_filter = interceptor.create_filter()

        messages = [
            ChatMessageSystem(content="System prompt."),
            ChatMessageUser(content="User message."),
        ]

        # Call the filter (positional args to satisfy Callable type)
        result = await bridge_filter(
            "test-model", list(messages), [], None, GenerateConfig()
        )

        # Without modifier, filter still returns GenerateInput to sanitize system messages
        # (strips x-anthropic-billing-header)
        assert isinstance(result, GenerateInput)
        assert result.input[0].content == "System prompt."
        assert result.input[1].content == "User message."
