# -*- coding: utf-8 -*-

"""
Unit tests for kiro.utils helpers used by usage accounting.

Tests for:
- extract_upstream_model()
"""

from kiro.utils import extract_upstream_model


class TestExtractUpstreamModel:
    """Tests for extracting the resolved model ID from a Kiro payload."""

    def test_extracts_model_id(self):
        """
        What it does: Extracts modelId from a well-formed payload.
        Purpose: The ledger needs the actual upstream model, not the alias.
        """
        payload = {
            "conversationState": {
                "currentMessage": {
                    "userInputMessage": {
                        "modelId": "claude-sonnet-4.6",
                    }
                }
            }
        }

        assert extract_upstream_model(payload) == "claude-sonnet-4.6"

    def test_returns_none_for_missing_model_id(self):
        """
        What it does: Handles a payload without a modelId.
        Purpose: Defensive handling of converter shape changes.
        """
        assert extract_upstream_model({}) is None
        assert extract_upstream_model({"conversationState": {}}) is None

    def test_returns_none_for_unexpected_shape(self):
        """
        What it does: Handles non-dict payload values.
        Purpose: Malformed payloads must not crash request handling.
        """
        payload = {"conversationState": {"currentMessage": "not-a-dict"}}
        assert extract_upstream_model(payload) is None

    def test_returns_none_for_empty_model_id(self):
        """
        What it does: Handles an empty modelId.
        Purpose: Empty values must not be recorded as a model name.
        """
        payload = {
            "conversationState": {
                "currentMessage": {"userInputMessage": {"modelId": ""}}
            }
        }
        assert extract_upstream_model(payload) is None


class TestGenerateConversationId:
    """Tests for stable conversation ID generation."""

    def test_same_prefix_with_new_turns_stays_stable(self):
        """
        What it does: Adds new turns to an existing conversation.
        Purpose: One agent session must keep one conversation ID so the
        usage ledger can group its turns.
        """
        from kiro.utils import generate_conversation_id

        first_turn = [{"role": "user", "content": "Build a feature"}]
        later_turn = first_turn + [
            {"role": "assistant", "content": "Working on it"},
            {"role": "user", "content": "Continue"},
        ]
        much_later = later_turn + [
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Next step"},
        ]

        first_id = generate_conversation_id(first_turn)
        later_id = generate_conversation_id(later_turn)
        final_id = generate_conversation_id(much_later)

        assert first_id == later_id
        assert later_id == final_id

    def test_different_first_message_produces_different_id(self):
        """
        What it does: Changes the opening message.
        Purpose: Different conversations must not be merged.
        """
        from kiro.utils import generate_conversation_id

        a = [{"role": "user", "content": "Conversation A"}]
        b = [{"role": "user", "content": "Conversation B"}]

        assert generate_conversation_id(a) != generate_conversation_id(b)

    def test_empty_messages_returns_random_uuid(self):
        """
        What it does: Calls the helper without messages.
        Purpose: Backward-compatible random fallback must remain valid.
        """
        from kiro.utils import generate_conversation_id

        first = generate_conversation_id()
        second = generate_conversation_id()

        assert len(first) == 36
        assert first != second
