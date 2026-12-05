# -*- coding: utf-8 -*-

"""
Unit tests for kiro.utils helpers used by usage accounting.

Tests for:
- extract_upstream_model()
"""

from kiro.utils import (
    CONVERSATION_SOURCE_FINGERPRINT,
    ConversationIdentity,
    derive_conversation_id_from_session,
    extract_client_session_id,
    extract_upstream_model,
    normalize_client_session_id,
    resolve_conversation_identity,
)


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


class TestNormalizeClientSessionId:
    """Tests for validating client-provided session IDs."""

    def test_accepts_typical_session_ids(self):
        """
        What it does: Accepts UUIDs and token-like values.
        Purpose: Common client session formats must pass through unchanged.
        """
        assert normalize_client_session_id("550e8400-e29b-41d4-a716-446655440000") == (
            "550e8400-e29b-41d4-a716-446655440000"
        )
        assert normalize_client_session_id("  session_abc.123  ") == "session_abc.123"

    def test_rejects_empty_and_non_string_values(self):
        """
        What it does: Passes None, empty strings and non-strings.
        Purpose: Missing headers must fall back to fingerprinting, not crash.
        """
        assert normalize_client_session_id(None) is None
        assert normalize_client_session_id("") is None
        assert normalize_client_session_id("   ") is None
        assert normalize_client_session_id(123) is None
        assert normalize_client_session_id(["a"]) is None

    def test_rejects_control_characters(self):
        """
        What it does: Passes a value containing a newline.
        Purpose: Prevent log/JSONL injection through headers.
        """
        assert normalize_client_session_id("abc\ndef") is None
        assert normalize_client_session_id("abc\x00def") is None
        assert normalize_client_session_id("abc\x7fdef") is None

    def test_rejects_overlong_values(self):
        """
        What it does: Passes a value longer than the configured cap.
        Purpose: A malformed header must not bloat the ledger.
        """
        from kiro.config import CLIENT_SESSION_ID_MAX_LENGTH

        too_long = "a" * (CLIENT_SESSION_ID_MAX_LENGTH + 1)
        assert normalize_client_session_id(too_long) is None


class TestExtractClientSessionId:
    """Tests for header and metadata extraction precedence."""

    def test_header_is_used_and_source_is_recorded(self):
        """
        What it does: Extracts a session ID from a request header.
        Purpose: The ledger can distinguish client IDs from fingerprints.
        """
        session_id, source = extract_client_session_id(
            {"x-session-id": "session-1"}
        )

        assert session_id == "session-1"
        assert source == "header:x-session-id"

    def test_configured_header_order_wins(self):
        """
        What it does: Sends both dedicated and generic session headers.
        Purpose: The explicit gateway header must take precedence.
        """
        session_id, source = extract_client_session_id(
            {
                "x-session-id": "generic",
                "x-kiro-session-id": "explicit",
            }
        )

        assert session_id == "explicit"
        assert source == "header:x-kiro-session-id"

    def test_plain_dict_lookup_is_case_insensitive(self):
        """
        What it does: Uses differently-cased keys in a plain dict.
        Purpose: Test doubles and ASGI servers may not normalize casing.
        """
        session_id, source = extract_client_session_id(
            {"X-Session-Id": "case-test"}
        )

        assert session_id == "case-test"
        assert source == "header:x-session-id"

    def test_metadata_is_used_when_no_header_present(self):
        """
        What it does: Provides only Anthropic metadata.
        Purpose: Body-based session IDs must work without custom headers.
        """
        session_id, source = extract_client_session_id(
            {}, {"session_id": "meta-1"}
        )

        assert session_id == "meta-1"
        assert source == "body:session_id"

    def test_header_takes_precedence_over_metadata(self):
        """
        What it does: Provides both a header and metadata.
        Purpose: Explicit headers must win over body metadata.
        """
        session_id, source = extract_client_session_id(
            {"x-session-id": "from-header"}, {"session_id": "from-body"}
        )

        assert session_id == "from-header"
        assert source == "header:x-session-id"

    def test_opencode_headers_are_supported_by_default(self):
        """
        What it does: Uses the headers OpenCode sends on every provider request.
        Purpose: OpenCode sends x-opencode-session-id, x-opencode-session and
                 x-session-id; all must resolve without custom configuration.
        """
        for header_name in (
            "x-opencode-session-id",
            "x-opencode-session",
            "x-session-id",
        ):
            session_id, source = extract_client_session_id(
                {header_name: "ses_abc123"}
            )
            assert session_id == "ses_abc123"
            assert source == f"header:{header_name}"

    def test_returns_none_when_nothing_is_provided(self):
        """
        What it does: Passes no headers and no metadata.
        Purpose: Callers must be able to detect the fingerprint fallback.
        """
        assert extract_client_session_id(None, None) == (None, None)
        assert extract_client_session_id({}, {}) == (None, None)


class TestResolveConversationIdentity:
    """Tests for resolving client IDs into the upstream conversation ID."""

    def test_client_id_is_stable_across_turns(self):
        """
        What it does: Resolves the same client ID with growing message lists.
        Purpose: This is the core fix - one logical session must keep one ID
                 even when the system prompt or first message changes.
        """
        headers = {"x-session-id": "stable-session"}
        first = resolve_conversation_identity(
            headers=headers,
            messages=[{"role": "user", "content": "turn 1"}],
        )
        later = resolve_conversation_identity(
            headers=headers,
            messages=[
                {"role": "system", "content": "a changed system prompt"},
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "turn 2"},
            ],
        )

        assert isinstance(first, ConversationIdentity)
        assert first.conversation_id == later.conversation_id
        assert first.client_session_id == "stable-session"
        assert later.client_session_id == "stable-session"
        assert first.source == "header:x-session-id"
        assert later.source == "header:x-session-id"

    def test_different_client_ids_produce_different_conversations(self):
        """
        What it does: Resolves two distinct client IDs.
        Purpose: Separate sessions must not share an upstream conversation.
        """
        a = resolve_conversation_identity(headers={"x-session-id": "a"})
        b = resolve_conversation_identity(headers={"x-session-id": "b"})

        assert a.conversation_id != b.conversation_id

    def test_falls_back_to_fingerprint(self):
        """
        What it does: Resolves without any client-provided ID.
        Purpose: Legacy clients must keep working unchanged.
        """
        identity = resolve_conversation_identity(
            headers={},
            messages=[{"role": "user", "content": "hello"}],
        )

        assert identity.client_session_id is None
        assert identity.source == CONVERSATION_SOURCE_FINGERPRINT
        assert len(identity.conversation_id) == 16

    def test_derivation_is_deterministic_and_hex(self):
        """
        What it does: Derives the upstream ID twice.
        Purpose: Upstream IDs must be stable, 16-char hex strings.
        """
        first = derive_conversation_id_from_session("session-x")
        second = derive_conversation_id_from_session("session-x")

        assert first == second
        assert len(first) == 16
        int(first, 16)  # raises ValueError if not hexadecimal
