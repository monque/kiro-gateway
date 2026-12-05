# -*- coding: utf-8 -*-

"""
Unit tests for Kiro API error enhancement system.
Tests enhance_kiro_error() function and KiroErrorInfo dataclass.
"""

import json
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from kiro.kiro_errors import (
    CONTEXT_OVERFLOW_MESSAGE,
    FORMAT_ANTHROPIC,
    FORMAT_OPENAI,
    KiroErrorCategory,
    KiroErrorInfo,
    KiroUpstreamHttpError,
    enhance_kiro_error,
    format_kiro_error_for_client,
    log_client_error_hint,
    parse_kiro_error,
    streaming_error_http_status,
    to_upstream_http_error,
)


# Real upstream body observed for an over-long conversation (issue: "Model context limit reached")
CONTEXT_OVERFLOW_BODY = json.dumps({
    "message": "Input is too long.",
    "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
})


class TestEnhanceKiroErrorContentLength:
    """Tests for CONTENT_LENGTH_EXCEEDS_THRESHOLD error enhancement."""
    
    def test_content_length_error_enhanced_successfully(self):
        """
        What it does: Verifies CONTENT_LENGTH_EXCEEDS_THRESHOLD is enhanced with user-friendly message.
        Purpose: Ensure cryptic Amazon error is replaced with clear, actionable message (issue #63).
        """
        print("Setup: Creating error JSON with CONTENT_LENGTH_EXCEEDS_THRESHOLD...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: User message is enhanced...")
        print(f"Comparing user_message: Expected 'Model context limit reached...', Got '{error_info.user_message}'")
        assert error_info.user_message == CONTEXT_OVERFLOW_MESSAGE
        assert error_info.category == KiroErrorCategory.CONTEXT_OVERFLOW
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        assert error_info.original_message == "Input is too long."
    
    def test_content_length_error_preserves_original_message(self):
        """
        What it does: Verifies original message is preserved for logging.
        Purpose: Ensure debugging information is not lost during enhancement.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Original message preserved...")
        assert error_info.original_message == "Input is too long."
        assert error_info.original_message != error_info.user_message
    
    def test_content_length_error_reason_string_correct(self):
        """
        What it does: Verifies reason is correctly preserved as string.
        Purpose: Ensure reason field can be used for programmatic error handling.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Reason is correct string value...")
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        assert isinstance(error_info.reason, str)
    
    def test_content_length_error_no_reason_suffix(self):
        """
        What it does: Verifies enhanced message doesn't include (reason: ...) suffix.
        Purpose: Ensure clean, user-friendly message without technical codes.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: No (reason: ...) in user message...")
        assert "(reason:" not in error_info.user_message
        assert "CONTENT_LENGTH_EXCEEDS_THRESHOLD" not in error_info.user_message


class TestEnhanceKiroErrorMonthlyLimit:
    """Tests for MONTHLY_REQUEST_COUNT error enhancement."""
    
    def test_monthly_limit_error_enhanced_successfully(self):
        """
        What it does: Verifies MONTHLY_REQUEST_COUNT is enhanced with user-friendly message.
        Purpose: Ensure monthly quota error is clear and actionable.
        """
        print("Setup: Creating error JSON with MONTHLY_REQUEST_COUNT...")
        error_json = {
            "message": "You have reached the limit.",
            "reason": "MONTHLY_REQUEST_COUNT"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: User message is enhanced...")
        assert error_info.user_message == "Monthly request limit exceeded. Account has reached its monthly quota."
        assert error_info.reason == "MONTHLY_REQUEST_COUNT"
        assert error_info.original_message == "You have reached the limit."
    
    def test_monthly_limit_error_no_reason_suffix(self):
        """
        What it does: Verifies enhanced message doesn't include (reason: ...) suffix.
        Purpose: Ensure clean, user-friendly message without technical codes.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "You have reached the limit.",
            "reason": "MONTHLY_REQUEST_COUNT"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: No (reason: ...) in user message...")
        assert "(reason:" not in error_info.user_message
        assert "MONTHLY_REQUEST_COUNT" not in error_info.user_message


class TestEnhanceKiroErrorInvalidModelId:
    """Tests for INVALID_MODEL_ID error enhancement."""
    
    def test_invalid_model_id_enhanced_successfully(self):
        """
        What it does: Verifies INVALID_MODEL_ID is enhanced with user-friendly message.
        Purpose: Ensure model availability error clearly indicates both possible causes.
        """
        print("Setup: Creating error JSON with INVALID_MODEL_ID...")
        error_json = {
            "message": "Invalid model ID. Please select a different model to continue.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: User message is enhanced...")
        print(f"Comparing user_message: Expected 'Invalid model ID or insufficient subscription level to use it.', Got '{error_info.user_message}'")
        assert error_info.user_message == "Invalid model ID or insufficient subscription level to use it."
        assert error_info.reason == "INVALID_MODEL_ID"
        assert error_info.original_message == "Invalid model ID. Please select a different model to continue."
    
    def test_invalid_model_id_preserves_original_message(self):
        """
        What it does: Verifies original message is preserved for logging.
        Purpose: Ensure debugging information is not lost during enhancement.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Invalid model ID. Please select a different model to continue.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Original message preserved...")
        assert error_info.original_message == "Invalid model ID. Please select a different model to continue."
        assert error_info.original_message != error_info.user_message
    
    def test_invalid_model_id_reason_string_correct(self):
        """
        What it does: Verifies reason is correctly preserved as string.
        Purpose: Ensure reason field can be used for programmatic error handling.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Invalid model ID. Please select a different model to continue.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Reason is correct string value...")
        assert error_info.reason == "INVALID_MODEL_ID"
        assert isinstance(error_info.reason, str)
    
    def test_invalid_model_id_no_reason_suffix(self):
        """
        What it does: Verifies enhanced message doesn't include (reason: ...) suffix.
        Purpose: Ensure clean, user-friendly message without technical codes.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Invalid model ID. Please select a different model to continue.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: No (reason: ...) in user message...")
        assert "(reason:" not in error_info.user_message
        assert "INVALID_MODEL_ID" not in error_info.user_message
    
    def test_invalid_model_id_mentions_both_causes(self):
        """
        What it does: Verifies message mentions both possible causes (invalid ID and subscription).
        Purpose: Ensure users understand both potential reasons for the error.
        """
        print("Setup: Creating error JSON...")
        error_json = {
            "message": "Invalid model ID. Please select a different model to continue.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Message mentions both causes...")
        message_lower = error_info.user_message.lower()
        # Should mention "invalid" or "model id"
        assert "invalid" in message_lower or "model id" in message_lower
        # Should mention "subscription" or "level"
        assert "subscription" in message_lower or "level" in message_lower
    
    def test_invalid_model_id_with_different_original_message(self):
        """
        What it does: Verifies enhancement works regardless of original message text.
        Purpose: Ensure enhancement is based on reason code, not message text.
        """
        print("Setup: Creating error JSON with different original message...")
        error_json = {
            "message": "Model not found.",
            "reason": "INVALID_MODEL_ID"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Same enhanced message regardless of original...")
        assert error_info.user_message == "Invalid model ID or insufficient subscription level to use it."
        assert error_info.original_message == "Model not found."


class TestEnhanceKiroErrorUnknown:
    """Tests for unknown error handling."""
    
    def test_unknown_reason_keeps_original_with_suffix(self):
        """
        What it does: Verifies unknown reasons keep original message with (reason: ...) suffix.
        Purpose: Ensure unrecognized errors are passed through with context.
        """
        print("Setup: Creating error JSON with unknown reason...")
        error_json = {
            "message": "Something went wrong.",
            "reason": "UNKNOWN_FUTURE_ERROR"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Original message with reason suffix...")
        print(f"User message: {error_info.user_message}")
        assert error_info.user_message == "Something went wrong. (reason: UNKNOWN_FUTURE_ERROR)"
        assert error_info.reason == "UNKNOWN_FUTURE_ERROR"
        assert error_info.original_message == "Something went wrong."
    
    def test_unknown_reason_preserved_as_string(self):
        """
        What it does: Verifies unknown reasons are preserved as-is (not mapped to "UNKNOWN").
        Purpose: Ensure graceful handling of future Amazon error codes without information loss.
        """
        print("Setup: Creating error JSON with unknown reason...")
        error_json = {
            "message": "Error occurred.",
            "reason": "RATE_LIMIT_EXCEEDED"  # Future error not yet enhanced
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Reason preserved as original string...")
        assert error_info.reason == "RATE_LIMIT_EXCEEDED"
        assert error_info.user_message == "Error occurred. (reason: RATE_LIMIT_EXCEEDED)"
    
    def test_missing_reason_field_uses_unknown(self):
        """
        What it does: Verifies missing reason field defaults to UNKNOWN.
        Purpose: Ensure graceful handling of errors without reason field.
        """
        print("Setup: Creating error JSON without reason field...")
        error_json = {
            "message": "An error occurred."
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Reason is UNKNOWN, no suffix in message...")
        assert error_info.reason == "UNKNOWN"
        assert error_info.user_message == "An error occurred."
        assert "(reason:" not in error_info.user_message
    
    def test_reason_unknown_string_no_suffix(self):
        """
        What it does: Verifies reason="UNKNOWN" doesn't add redundant suffix.
        Purpose: Ensure clean message when reason is explicitly UNKNOWN.
        """
        print("Setup: Creating error JSON with reason='UNKNOWN'...")
        error_json = {
            "message": "Unknown error.",
            "reason": "UNKNOWN"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: No redundant (reason: UNKNOWN) suffix...")
        assert error_info.user_message == "Unknown error."
        assert "(reason: UNKNOWN)" not in error_info.user_message


class TestEnhanceKiroErrorEdgeCases:
    """Tests for edge cases and malformed input."""
    
    def test_empty_error_json_uses_defaults(self):
        """
        What it does: Verifies empty error JSON uses default values.
        Purpose: Ensure graceful handling of malformed API responses.
        """
        print("Setup: Creating empty error JSON...")
        error_json = {}
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Default values used...")
        assert error_info.original_message == "Unknown error"
        assert error_info.reason == "UNKNOWN"
        assert error_info.user_message == "Unknown error"
    
    def test_missing_message_field_uses_default(self):
        """
        What it does: Verifies missing message field uses "Unknown error" default.
        Purpose: Ensure graceful handling when message field is absent.
        """
        print("Setup: Creating error JSON without message field...")
        error_json = {
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Default message used, but enhancement still applied...")
        assert error_info.original_message == "Unknown error"
        # Enhancement should still work based on reason
        assert error_info.user_message == CONTEXT_OVERFLOW_MESSAGE
    
    def test_empty_message_string_preserved(self):
        """
        What it does: Verifies empty message string is preserved (not replaced with default).
        Purpose: Ensure explicit empty strings are distinguished from missing fields.
        """
        print("Setup: Creating error JSON with empty message...")
        error_json = {
            "message": "",
            "reason": "SOME_ERROR"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Empty string preserved...")
        assert error_info.original_message == ""
        assert error_info.user_message == " (reason: SOME_ERROR)"
    
    def test_none_values_handled_gracefully(self):
        """
        What it does: Verifies None values in error JSON are handled gracefully.
        Purpose: Ensure robustness against unexpected None values.
        """
        print("Setup: Creating error JSON with None values...")
        error_json = {
            "message": None,
            "reason": None
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Defaults used for None values...")
        assert error_info.original_message == "Unknown error"
        assert error_info.reason == "UNKNOWN"
    
    def test_extra_fields_ignored(self):
        """
        What it does: Verifies extra fields in error JSON are ignored.
        Purpose: Ensure forward compatibility with future API changes.
        """
        print("Setup: Creating error JSON with extra fields...")
        error_json = {
            "message": "Error occurred.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD",
            "extra_field": "extra_value",
            "another_field": 123
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Extra fields don't affect enhancement...")
        assert error_info.user_message == CONTEXT_OVERFLOW_MESSAGE
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
    
    def test_case_sensitive_reason_matching(self):
        """
        What it does: Verifies reason matching is case-sensitive.
        Purpose: Ensure exact string matching (Amazon API uses uppercase).
        """
        print("Setup: Creating error JSON with lowercase reason...")
        error_json = {
            "message": "Error.",
            "reason": "content_length_exceeds_threshold"  # lowercase
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Lowercase reason not matched, passed through as-is...")
        assert error_info.reason == "content_length_exceeds_threshold"
        assert error_info.user_message == "Error. (reason: content_length_exceeds_threshold)"


class TestEnhanceKiroErrorMessageQuality:
    """Tests for message quality and user experience."""
    
    def test_enhanced_message_is_user_friendly(self):
        """
        What it does: Verifies enhanced message is clear and non-technical.
        Purpose: Ensure end users can understand the error without technical knowledge.
        """
        print("Setup: Creating CONTENT_LENGTH_EXCEEDS_THRESHOLD error...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Message is user-friendly...")
        message = error_info.user_message
        # Should mention "context limit" (technical but understandable)
        assert "context limit" in message.lower()
        # Should mention "conversation" (user-facing term)
        assert "conversation" in message.lower()
        # Should NOT contain technical jargon
        assert "threshold" not in message.lower()
        assert "input" not in message.lower()
    
    def test_enhanced_message_indicates_model_limitation(self):
        """
        What it does: Verifies message indicates it's a model limitation, not gateway error.
        Purpose: Ensure users understand the error is from the model, not our service.
        """
        print("Setup: Creating CONTENT_LENGTH_EXCEEDS_THRESHOLD error...")
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Message indicates model limitation...")
        message = error_info.user_message
        assert "model" in message.lower()
        assert "limit" in message.lower()
    
    def test_unknown_error_preserves_original_context(self):
        """
        What it does: Verifies unknown errors preserve original message for context.
        Purpose: Ensure users get Amazon's original error when we can't enhance it.
        """
        print("Setup: Creating unknown error...")
        error_json = {
            "message": "Service temporarily unavailable.",
            "reason": "SERVICE_UNAVAILABLE"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Original message preserved with reason...")
        assert "Service temporarily unavailable" in error_info.user_message
        assert "SERVICE_UNAVAILABLE" in error_info.user_message


class TestKiroErrorInfoDataclass:
    """Tests for KiroErrorInfo dataclass."""
    
    def test_kiro_error_info_creation(self):
        """
        What it does: Verifies KiroErrorInfo can be created with all fields.
        Purpose: Ensure dataclass structure is correct.
        """
        print("Setup: Creating KiroErrorInfo...")
        error_info = KiroErrorInfo(
            reason="CONTENT_LENGTH_EXCEEDS_THRESHOLD",
            user_message="Test message",
            original_message="Original message"
        )
        
        print("Verification: All fields accessible...")
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        assert error_info.user_message == "Test message"
        assert error_info.original_message == "Original message"
    
    def test_kiro_error_info_fields_accessible(self):
        """
        What it does: Verifies KiroErrorInfo fields can be accessed.
        Purpose: Ensure error info structure is usable.
        """
        print("Setup: Creating KiroErrorInfo...")
        error_info = KiroErrorInfo(
            reason="UNKNOWN",
            user_message="Message",
            original_message="Original"
        )
        
        print("Verification: Fields are accessible...")
        assert hasattr(error_info, 'reason')
        assert hasattr(error_info, 'user_message')
        assert hasattr(error_info, 'original_message')


class TestEnhanceKiroErrorIntegration:
    """Integration tests for real-world scenarios."""
    
    def test_real_world_content_length_error(self):
        """
        What it does: Verifies enhancement works with real Kiro API error format.
        Purpose: Ensure compatibility with actual Amazon API responses (issue #63).
        """
        print("Setup: Creating real-world error JSON from Kiro API...")
        # This is the actual format from issue #63
        error_json = {
            "message": "Input is too long.",
            "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        }
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Real-world error enhanced correctly...")
        assert "Model context limit reached" in error_info.user_message
        assert "Conversation size exceeds model capacity" in error_info.user_message
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
    
    def test_multiple_errors_enhanced_independently(self):
        """
        What it does: Verifies multiple errors can be enhanced independently.
        Purpose: Ensure stateless enhancement (no side effects between calls).
        """
        print("Setup: Creating multiple error JSONs...")
        error1 = {"message": "Error 1", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}
        error2 = {"message": "Error 2", "reason": "UNKNOWN_ERROR"}
        error3 = {"message": "Error 3"}
        
        print("Action: Enhancing all errors...")
        info1 = enhance_kiro_error(error1)
        info2 = enhance_kiro_error(error2)
        info3 = enhance_kiro_error(error3)
        
        print("Verification: Each error enhanced independently...")
        assert info1.user_message == CONTEXT_OVERFLOW_MESSAGE
        assert info2.user_message == "Error 2 (reason: UNKNOWN_ERROR)"
        assert info3.user_message == "Error 3"
        # Verify no cross-contamination
        assert info1.original_message == "Error 1"
        assert info2.original_message == "Error 2"
        assert info3.original_message == "Error 3"


class TestEnhanceImproperlyFormedRequest:
    """Tests for 'Improperly formed request.' error enhancement (issue #73)."""

    def test_enhance_improperly_formed_request_null_reason(self):
        """
        'Improperly formed request.' with null/UNKNOWN reason is enhanced
        to a clear payload-size message.
        """
        error_json = {
            "message": "Improperly formed request.",
            "reason": None,
        }
        error_info = enhance_kiro_error(error_json)

        assert "problem persists" in error_info.user_message
        assert "jwadow/kiro-gateway" in error_info.user_message
        assert error_info.original_message == "Improperly formed request."

    def test_enhance_improperly_formed_request_unknown_reason(self):
        """Same enhancement when reason field is missing (defaults to UNKNOWN)."""
        error_json = {"message": "Improperly formed request."}
        error_info = enhance_kiro_error(error_json)

        assert "problem persists" in error_info.user_message

    def test_improperly_formed_with_real_reason_not_enhanced(self):
        """If reason is a real code, don't apply the size-limit enhancement."""
        error_json = {
            "message": "Improperly formed request.",
            "reason": "VALIDATION_ERROR",
        }
        error_info = enhance_kiro_error(error_json)

        # Should fall through to generic handler, not the size-limit message
        assert "payload size exceeded" not in error_info.user_message
        assert error_info.category == KiroErrorCategory.UNKNOWN


# =============================================================================
# Tests for client-facing error category
# =============================================================================

class TestKiroErrorCategory:
    """Tests for the client-facing category assigned by enhance_kiro_error()."""
    
    def test_context_overflow_is_classified(self):
        """
        What it does: Verifies CONTENT_LENGTH_EXCEEDS_THRESHOLD gets CONTEXT_OVERFLOW category.
        Purpose: Ensure the error can be rendered with a standard client-recognizable shape.
        """
        print("Setup: Creating context overflow error...")
        error_json = {"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Category is CONTEXT_OVERFLOW...")
        assert error_info.category == KiroErrorCategory.CONTEXT_OVERFLOW
        assert error_info.category.value == "context_overflow"
    
    @pytest.mark.parametrize("reason,message", [
        ("MONTHLY_REQUEST_COUNT", "You have reached the limit."),
        ("INVALID_MODEL_ID", "Invalid model ID."),
        ("SOME_FUTURE_REASON", "Something went wrong."),
    ])
    def test_other_reasons_are_not_classified(self, reason, message):
        """
        What it does: Verifies reasons without a standard client equivalent stay UNKNOWN.
        Purpose: Keep legacy gateway error shapes for everything except classified errors.
        """
        print(f"Setup: Creating error with reason '{reason}'...")
        error_json = {"message": message, "reason": reason}
        
        print("Action: Enhancing error...")
        error_info = enhance_kiro_error(error_json)
        
        print("Verification: Category is UNKNOWN...")
        assert error_info.category == KiroErrorCategory.UNKNOWN
    
    def test_missing_reason_is_not_classified(self):
        """
        What it does: Verifies an error without reason gets UNKNOWN category.
        Purpose: Ensure default category does not claim a standard shape.
        """
        print("Action: Enhancing error without reason...")
        error_info = enhance_kiro_error({"message": "An error occurred."})
        
        assert error_info.category == KiroErrorCategory.UNKNOWN
    
    def test_improperly_formed_request_is_not_classified(self):
        """
        What it does: Verifies the "Improperly formed request." enhancement is not classified.
        Purpose: Ensure payload-size errors keep their existing non-standard shape.
        """
        print("Action: Enhancing 'Improperly formed request.' error...")
        error_info = enhance_kiro_error({"message": "Improperly formed request.", "reason": None})
        
        assert "problem persists" in error_info.user_message
        assert error_info.category == KiroErrorCategory.UNKNOWN
    
    def test_dataclass_defaults_to_unknown_category(self):
        """
        What it does: Verifies KiroErrorInfo can still be built with three positional fields.
        Purpose: Ensure backward compatibility for code constructing KiroErrorInfo directly.
        """
        print("Action: Creating KiroErrorInfo without category...")
        error_info = KiroErrorInfo("SOME_REASON", "Message", "Original")
        
        print("Verification: Default category is UNKNOWN...")
        assert error_info.category == KiroErrorCategory.UNKNOWN


class TestContextOverflowMessageActionable:
    """Tests for the actionable context overflow message."""
    
    def test_message_keeps_stable_prefix(self):
        """
        What it does: Verifies the first two sentences are unchanged from earlier gateway versions.
        Purpose: Clients and users matching on the historical wording keep working.
        """
        print("Verification: Stable prefix preserved...")
        assert CONTEXT_OVERFLOW_MESSAGE.startswith(
            "Model context limit reached. Conversation size exceeds model capacity."
        )
    
    def test_message_tells_how_to_fix(self):
        """
        What it does: Verifies the message says what to do, not only what went wrong.
        Purpose: Error messages must be actionable for end users.
        """
        print("Verification: Message contains recovery steps...")
        message_lower = CONTEXT_OVERFLOW_MESSAGE.lower()
        assert "start a new session" in message_lower
        assert "compact" in message_lower
    
    def test_message_points_to_client_context_window_setting(self):
        """
        What it does: Verifies the message mentions the client-side context window setting.
        Purpose: A client that assumes a too-large window never compacts in time - the most common cause.
        """
        print("Verification: Message mentions client context window setting...")
        message_lower = CONTEXT_OVERFLOW_MESSAGE.lower()
        assert "context window" in message_lower
        assert "client" in message_lower
    
    def test_message_uses_prompt_too_long_wording(self):
        """
        What it does: Verifies the message contains the phrase "prompt is too long".
        Purpose: Anthropic-compatible clients and agent harnesses match on this phrase to trigger compaction.
        """
        print("Verification: Message contains 'prompt is too long'...")
        assert "prompt is too long" in CONTEXT_OVERFLOW_MESSAGE.lower()
    
    def test_message_has_no_technical_codes(self):
        """
        What it does: Verifies the raw Kiro reason code is not leaked into the message.
        Purpose: Keep the message user-friendly (the code travels in the error "code" field instead).
        """
        print("Verification: No raw reason code in message...")
        assert "CONTENT_LENGTH_EXCEEDS_THRESHOLD" not in CONTEXT_OVERFLOW_MESSAGE
        assert "threshold" not in CONTEXT_OVERFLOW_MESSAGE.lower()
    
    def test_message_is_single_line_plain_text(self):
        """
        What it does: Verifies the message is one ASCII line without braces.
        Purpose: Safe for SSE transport, loguru formatting and truncation in access logs.
        """
        print("Verification: Single-line ASCII message...")
        assert "\n" not in CONTEXT_OVERFLOW_MESSAGE
        assert CONTEXT_OVERFLOW_MESSAGE.isascii()
        assert "{" not in CONTEXT_OVERFLOW_MESSAGE and "}" not in CONTEXT_OVERFLOW_MESSAGE


# =============================================================================
# Tests for parsing raw upstream error bodies
# =============================================================================

class TestParseKiroError:
    """Tests for parse_kiro_error() - the single entry point for raw upstream bodies."""
    
    def test_parses_known_json_error(self):
        """
        What it does: Verifies a real upstream context overflow body is enhanced and classified.
        Purpose: Ensure the production error body is handled end to end.
        """
        print(f"Setup: Raw body: {CONTEXT_OVERFLOW_BODY}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(CONTEXT_OVERFLOW_BODY)
        
        print("Verification: Enhanced and classified...")
        assert error_info.reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD"
        assert error_info.original_message == "Input is too long."
        assert error_info.user_message == CONTEXT_OVERFLOW_MESSAGE
        assert error_info.category == KiroErrorCategory.CONTEXT_OVERFLOW
    
    def test_parses_json_with_surrounding_whitespace(self):
        """
        What it does: Verifies leading/trailing whitespace around the JSON body is tolerated.
        Purpose: Upstream proxies and servers sometimes pad the body.
        """
        print("Action: Parsing padded body...")
        error_info = parse_kiro_error(f"  \n{CONTEXT_OVERFLOW_BODY}\n  ")
        
        assert error_info.category == KiroErrorCategory.CONTEXT_OVERFLOW
    
    def test_invalid_json_is_passed_through(self):
        """
        What it does: Verifies a non-JSON body (e.g. HTML from a proxy) is surfaced verbatim.
        Purpose: Never hide the upstream error behind a generic message or crash the gateway.
        """
        print("Setup: HTML error page from a proxy...")
        body = "<html><body>Bad Gateway</body></html>"
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(body)
        
        print("Verification: Body passed through unclassified...")
        assert error_info.user_message == body
        assert error_info.original_message == body
        assert error_info.reason == "UNKNOWN"
        assert error_info.category == KiroErrorCategory.UNKNOWN
    
    @pytest.mark.parametrize("body", [
        "[]",                    # empty array
        "[1, 2, 3]",             # array
        '"Service Unavailable"', # JSON string scalar
        "429",                   # number
        "null",                  # null
        "true",                  # boolean
        "{\"message\": \"a\",",   # truncated JSON
        "{invalid}",             # broken object
        "{'message': 'a'}",      # single quotes are not JSON
    ])
    def test_non_object_json_is_passed_through(self, body):
        """
        What it does: Verifies JSON that is not an object is surfaced verbatim.
        Purpose: The legacy inline parser crashed with AttributeError on such bodies (gateway returned 500).
        """
        print(f"Setup: Malformed upstream body: {body!r}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(body)
        
        print("Verification: Body passed through, no exception...")
        assert error_info.user_message == body
        assert error_info.reason == "UNKNOWN"
        assert error_info.category == KiroErrorCategory.UNKNOWN
    
    @pytest.mark.parametrize("body", ["", " ", "\n", "\t \n"])
    def test_empty_body_is_passed_through(self, body):
        """
        What it does: Verifies empty and whitespace-only bodies do not raise.
        Purpose: Preserve the legacy behavior of returning the raw (empty) body.
        """
        print(f"Setup: Empty body: {body!r}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(body)
        
        print("Verification: Raw body returned...")
        assert error_info.user_message == body
        assert error_info.reason == "UNKNOWN"
    
    def test_none_is_treated_as_empty_body(self):
        """
        What it does: Verifies None input is treated as an empty body.
        Purpose: Never raise even if a caller passes None instead of a string.
        """
        print("Action: Parsing None...")
        error_info = parse_kiro_error(None)
        
        assert error_info.user_message == ""
        assert error_info.original_message == ""
    
    def test_pascal_case_message_is_used_as_fallback(self):
        """
        What it does: Verifies AWS JSON 1.1 bodies with PascalCase "Message" are read.
        Purpose: Do not report "Unknown error" when the upstream did send a message.
        """
        print("Setup: PascalCase AWS error body...")
        error_info = parse_kiro_error('{"Message": "Access denied", "Code": "AccessDeniedException"}')
        
        print("Verification: Message extracted...")
        assert error_info.original_message == "Access denied"
        assert error_info.user_message == "Access denied"
    
    def test_empty_lowercase_message_wins_over_pascal_case(self):
        """
        What it does: Verifies an explicit empty "message" is not replaced by "Message".
        Purpose: Preserve the distinction between an empty and a missing field.
        """
        print("Action: Parsing body with empty message and Message present...")
        error_info = parse_kiro_error('{"message": "", "Message": "fallback", "reason": "R"}')
        
        assert error_info.original_message == ""
        assert error_info.user_message == " (reason: R)"
    
    @pytest.mark.parametrize("value,expected", [
        (123, "123"),
        (4.5, "4.5"),
        (True, "True"),
        ({"code": 1}, '{"code": 1}'),
        ([1, 2], "[1, 2]"),
    ])
    def test_non_string_message_is_coerced(self, value, expected):
        """
        What it does: Verifies non-string "message" values are converted to strings.
        Purpose: Prevent TypeError when routes slice the message for logging.
        """
        print(f"Setup: message = {value!r}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(json.dumps({"message": value, "reason": "SOME_ERROR"}))
        
        print("Verification: Message coerced to string...")
        assert isinstance(error_info.user_message, str)
        assert error_info.user_message == f"{expected} (reason: SOME_ERROR)"
    
    @pytest.mark.parametrize("value,expected", [
        (123, "123"),
        (None, "UNKNOWN"),
        ({"a": 1}, '{"a": 1}'),
        ([1], "[1]"),
    ])
    def test_non_string_reason_is_coerced(self, value, expected):
        """
        What it does: Verifies non-string "reason" values are converted to strings.
        Purpose: Ensure reason is always a str so failover classification and logging are type-safe.
        """
        print(f"Setup: reason = {value!r}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(json.dumps({"message": "Boom", "reason": value}))
        
        print("Verification: Reason coerced...")
        assert error_info.reason == expected
        assert isinstance(error_info.reason, str)
    
    def test_null_fields_map_to_defaults(self):
        """
        What it does: Verifies explicit null message and reason map to defaults.
        Purpose: Ensure JSON null is handled the same as a missing field.
        """
        print("Action: Parsing body with null fields...")
        error_info = parse_kiro_error('{"message": null, "reason": null}')
        
        assert error_info.original_message == "Unknown error"
        assert error_info.reason == "UNKNOWN"
    
    def test_extra_fields_do_not_affect_classification(self):
        """
        What it does: Verifies extra upstream fields are ignored by the parser.
        Purpose: Forward compatibility with future API changes.
        """
        print("Action: Parsing body with extra fields...")
        error_info = parse_kiro_error(
            '{"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD", "foo": [1]}'
        )
        
        assert error_info.category == KiroErrorCategory.CONTEXT_OVERFLOW
    
    @pytest.mark.parametrize("body", [
        "", " ", "not json", "[]", "{}", "null", "3", '{"message": 1}', '{"reason": 2}',
        '{"message": {"x": 1}, "reason": [1, {"y": 2}]}', "🙂", "{", "}", "\x00",
    ])
    def test_never_raises_and_returns_string_fields(self, body):
        """
        What it does: Hammers parse_kiro_error with hostile bodies.
        Purpose: An untrusted upstream body must never crash the gateway or yield non-string fields.
        """
        print(f"Setup: Hostile body: {body!r}")
        
        print("Action: Parsing...")
        error_info = parse_kiro_error(body)
        
        print("Verification: KiroErrorInfo with string fields...")
        assert isinstance(error_info, KiroErrorInfo)
        assert isinstance(error_info.reason, str)
        assert isinstance(error_info.user_message, str)
        assert isinstance(error_info.original_message, str)
        assert isinstance(error_info.category, KiroErrorCategory)


# =============================================================================
# Tests for client-facing error rendering
# =============================================================================

class TestFormatKiroErrorForClient:
    """Tests for format_kiro_error_for_client()."""
    
    def setup_method(self):
        """Creates a classified (context overflow) and an unclassified error for each test."""
        print("Setup: Building classified and unclassified errors...")
        self.overflow = parse_kiro_error(CONTEXT_OVERFLOW_BODY)
        self.unclassified = parse_kiro_error('{"message": "Boom", "reason": "SOME_ERROR"}')
    
    def test_openai_context_overflow_uses_standard_code(self):
        """
        What it does: Verifies context overflow is rendered with OpenAI code "context_length_exceeded".
        Purpose: OpenAI-compatible clients recognize this code and recover (compact and retry).
        """
        print("Action: Formatting for OpenAI API...")
        body = format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI)
        
        print(f"Verification: Body: {body}")
        assert body["error"]["code"] == "context_length_exceeded"
    
    def test_openai_context_overflow_uses_invalid_request_error_type(self):
        """
        What it does: Verifies context overflow uses type "invalid_request_error".
        Purpose: Match the OpenAI error taxonomy instead of the gateway-specific "kiro_api_error".
        """
        print("Action: Formatting for OpenAI API...")
        body = format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI)
        
        print("Verification: Type is invalid_request_error...")
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["param"] == "messages"
    
    def test_openai_context_overflow_carries_actionable_message(self):
        """
        What it does: Verifies the OpenAI body carries the enhanced message.
        Purpose: Human users see what happened and how to fix it.
        """
        print("Action: Formatting for OpenAI API...")
        body = format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI)
        
        assert body["error"]["message"] == CONTEXT_OVERFLOW_MESSAGE
    
    def test_anthropic_context_overflow_uses_invalid_request_error(self):
        """
        What it does: Verifies context overflow is rendered as Anthropic invalid_request_error.
        Purpose: Anthropic-compatible clients map 400 + invalid_request_error to a client-side error.
        """
        print("Action: Formatting for Anthropic API...")
        body = format_kiro_error_for_client(self.overflow, 400, FORMAT_ANTHROPIC)
        
        print(f"Verification: Body: {body}")
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"] == CONTEXT_OVERFLOW_MESSAGE
    
    def test_openai_unclassified_keeps_legacy_shape(self):
        """
        What it does: Verifies unclassified errors keep type "kiro_api_error" and numeric code.
        Purpose: Backward compatibility for clients built against the gateway's existing errors.
        """
        print("Action: Formatting unclassified error for OpenAI API...")
        body = format_kiro_error_for_client(self.unclassified, 500, FORMAT_OPENAI)
        
        print(f"Verification: Body: {body}")
        assert body["error"]["type"] == "kiro_api_error"
        assert body["error"]["code"] == 500
        assert body["error"]["message"] == "Boom (reason: SOME_ERROR)"
    
    def test_anthropic_unclassified_keeps_legacy_shape(self):
        """
        What it does: Verifies unclassified errors keep Anthropic type "api_error".
        Purpose: Backward compatibility with the gateway's existing Anthropic errors.
        """
        print("Action: Formatting unclassified error for Anthropic API...")
        body = format_kiro_error_for_client(self.unclassified, 500, FORMAT_ANTHROPIC)
        
        print(f"Verification: Body: {body}")
        assert body == {"type": "error", "error": {"type": "api_error", "message": "Boom (reason: SOME_ERROR)"}}
    
    @pytest.mark.parametrize("status_code", [400, 402, 403, 408, 429, 500, 502, 503, 504])
    def test_legacy_openai_code_mirrors_upstream_status(self, status_code):
        """
        What it does: Verifies the legacy OpenAI code equals the upstream HTTP status.
        Purpose: Preserve the existing contract for unclassified errors.
        """
        print(f"Action: Formatting with status {status_code}...")
        body = format_kiro_error_for_client(self.unclassified, status_code, FORMAT_OPENAI)
        
        assert body["error"]["code"] == status_code
    
    def test_unsupported_format_raises_value_error(self):
        """
        What it does: Verifies an unknown format type raises ValueError.
        Purpose: Fail loudly on programmer errors instead of returning an unexpected shape.
        """
        print("Action: Formatting with unsupported format...")
        
        with pytest.raises(ValueError) as exc_info:
            format_kiro_error_for_client(self.overflow, 400, "gemini")
        
        print(f"Caught: {exc_info.value}")
        assert "gemini" in str(exc_info.value)
        assert FORMAT_OPENAI in str(exc_info.value)
        assert FORMAT_ANTHROPIC in str(exc_info.value)
    
    @pytest.mark.parametrize("format_type", [FORMAT_OPENAI, FORMAT_ANTHROPIC])
    def test_payload_is_json_serializable(self, format_type):
        """
        What it does: Verifies the rendered body can be serialized to JSON.
        Purpose: It is returned as a JSONResponse body and streamed inside SSE events.
        """
        print(f"Action: Serializing {format_type} payload...")
        body = format_kiro_error_for_client(self.overflow, 400, format_type)
        
        assert json.loads(json.dumps(body)) == body
    
    @pytest.mark.parametrize("format_type", [FORMAT_OPENAI, FORMAT_ANTHROPIC])
    def test_does_not_mutate_error_info(self, format_type):
        """
        What it does: Verifies formatting leaves the parsed error untouched.
        Purpose: The same error is reused for logging and failover bookkeeping.
        """
        print("Setup: Snapshotting error info...")
        before = (self.overflow.reason, self.overflow.user_message, self.overflow.original_message, self.overflow.category)
        
        print("Action: Formatting twice...")
        format_kiro_error_for_client(self.overflow, 400, format_type)
        format_kiro_error_for_client(self.overflow, 400, format_type)
        
        print("Verification: Error info unchanged...")
        after = (self.overflow.reason, self.overflow.user_message, self.overflow.original_message, self.overflow.category)
        assert before == after


class TestClientDetectionContract:
    """
    Documents what agent clients match on to recognize "request too long".
    
    OpenCode classifies an error as context overflow when a 4xx response body or
    message contains "context_length_exceeded", or when the message matches
    phrases such as "prompt is too long". Only then does it compact and retry.
    """
    
    def setup_method(self):
        """Parses the real upstream context overflow body."""
        print("Setup: Parsing context overflow body...")
        self.overflow = parse_kiro_error(CONTEXT_OVERFLOW_BODY)
    
    def test_openai_body_contains_context_length_exceeded(self):
        """
        What it does: Verifies the serialized OpenAI body contains "context_length_exceeded".
        Purpose: Clients scan the whole response body for this code.
        """
        print("Action: Serializing OpenAI body...")
        raw_body = json.dumps(format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI))
        
        print("Verification: Code present in raw body...")
        assert "context_length_exceeded" in raw_body.lower()
    
    @pytest.mark.parametrize("format_type", [FORMAT_OPENAI, FORMAT_ANTHROPIC])
    def test_message_matches_prompt_too_long_pattern(self, format_type):
        """
        What it does: Verifies the serialized body matches the "prompt is too long" phrase.
        Purpose: Clients without access to the body (e.g. SDK-normalized errors) match on the message.
        """
        print(f"Action: Serializing {format_type} body...")
        raw_body = json.dumps(format_kiro_error_for_client(self.overflow, 400, format_type))
        
        print("Verification: Phrase present...")
        assert "prompt is too long" in raw_body.lower()
    
    def test_openai_code_is_a_string(self):
        """
        What it does: Verifies the classified OpenAI error code is a string, not a number.
        Purpose: The OpenAI error schema defines code as a string; the legacy numeric 400 broke client-side parsing.
        """
        print("Action: Formatting for OpenAI API...")
        code = format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI)["error"]["code"]
        
        assert isinstance(code, str)
    
    def test_error_is_delivered_before_streaming_starts(self):
        """
        What it does: Verifies the classified payload is plain JSON (not an SSE frame).
        Purpose: The upstream rejection is returned as an HTTP 400 response before the stream begins.
        """
        print("Action: Formatting for OpenAI API...")
        raw_body = json.dumps(format_kiro_error_for_client(self.overflow, 400, FORMAT_OPENAI))
        
        assert not raw_body.startswith("data:")
        assert "[DONE]" not in raw_body


class TestLogClientErrorHint:
    """Tests for log_client_error_hint()."""
    
    def test_context_overflow_logs_hint_with_model_and_window(self):
        """
        What it does: Verifies a hint with the model name and window is logged for context overflow.
        Purpose: Tell the operator the likely cause (client window too large) right in the server log.
        """
        print("Setup: Parsing context overflow body...")
        error_info = parse_kiro_error(CONTEXT_OVERFLOW_BODY)
        
        print("Action: Logging hint...")
        with patch("kiro.kiro_errors.logger") as mock_logger:
            log_client_error_hint(error_info, "gpt-5.6-sol", 200000)
        
        print("Verification: Hint logged with model and window...")
        mock_logger.info.assert_called_once()
        hint = mock_logger.info.call_args[0][0]
        print(f"Hint: {hint}")
        assert "gpt-5.6-sol" in hint
        assert "200000" in hint
        assert "context-window" in hint
    
    def test_unclassified_error_logs_nothing(self):
        """
        What it does: Verifies no hint is logged for errors without a client-side cause.
        Purpose: Keep logs free of noise for unrelated upstream errors.
        """
        print("Setup: Parsing unclassified error...")
        error_info = parse_kiro_error('{"message": "Boom", "reason": "SOME_ERROR"}')
        
        print("Action: Logging hint...")
        with patch("kiro.kiro_errors.logger") as mock_logger:
            log_client_error_hint(error_info, "claude-sonnet-4.5", 200000)
        
        print("Verification: Nothing logged...")
        mock_logger.info.assert_not_called()


# =============================================================================
# Tests for upstream HTTP errors raised mid-stream
# =============================================================================

class TestKiroUpstreamHttpError:
    """Tests for KiroUpstreamHttpError and to_upstream_http_error()."""
    
    def test_carries_status_error_info_and_payload(self):
        """
        What it does: Verifies the exception exposes status, parsed error and client payload.
        Purpose: Routes need all three to log and stream the error.
        """
        print("Setup: Building error...")
        error_info = parse_kiro_error(CONTEXT_OVERFLOW_BODY)
        payload = format_kiro_error_for_client(error_info, 400, FORMAT_OPENAI)
        error = KiroUpstreamHttpError(400, error_info, payload)
        
        print("Verification: Attributes...")
        assert error.status_code == 400
        assert error.error_info is error_info
        assert error.client_payload is payload
    
    def test_str_contains_status_and_message(self):
        """
        What it does: Verifies str() includes the upstream status and user message.
        Purpose: Access logs show a meaningful line.
        """
        print("Action: Building error...")
        error = KiroUpstreamHttpError(429, KiroErrorInfo("R", "Slow down", "Slow down"), {})
        
        print(f"Verification: str(error) = '{error}'")
        assert str(error) == "Upstream API error (429): Slow down"
    
    def test_to_upstream_http_error_classified_openai(self):
        """
        What it does: Verifies a context overflow body becomes a KiroUpstreamHttpError with OpenAI payload.
        Purpose: Retried streaming requests deliver the same standard shape as pre-stream errors.
        """
        print("Action: Converting classified body (OpenAI)...")
        error = to_upstream_http_error(400, CONTEXT_OVERFLOW_BODY, FORMAT_OPENAI)
        
        print("Verification: Typed error with standard payload...")
        assert isinstance(error, KiroUpstreamHttpError)
        assert error.status_code == 400
        assert error.client_payload["error"]["code"] == "context_length_exceeded"
    
    def test_to_upstream_http_error_classified_anthropic(self):
        """
        What it does: Verifies the Anthropic payload is used when requested.
        Purpose: Both API surfaces get the same capability.
        """
        print("Action: Converting classified body (Anthropic)...")
        error = to_upstream_http_error(400, CONTEXT_OVERFLOW_BODY, FORMAT_ANTHROPIC)
        
        print("Verification: Anthropic error payload...")
        assert error.client_payload["type"] == "error"
        assert error.client_payload["error"]["type"] == "invalid_request_error"
    
    @pytest.mark.parametrize("status_code,body", [
        (500, "Internal Server Error"),
        (502, "<html>Bad Gateway</html>"),
        (400, '{"message": "Improperly formed request.", "reason": null}'),
        (402, '{"message": "Limit reached", "reason": "MONTHLY_REQUEST_COUNT"}'),
        (400, "[]"),
        (429, ""),
    ])
    def test_to_upstream_http_error_unclassified_returns_none(self, status_code, body):
        """
        What it does: Verifies unclassified bodies return None.
        Purpose: Callers keep their legacy exceptions, so nothing changes for other errors.
        """
        print(f"Setup: status={status_code}, body={body!r}")
        
        print("Action: Converting...")
        error = to_upstream_http_error(status_code, body, FORMAT_OPENAI)
        
        print("Verification: None returned...")
        assert error is None
    
    def test_streaming_error_http_status_prefers_upstream_status(self):
        """
        What it does: Verifies the upstream status is logged for KiroUpstreamHttpError.
        Purpose: A 400 upstream rejection is not a gateway 500.
        """
        print("Action: Building typed error...")
        error = KiroUpstreamHttpError(400, KiroErrorInfo("R", "M", "M"), {})
        
        assert streaming_error_http_status(error) == 400
    
    @pytest.mark.parametrize("error", [
        RuntimeError("boom"),
        ValueError("bad"),
        TimeoutError("late"),
        HTTPException(status_code=504, detail="Model did not respond"),
        GeneratorExit(),
    ])
    def test_streaming_error_http_status_defaults_to_500(self, error):
        """
        What it does: Verifies any other mid-stream error maps to 500.
        Purpose: Preserve the existing log status for unexpected failures and timeouts.
        """
        print(f"Action: Mapping {type(error).__name__}...")
        
        assert streaming_error_http_status(error) == 500
