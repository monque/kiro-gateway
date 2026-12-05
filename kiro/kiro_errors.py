# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Kiro API error enhancement and user-friendly message formatting.

This module provides a centralized system for enhancing cryptic Kiro API errors
with clear, actionable, user-friendly messages and for rendering them in the
error format of the client-facing API (OpenAI or Anthropic).

Architecture:
- KiroErrorCategory: Client-facing category of an upstream error
- KiroErrorInfo: Structured information about an enhanced error
- enhance_kiro_error(): Analyzes error JSON and returns enhanced message
- parse_kiro_error(): Parses a raw upstream error body (tolerates malformed bodies)
- format_kiro_error_for_client(): Renders an error in OpenAI or Anthropic error format
- KiroUpstreamHttpError: Classified upstream HTTP error raised mid-stream
- to_upstream_http_error(): Builds KiroUpstreamHttpError for a raw upstream body

Client compatibility:
Classified errors are rendered with the machine-readable codes that OpenAI and
Anthropic clients use to recognize the condition. A context overflow, for
example, is returned with OpenAI code "context_length_exceeded" and with the
Anthropic type "invalid_request_error" plus a "prompt is too long" message.
Agent clients (OpenCode, Cline, ...) match on these codes and phrases to trigger
their own recovery (compaction and retry). Unclassified errors keep the legacy
gateway shapes.

Example:
    >>> error_json = {"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}
    >>> error_info = enhance_kiro_error(error_json)
    >>> error_info.category
    <KiroErrorCategory.CONTEXT_OVERFLOW: 'context_overflow'>
    >>> format_kiro_error_for_client(error_info, 400, FORMAT_OPENAI)["error"]["code"]
    'context_length_exceeded'
"""

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from loguru import logger


# ==================================================================================================
# Client API Formats
# ==================================================================================================

FORMAT_OPENAI: str = "openai"
FORMAT_ANTHROPIC: str = "anthropic"


# ==================================================================================================
# Error Category
# ==================================================================================================

class KiroErrorCategory(str, Enum):
    """
    Client-facing category of a Kiro API error.
    
    Each category has a standard equivalent in the OpenAI and Anthropic error
    formats, so clients can recognize the condition without parsing messages.
    Errors without a standard equivalent are categorized as UNKNOWN and keep
    the legacy gateway shapes.
    
    Values are stable identifiers that may be logged or returned to clients.
    """
    CONTEXT_OVERFLOW = "context_overflow"
    UNKNOWN = "unknown"


# ==================================================================================================
# Structured Error Information
# ==================================================================================================

@dataclass
class KiroErrorInfo:
    """
    Structured information about a Kiro API error.
    
    Contains both the enhanced user-friendly message and the original
    error details for logging and debugging.
    
    Attributes:
        reason: Error reason code from Kiro API (as string, e.g. "CONTENT_LENGTH_EXCEEDS_THRESHOLD")
        user_message: Enhanced, user-friendly message for end users
        original_message: Original message from Kiro API (for logging)
        category: Client-facing category used to pick the standard error shape
    """
    reason: str
    user_message: str
    original_message: str
    category: KiroErrorCategory = KiroErrorCategory.UNKNOWN


# ==================================================================================================
# Known Error Messages
# ==================================================================================================

# Actionable message for CONTENT_LENGTH_EXCEEDS_THRESHOLD.
#
# The first two sentences are kept stable because clients may match on them.
# "The prompt is too long" is the wording Anthropic-compatible clients match on.
CONTEXT_OVERFLOW_MESSAGE: str = (
    "Model context limit reached. Conversation size exceeds model capacity. "
    "The prompt is too long for this model. "
    "Start a new session, or compact/summarize the conversation, and try again. "
    "If your client lets you configure the model's context window, "
    "make sure it does not exceed the model's real limit."
)

# Fallback reason when Kiro does not provide one
UNKNOWN_REASON: str = "UNKNOWN"

# Fallback message when Kiro does not provide one
UNKNOWN_MESSAGE: str = "Unknown error"

# Standard OpenAI error shape per category: (type, param, code)
_OPENAI_STANDARD_ERRORS: Dict[KiroErrorCategory, Tuple[str, Optional[str], str]] = {
    KiroErrorCategory.CONTEXT_OVERFLOW: ("invalid_request_error", "messages", "context_length_exceeded"),
}

# Standard Anthropic error type per category
_ANTHROPIC_STANDARD_TYPES: Dict[KiroErrorCategory, str] = {
    KiroErrorCategory.CONTEXT_OVERFLOW: "invalid_request_error",
}

# Legacy gateway shapes, used for errors without a standard equivalent
_LEGACY_OPENAI_ERROR_TYPE: str = "kiro_api_error"
_LEGACY_ANTHROPIC_ERROR_TYPE: str = "api_error"


# ==================================================================================================
# Field Coercion
# ==================================================================================================

def _coerce_error_field(value: Any, default: str) -> str:
    """
    Coerce an upstream error field to a plain string.
    
    Malformed upstream bodies must never crash the gateway, so non-string
    values are converted instead of being propagated.
    
    Args:
        value: Raw field value from the error JSON (may be None or non-string)
        default: Value to use when the field is missing or None
    
    Returns:
        String representation of the field (JSON for structured values)
    
    Examples:
        >>> _coerce_error_field("Input is too long.", UNKNOWN_MESSAGE)
        'Input is too long.'
        >>> _coerce_error_field(None, UNKNOWN_MESSAGE)
        'Unknown error'
        >>> _coerce_error_field({"code": 1}, UNKNOWN_MESSAGE)
        '{"code": 1}'
        >>> _coerce_error_field(429, UNKNOWN_MESSAGE)
        '429'
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# ==================================================================================================
# Error Enhancement
# ==================================================================================================

def enhance_kiro_error(error_json: Dict[str, Any]) -> KiroErrorInfo:
    """
    Enhances Kiro API error with user-friendly message.
    
    Takes raw error JSON from Kiro API and returns structured information
    with enhanced, user-friendly messages that help users understand what
    went wrong without technical jargon.
    
    Args:
        error_json: Parsed JSON from Kiro API error response
                   Expected format: {"message": "...", "reason": "..."}
                   The "reason" field is optional. PascalCase "Message"
                   (AWS JSON 1.1 protocol) is accepted as a fallback.
    
    Returns:
        KiroErrorInfo with enhanced message and original details
    
    Raises:
        TypeError: If error_json is not a dictionary (use parse_kiro_error()
                   for untrusted raw bodies)
    
    Example:
        >>> error_json = {"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}
        >>> error_info = enhance_kiro_error(error_json)
        >>> error_info.original_message
        'Input is too long.'
        >>> error_info.user_message.startswith("Model context limit reached.")
        True
    
    Example (unknown error):
        >>> error_json = {"message": "Something went wrong.", "reason": "UNKNOWN_REASON"}
        >>> enhance_kiro_error(error_json).user_message
        'Something went wrong. (reason: UNKNOWN_REASON)'
    """
    # Extract original message and reason from Kiro API response.
    # Empty strings are preserved (explicitly distinguished from missing fields).
    original_message = error_json.get("message")
    if original_message is None:
        original_message = error_json.get("Message")
    original_message = _coerce_error_field(original_message, UNKNOWN_MESSAGE)
    
    reason = _coerce_error_field(error_json.get("reason"), UNKNOWN_REASON)
    
    # Map known reasons to user-friendly messages
    if reason == "CONTENT_LENGTH_EXCEEDS_THRESHOLD":
        # Context limit exceeded - conversation is too long
        user_message = CONTEXT_OVERFLOW_MESSAGE
        category = KiroErrorCategory.CONTEXT_OVERFLOW
    
    elif reason == "MONTHLY_REQUEST_COUNT":
        # Monthly request limit exceeded - account quota exhausted
        user_message = "Monthly request limit exceeded. Account has reached its monthly quota."
        category = KiroErrorCategory.UNKNOWN
    
    elif reason == "INVALID_MODEL_ID":
        # Invalid model name or subscription tier insufficient
        user_message = "Invalid model ID or insufficient subscription level to use it."
        category = KiroErrorCategory.UNKNOWN
    
    elif original_message == "Improperly formed request." and reason in (UNKNOWN_REASON, "null"):
        # Generic 400 error
        user_message = (
            "Kiro API rejected the request. If problem persists, open issue with info and attached debug logs at:"
            "https://github.com/jwadow/kiro-gateway/issues"
        )
        category = KiroErrorCategory.UNKNOWN
    
    # Future error enhancements can be added here:
    # elif reason == "RATE_LIMIT_EXCEEDED":
    #     user_message = "Rate limit exceeded. Too many requests in a short time."
    # elif reason == "INVALID_MODEL":
    #     user_message = "Invalid model specified. The requested model is not available."
    
    else:
        # Unknown error or no enhancement available
        # Keep original message and append reason if present
        if "reason" in error_json and reason != UNKNOWN_REASON:
            user_message = f"{original_message} (reason: {reason})"
        else:
            user_message = original_message
        category = KiroErrorCategory.UNKNOWN
    
    return KiroErrorInfo(
        reason=reason,
        user_message=user_message,
        original_message=original_message,
        category=category
    )


def parse_kiro_error(error_text: str) -> KiroErrorInfo:
    """
    Parse a raw Kiro API error body into KiroErrorInfo.
    
    Single entry point for untrusted upstream bodies. Unlike
    enhance_kiro_error(), this function never raises: a body that is not a
    JSON object (plain text, empty body, JSON array or scalar) is surfaced
    verbatim instead of being misreported or crashing the gateway.
    
    Args:
        error_text: Raw error response body from Kiro API (decoded string,
                   None is treated as an empty body)
    
    Returns:
        KiroErrorInfo with an enhanced message for known errors, or with the
        raw body as message for unparseable ones (category UNKNOWN)
    
    Examples:
        >>> info = parse_kiro_error('{"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}')
        >>> info.category
        <KiroErrorCategory.CONTEXT_OVERFLOW: 'context_overflow'>
        >>> parse_kiro_error("<html>Bad Gateway</html>").user_message
        '<html>Bad Gateway</html>'
        >>> parse_kiro_error("").user_message
        ''
        >>> parse_kiro_error("[1, 2]").reason
        'UNKNOWN'
        >>> parse_kiro_error(None).user_message
        ''
    """
    stripped = error_text.strip() if error_text else ""
    if not stripped:
        return _passthrough_error(error_text)
    
    try:
        error_json = json.loads(stripped)
    except json.JSONDecodeError:
        return _passthrough_error(error_text)
    
    if not isinstance(error_json, dict):
        # A JSON array or scalar is not a Kiro error object
        return _passthrough_error(error_text)
    
    return enhance_kiro_error(error_json)


def _passthrough_error(error_text: str) -> KiroErrorInfo:
    """
    Wrap an unparseable upstream body without interpreting it.
    
    Args:
        error_text: Raw error response body from Kiro API (None is treated as empty)
    
    Returns:
        KiroErrorInfo carrying the raw body as both messages
    """
    raw = error_text if isinstance(error_text, str) else ""
    return KiroErrorInfo(
        reason=UNKNOWN_REASON,
        user_message=raw,
        original_message=raw
    )


# ==================================================================================================
# Client-Facing Error Rendering
# ==================================================================================================

def format_kiro_error_for_client(
    error_info: KiroErrorInfo,
    status_code: int,
    format_type: str = FORMAT_OPENAI
) -> Dict[str, Any]:
    """
    Render a Kiro API error in the error format of the client-facing API.
    
    Classified categories use the standard OpenAI / Anthropic error shape so
    that clients recognize the condition (e.g. to compact and retry). Other
    errors keep the legacy gateway shapes for backward compatibility.
    
    Args:
        error_info: Parsed upstream error
        status_code: HTTP status code returned to the client
        format_type: Client API format (FORMAT_OPENAI or FORMAT_ANTHROPIC)
    
    Returns:
        Dictionary ready to be used as a JSONResponse body
    
    Raises:
        ValueError: If format_type is not a supported client API format
    
    Example (OpenAI, context overflow):
        >>> info = enhance_kiro_error({"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"})
        >>> format_kiro_error_for_client(info, 400, FORMAT_OPENAI)["error"]["code"]
        'context_length_exceeded'
    
    Example (Anthropic, unclassified error):
        >>> info = enhance_kiro_error({"message": "Boom", "reason": "SOME_ERROR"})
        >>> body = format_kiro_error_for_client(info, 500, FORMAT_ANTHROPIC)
        >>> body["error"]["type"]
        'api_error'
    """
    if format_type == FORMAT_ANTHROPIC:
        error_type = _ANTHROPIC_STANDARD_TYPES.get(error_info.category, _LEGACY_ANTHROPIC_ERROR_TYPE)
        return {
            "type": "error",
            "error": {
                "type": error_type,
                "message": error_info.user_message
            }
        }
    
    if format_type == FORMAT_OPENAI:
        standard = _OPENAI_STANDARD_ERRORS.get(error_info.category)
        if standard is not None:
            error_type, param, code = standard
        else:
            error_type, param, code = _LEGACY_OPENAI_ERROR_TYPE, None, status_code
        return {
            "error": {
                "message": error_info.user_message,
                "type": error_type,
                "param": param,
                "code": code
            }
        }
    
    raise ValueError(
        f"Unsupported client API format '{format_type}'. "
        f"Use '{FORMAT_OPENAI}' or '{FORMAT_ANTHROPIC}'."
    )


def log_client_error_hint(error_info: KiroErrorInfo, model: str, context_window: int) -> None:
    """
    Log an operator hint for upstream errors that usually have a client-side cause.
    
    A context overflow is almost always caused by a client that believes the
    model's context window is larger than the limit Kiro enforces, and so never
    compacts the conversation in time. The hint points the operator to that
    setting, which is otherwise hard to discover from a bare 400 error.
    
    Args:
        error_info: Parsed upstream error
        model: Model name as requested by the client
        context_window: Token window the gateway reports usage against for this model
    
    Example:
        >>> info = enhance_kiro_error({"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"})
        >>> log_client_error_hint(info, "claude-sonnet-4.5", 200000)
    """
    if error_info.category is not KiroErrorCategory.CONTEXT_OVERFLOW:
        return
    
    logger.info(
        f"Context overflow on model '{model}': the gateway reports token usage against a "
        f"{context_window}-token window. If the client had not reached its own compaction "
        f"threshold, its context-window setting for this model is larger than the limit "
        f"Kiro enforces - lower it so the client compacts earlier."
    )


# ==================================================================================================
# Mid-Stream Upstream Errors
# ==================================================================================================

class KiroUpstreamHttpError(Exception):
    """
    Classified upstream HTTP error raised while a client stream is in progress.
    
    Raised when Kiro rejects a retried streaming request with an error that has
    a standard client-facing equivalent (e.g. context overflow). By that time
    the HTTP status can no longer be changed, so routes stream ``client_payload``
    to the client before ending the response.
    
    Attributes:
        status_code: HTTP status code returned by Kiro
        error_info: Parsed upstream error
        client_payload: Error body rendered in the client's API format
    
    Example:
        >>> error = KiroUpstreamHttpError(400, KiroErrorInfo("R", "Message", "Message"),
        ...                               {"error": {"message": "Message"}})
        >>> error.status_code
        400
        >>> str(error)
        'Upstream API error (400): Message'
    """
    
    def __init__(
        self,
        status_code: int,
        error_info: KiroErrorInfo,
        client_payload: Dict[str, Any]
    ) -> None:
        """
        Initialize the error.
        
        Args:
            status_code: HTTP status code returned by Kiro
            error_info: Parsed upstream error
            client_payload: Error body rendered in the client's API format
        """
        super().__init__(f"Upstream API error ({status_code}): {error_info.user_message}")
        self.status_code = status_code
        self.error_info = error_info
        self.client_payload = client_payload


def to_upstream_http_error(
    status_code: int,
    error_text: str,
    format_type: str = FORMAT_OPENAI
) -> Optional[KiroUpstreamHttpError]:
    """
    Build a KiroUpstreamHttpError for a raw upstream body when it is classified.
    
    Args:
        status_code: HTTP status code returned by Kiro
        error_text: Raw error response body from Kiro API
        format_type: Client API format (FORMAT_OPENAI or FORMAT_ANTHROPIC)
    
    Returns:
        KiroUpstreamHttpError for errors with a standard client-facing shape,
        None for unclassified errors (callers keep their legacy exception)
    
    Example:
        >>> error = to_upstream_http_error(400, '{"message": "Input is too long.", "reason": "CONTENT_LENGTH_EXCEEDS_THRESHOLD"}')
        >>> error.client_payload["error"]["code"]
        'context_length_exceeded'
        >>> to_upstream_http_error(500, "Internal Server Error") is None
        True
    """
    error_info = parse_kiro_error(error_text)
    if error_info.category is KiroErrorCategory.UNKNOWN:
        return None
    return KiroUpstreamHttpError(
        status_code=status_code,
        error_info=error_info,
        client_payload=format_kiro_error_for_client(error_info, status_code, format_type)
    )


def streaming_error_http_status(error: BaseException) -> int:
    """
    Return the HTTP status to log for an error raised mid-stream.
    
    When Kiro rejects a retried request, the upstream status is the meaningful
    one; any other mid-stream failure is reported as a server error (500).
    
    Args:
        error: Exception raised while streaming a response to the client
    
    Returns:
        Upstream HTTP status for KiroUpstreamHttpError, otherwise 500
    
    Example:
        >>> streaming_error_http_status(RuntimeError("boom"))
        500
        >>> streaming_error_http_status(KiroUpstreamHttpError(429, KiroErrorInfo("R", "M", "M"), {}))
        429
    """
    if isinstance(error, KiroUpstreamHttpError):
        return error.status_code
    return 500
