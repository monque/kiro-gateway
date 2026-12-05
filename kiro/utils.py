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
Utility functions for Kiro Gateway.

Contains functions for fingerprint generation, header formatting,
and other common utilities.
"""

import hashlib
import json
import uuid
from typing import TYPE_CHECKING, List, Dict, Any, Mapping, NamedTuple, Optional, Tuple

from loguru import logger

from kiro.config import CLIENT_SESSION_HEADERS, CLIENT_SESSION_ID_MAX_LENGTH

if TYPE_CHECKING:
    from kiro.auth import KiroAuthManager


def get_machine_fingerprint() -> str:
    """
    Generates a unique machine fingerprint based on hostname and username.
    
    Used for User-Agent formation to identify a specific gateway installation.
    
    Returns:
        SHA256 hash of the string "{hostname}-{username}-kiro-gateway"
    """
    try:
        import socket
        import getpass
        
        hostname = socket.gethostname()
        username = getpass.getuser()
        unique_string = f"{hostname}-{username}-kiro-gateway"
        
        return hashlib.sha256(unique_string.encode()).hexdigest()
    except Exception as e:
        logger.warning(f"Failed to get machine fingerprint: {e}")
        return hashlib.sha256(b"default-kiro-gateway").hexdigest()


def get_kiro_headers(auth_manager: "KiroAuthManager", token: str) -> dict:
    """
    Builds headers for Kiro API requests.
    
    Includes all necessary headers for authentication and identification:
    - Authorization with Bearer token
    - User-Agent with fingerprint
    - AWS CodeWhisperer specific headers
    
    Args:
        auth_manager: Authentication manager for obtaining fingerprint
        token: Access token for authorization
    
    Returns:
        Dictionary with headers for HTTP request
    """
    fingerprint = auth_manager.fingerprint
    
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/x-amz-json-1.0",
        "x-amz-target": "AmazonCodeWhispererStreamingService.GenerateAssistantResponse",
        "User-Agent": f"aws-sdk-js/1.0.27 ua/2.1 os/win32#10.0.19044 lang/js md/nodejs#22.21.1 api/codewhispererstreaming#1.0.27 m/E KiroIDE-0.7.45-{fingerprint}",
        "x-amz-user-agent": f"aws-sdk-js/1.0.27 KiroIDE-0.7.45-{fingerprint}",
        "x-amzn-codewhisperer-optout": "true",
        "x-amzn-kiro-agent-mode": "vibe",
        "amz-sdk-invocation-id": str(uuid.uuid4()),
        "amz-sdk-request": "attempt=1; max=3",
    }


def extract_upstream_model(kiro_payload: Dict[str, Any]) -> Optional[str]:
    """
    Extract the model ID that will actually be sent to Kiro.

    The payload keeps the resolved/normalized model in
    ``conversationState.currentMessage.userInputMessage.modelId``. Recording
    it in the usage ledger makes it possible to tell which upstream model a
    client-facing alias (e.g. ``claude-haiku-5-5``) was mapped to.

    Args:
        kiro_payload: Payload built by a converter

    Returns:
        Resolved model ID, or None if the payload shape is unexpected
    """
    try:
        model_id = (
            kiro_payload["conversationState"]["currentMessage"]
            ["userInputMessage"]["modelId"]
        )
    except (KeyError, TypeError):
        return None
    return str(model_id) if model_id else None


def generate_completion_id() -> str:
    """
    Generates a unique ID for chat completion.
    
    Returns:
        ID in format "chatcmpl-{uuid_hex}"
    """
    return f"chatcmpl-{uuid.uuid4().hex}"


def generate_conversation_id(messages: List[Dict[str, Any]] = None) -> str:
    """
    Generates a stable conversation ID based on the conversation prefix.

    The ID must stay the same across turns of one conversation so that
    truncation recovery and usage-ledger grouping can follow the session.
    It is therefore derived from the first few messages only: later turns
    append new messages, but the prefix remains unchanged.

    If no messages are provided, falls back to a random UUID for backward
    compatibility.

    Args:
        messages: List of messages in the conversation (optional)

    Returns:
        Stable conversation ID (16-char hex) or random UUID

    Example:
        >>> first_turn = [{"role": "user", "content": "Hello"}]
        >>> later_turn = first_turn + [
        ...     {"role": "assistant", "content": "Hi"},
        ...     {"role": "user", "content": "More"},
        ... ]
        >>> generate_conversation_id(first_turn) == generate_conversation_id(later_turn)
        True
    """
    if not messages:
        # Fallback to random UUID for backward compatibility
        return str(uuid.uuid4())

    # Hash only the stable prefix: leading system messages plus the first
    # user message. Later turns append messages, so anything beyond that
    # would make the ID change on every turn and defeat session grouping.
    key_messages: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "unknown")
        if role == "system":
            key_messages.append(msg)
            continue
        if role == "user":
            key_messages.append(msg)
            break
        # Conversation starts with something else (assistant/tool): anchor
        # on the very first message instead.
        if not key_messages:
            key_messages.append(msg)
            break

    if not key_messages:
        key_messages = messages[:1]

    # Extract role and first 100 chars of content for hashing.
    # This makes the hash stable even if content has minor formatting
    # differences after the first 100 characters.
    simplified_messages = []
    for msg in key_messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")

        # Handle different content formats (string, list, dict)
        if isinstance(content, str):
            content_str = content[:100]
        elif isinstance(content, list):
            # For Anthropic-style content blocks
            content_str = json.dumps(content, sort_keys=True)[:100]
        else:
            content_str = str(content)[:100]

        simplified_messages.append({
            "role": role,
            "content": content_str
        })

    # Generate stable hash
    content_json = json.dumps(simplified_messages, sort_keys=True)
    hash_digest = hashlib.sha256(content_json.encode()).hexdigest()

    # Return first 16 chars for readability (still 64 bits of entropy)
    return hash_digest[:16]


# Conversation identity sources recorded in the usage ledger.
CONVERSATION_SOURCE_FINGERPRINT = "fingerprint"
CONVERSATION_SOURCE_HEADER_PREFIX = "header:"
CONVERSATION_SOURCE_BODY_PREFIX = "body:"

# Metadata keys checked, in order, inside the request body. Anthropic clients
# can put a stable identifier into `metadata` instead of sending a header.
_CLIENT_SESSION_METADATA_KEYS: Tuple[str, ...] = (
    "session_id",
    "sessionId",
    "conversation_id",
    "conversationId",
    "client_session_id",
    "clientSessionId",
)


class ConversationIdentity(NamedTuple):
    """
    Resolved conversation identity for one request.

    Attributes:
        conversation_id: Value sent to Kiro as `conversationState.conversationId`
            (always a 16-char hex string)
        client_session_id: Raw client-provided session ID, or None when the
            gateway fell back to content fingerprinting
        source: Where the identity came from. Either "fingerprint" or
            "header:<name>" / "body:<key>"
    """

    conversation_id: str
    client_session_id: Optional[str]
    source: str


def normalize_client_session_id(value: Any) -> Optional[str]:
    """
    Validate and normalize a client-provided session ID.

    The raw value is trimmed, must be non-empty, must not contain control
    characters (which would allow log/JSONL injection), and must not exceed
    CLIENT_SESSION_ID_MAX_LENGTH. Invalid values are ignored so a malformed
    header cannot break request serving or bloat the ledger.

    Args:
        value: Raw header or metadata value

    Returns:
        Normalized session ID, or None when the value is unusable
    """
    if value is None:
        return None
    if not isinstance(value, str):
        return None

    candidate = value.strip()
    if not candidate:
        return None
    if len(candidate) > CLIENT_SESSION_ID_MAX_LENGTH:
        logger.debug(
            f"Ignoring client session ID longer than "
            f"{CLIENT_SESSION_ID_MAX_LENGTH} characters"
        )
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in candidate):
        logger.debug("Ignoring client session ID containing control characters")
        return None
    return candidate


def _lookup_header(headers: Optional[Mapping[str, str]], name: str) -> Optional[str]:
    """
    Read a header value with case-insensitive fallback.

    Starlette's Headers object is already case-insensitive, but routes may be
    exercised with plain dicts in tests. This helper supports both.

    Args:
        headers: Request headers (Starlette Headers or a plain mapping)
        name: Lowercase header name

    Returns:
        Header value, or None when absent
    """
    if headers is None:
        return None

    try:
        value = headers.get(name)  # type: ignore[union-attr]
    except (AttributeError, TypeError):
        value = None
    if value is not None:
        return value

    items = getattr(headers, "items", None)
    if callable(items):
        lowered = name.lower()
        for key, candidate in items():
            if str(key).lower() == lowered:
                return candidate
    return None


def extract_client_session_id(
    headers: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract a client-provided session ID from headers or body metadata.

    Headers are checked in CLIENT_SESSION_HEADERS order first, then the
    body metadata keys. Header values are preferred because they are explicit
    and cannot be confused with unrelated metadata.

    Args:
        headers: Request headers
        metadata: Optional request metadata mapping (Anthropic `metadata`)

    Returns:
        Tuple of (session ID, source). Source is "header:<name>" or
        "body:<key>"; both values are None when no usable ID was found.

    Examples:
        >>> extract_client_session_id({"x-session-id": "abc"})
        ('abc', 'header:x-session-id')
    """
    for header_name in CLIENT_SESSION_HEADERS:
        session_id = normalize_client_session_id(
            _lookup_header(headers, header_name)
        )
        if session_id:
            return session_id, f"{CONVERSATION_SOURCE_HEADER_PREFIX}{header_name}"

    if metadata:
        for key in _CLIENT_SESSION_METADATA_KEYS:
            session_id = normalize_client_session_id(metadata.get(key))
            if session_id:
                return session_id, f"{CONVERSATION_SOURCE_BODY_PREFIX}{key}"

    return None, None


def derive_conversation_id_from_session(client_session_id: str) -> str:
    """
    Derive a stable upstream conversation ID from a client session ID.

    Kiro receives a `conversationId` string; the gateway keeps the 16-char hex
    format used by the legacy fingerprint so upstream behavior does not change.
    Hashing also keeps client identifiers out of upstream requests.

    Args:
        client_session_id: Validated client session ID

    Returns:
        16-char hex conversation ID
    """
    digest = hashlib.sha256(
        f"kiro-gateway:client-session:{client_session_id}".encode("utf-8")
    ).hexdigest()
    return digest[:16]


def resolve_conversation_identity(
    headers: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
) -> ConversationIdentity:
    """
    Resolve the conversation identity for a request.

    Prefers a stable client-provided session ID (header or metadata) and falls
    back to the legacy content fingerprint. Using the client ID removes the
    dependency on system-prompt and first-message stability, which is what
    causes one logical session to be split into several upstream conversations.

    Args:
        headers: Request headers
        metadata: Optional request metadata mapping
        messages: Request messages used by the fingerprint fallback

    Returns:
        Resolved ConversationIdentity
    """
    client_session_id, source = extract_client_session_id(headers, metadata)
    if client_session_id:
        return ConversationIdentity(
            conversation_id=derive_conversation_id_from_session(client_session_id),
            client_session_id=client_session_id,
            source=source or CONVERSATION_SOURCE_FINGERPRINT,
        )

    return ConversationIdentity(
        conversation_id=generate_conversation_id(messages),
        client_session_id=None,
        source=CONVERSATION_SOURCE_FINGERPRINT,
    )


def generate_tool_call_id() -> str:
    """
    Generates a unique ID for tool call.
    
    Returns:
        ID in format "call_{uuid_hex[:8]}"
    """
    return f"call_{uuid.uuid4().hex[:8]}"