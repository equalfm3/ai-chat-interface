"""Session management: JWT issuance, validation, refresh.

Handles user authentication sessions using JSON Web Tokens.
Supports token issuance, validation, expiration, refresh,
and revocation via a server-side blocklist.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass, field


@dataclass
class SessionConfig:
    """Configuration for session management.

    Args:
        secret_key: HMAC signing key for JWTs.
        access_token_ttl: Access token lifetime in seconds.
        refresh_token_ttl: Refresh token lifetime in seconds.
        issuer: Token issuer claim.
    """

    secret_key: str = "change-me-in-production"
    access_token_ttl: int = 3600       # 1 hour
    refresh_token_ttl: int = 604800    # 7 days
    issuer: str = "ai-chat-interface"


@dataclass
class TokenPayload:
    """Decoded JWT payload.

    Args:
        user_id: Unique user identifier.
        session_id: Unique session identifier.
        issued_at: Unix timestamp of issuance.
        expires_at: Unix timestamp of expiration.
        token_type: Either 'access' or 'refresh'.
        issuer: Token issuer.
    """

    user_id: str
    session_id: str
    issued_at: float
    expires_at: float
    token_type: str = "access"
    issuer: str = "ai-chat-interface"

    def is_expired(self) -> bool:
        """Check if this token has expired."""
        return time.time() > self.expires_at

    @property
    def remaining_seconds(self) -> float:
        """Seconds until expiration (negative if expired)."""
        return self.expires_at - time.time()

    def to_dict(self) -> dict:
        """Convert to JWT claims dict."""
        return {
            "sub": self.user_id,
            "sid": self.session_id,
            "iat": self.issued_at,
            "exp": self.expires_at,
            "typ": self.token_type,
            "iss": self.issuer,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TokenPayload:
        """Create from JWT claims dict."""
        return cls(
            user_id=data["sub"],
            session_id=data["sid"],
            issued_at=data["iat"],
            expires_at=data["exp"],
            token_type=data.get("typ", "access"),
            issuer=data.get("iss", "ai-chat-interface"),
        )


def _b64_encode(data: bytes) -> str:
    """URL-safe base64 encode without padding."""
    return urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_decode(s: str) -> bytes:
    """URL-safe base64 decode with padding restoration."""
    padding = 4 - len(s) % 4
    if padding != 4:
        s += "=" * padding
    return urlsafe_b64decode(s)


@dataclass
class SessionManager:
    """Manages JWT-based user sessions.

    Issues, validates, and refreshes tokens. Maintains a
    revocation list for invalidated sessions.

    Args:
        config: Session configuration.
    """

    config: SessionConfig = field(default_factory=SessionConfig)
    _revoked: set[str] = field(default_factory=set, init=False)
    _active_sessions: dict[str, dict] = field(default_factory=dict, init=False)

    def _sign(self, header_payload: str) -> str:
        """Create HMAC-SHA256 signature.

        Args:
            header_payload: The header.payload string to sign.

        Returns:
            Base64-encoded signature.
        """
        sig = hmac.new(
            self.config.secret_key.encode(),
            header_payload.encode(),
            hashlib.sha256,
        ).digest()
        return _b64_encode(sig)

    def create_token(self, user_id: str, token_type: str = "access") -> str:
        """Issue a new JWT token.

        Args:
            user_id: User identifier to embed in the token.
            token_type: 'access' or 'refresh'.

        Returns:
            Encoded JWT string.
        """
        now = time.time()
        ttl = (self.config.access_token_ttl if token_type == "access"
               else self.config.refresh_token_ttl)

        session_id = uuid.uuid4().hex[:16]
        payload = TokenPayload(
            user_id=user_id,
            session_id=session_id,
            issued_at=now,
            expires_at=now + ttl,
            token_type=token_type,
            issuer=self.config.issuer,
        )

        self._active_sessions[session_id] = {
            "user_id": user_id,
            "created_at": now,
            "token_type": token_type,
        }

        header = _b64_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        body = _b64_encode(json.dumps(payload.to_dict()).encode())
        header_payload = f"{header}.{body}"
        signature = self._sign(header_payload)

        return f"{header_payload}.{signature}"

    def validate_token(self, token: str) -> TokenPayload | None:
        """Validate a JWT token.

        Checks signature, expiration, and revocation status.

        Args:
            token: The JWT string to validate.

        Returns:
            Decoded payload if valid, None otherwise.
        """
        parts = token.split(".")
        if len(parts) != 3:
            return None

        header_payload = f"{parts[0]}.{parts[1]}"
        expected_sig = self._sign(header_payload)

        if not hmac.compare_digest(parts[2], expected_sig):
            return None

        try:
            payload_bytes = _b64_decode(parts[1])
            claims = json.loads(payload_bytes)
            payload = TokenPayload.from_dict(claims)
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

        if payload.is_expired():
            return None

        if payload.session_id in self._revoked:
            return None

        return payload

    def refresh_session(self, refresh_token: str) -> tuple[str, str] | None:
        """Issue new access and refresh tokens from a refresh token.

        Args:
            refresh_token: A valid refresh token.

        Returns:
            Tuple of (new_access_token, new_refresh_token), or None if invalid.
        """
        payload = self.validate_token(refresh_token)
        if payload is None or payload.token_type != "refresh":
            return None

        # Revoke old refresh token
        self._revoked.add(payload.session_id)

        access = self.create_token(payload.user_id, "access")
        refresh = self.create_token(payload.user_id, "refresh")
        return access, refresh

    def revoke_session(self, session_id: str) -> None:
        """Revoke a session, invalidating its tokens.

        Args:
            session_id: The session to revoke.
        """
        self._revoked.add(session_id)
        self._active_sessions.pop(session_id, None)

    def revoke_all_user_sessions(self, user_id: str) -> int:
        """Revoke all sessions for a user.

        Args:
            user_id: The user whose sessions to revoke.

        Returns:
            Number of sessions revoked.
        """
        to_revoke = [
            sid for sid, info in self._active_sessions.items()
            if info["user_id"] == user_id
        ]
        for sid in to_revoke:
            self.revoke_session(sid)
        return len(to_revoke)

    @property
    def active_session_count(self) -> int:
        """Number of active (non-revoked) sessions."""
        return len(self._active_sessions)


def _run_demo() -> None:
    """Demonstrate session management with JWT tokens."""
    print("Session Management Demo")
    print("=" * 50)

    manager = SessionManager(SessionConfig(secret_key="demo-secret-key-2024"))

    access = manager.create_token("user_alice", "access")
    refresh = manager.create_token("user_alice", "refresh")
    print(f"\nAccess token:  {access[:50]}...")

    payload = manager.validate_token(access)
    if payload:
        print(f"Validated: user={payload.user_id}, expires_in={payload.remaining_seconds:.0f}s")

    tampered = access[:-5] + "XXXXX"
    print(f"Tampered token valid: {manager.validate_token(tampered) is not None}")

    tokens = manager.refresh_session(refresh)
    if tokens:
        print(f"Refreshed: new access={tokens[0][:40]}...")
        print(f"Old refresh valid: {manager.validate_token(refresh) is not None}")

    print(f"Active sessions: {manager.active_session_count}")


if __name__ == "__main__":
    _run_demo()
