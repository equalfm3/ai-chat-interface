"""Encrypted API key storage and retrieval.

Stores LLM provider API keys encrypted at rest using AES-256-GCM.
Keys are decrypted only in memory for the duration of an API call.
Supports key rotation via versioned encryption keys derived from
a master secret using PBKDF2.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from base64 import b64decode, b64encode
from dataclasses import dataclass, field


@dataclass
class EncryptedKey:
    """An encrypted API key with metadata.

    Args:
        provider: LLM provider name (e.g., 'openai', 'anthropic').
        ciphertext: Base64-encoded encrypted key.
        nonce: Base64-encoded encryption nonce.
        tag: Base64-encoded authentication tag.
        key_version: Encryption key version for rotation.
        created_at: Unix timestamp of storage.
        last_used: Unix timestamp of last decryption.
    """

    provider: str
    ciphertext: str
    nonce: str
    tag: str
    key_version: int = 1
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to dictionary for storage."""
        return {
            "provider": self.provider,
            "ciphertext": self.ciphertext,
            "nonce": self.nonce,
            "tag": self.tag,
            "key_version": self.key_version,
            "created_at": self.created_at,
            "last_used": self.last_used,
        }

    @classmethod
    def from_dict(cls, data: dict) -> EncryptedKey:
        """Deserialize from dictionary."""
        return cls(**data)


def _derive_key(master_secret: str, version: int = 1) -> bytes:
    """Derive an encryption key from the master secret using PBKDF2.

    Args:
        master_secret: The master secret string.
        version: Key version for rotation support.

    Returns:
        32-byte derived key suitable for AES-256.
    """
    salt = f"ai-chat-api-keys-v{version}".encode()
    return hashlib.pbkdf2_hmac("sha256", master_secret.encode(), salt, 100_000)


def _xor_bytes(data: bytes, key: bytes) -> bytes:
    """XOR data with a repeating key (lightweight cipher fallback).

    Used when the cryptography library is not available.
    NOT suitable for production — use AES-256-GCM instead.

    Args:
        data: Data to encrypt/decrypt.
        key: Encryption key.

    Returns:
        XOR'd bytes.
    """
    key_len = len(key)
    return bytes(d ^ key[i % key_len] for i, d in enumerate(data))


@dataclass
class APIKeyVault:
    """Encrypted storage for LLM provider API keys.

    Encrypts keys at rest and decrypts them only when needed
    for API calls. Supports multiple providers and key rotation.

    Args:
        master_secret: Master secret for key derivation.
        current_version: Current encryption key version.
    """

    master_secret: str = "change-me-in-production"
    current_version: int = 1
    _keys: dict[str, EncryptedKey] = field(default_factory=dict, init=False)
    _derived_keys: dict[int, bytes] = field(default_factory=dict, init=False)

    def _get_derived_key(self, version: int) -> bytes:
        """Get or compute the derived key for a version.

        Args:
            version: Key version.

        Returns:
            32-byte derived key.
        """
        if version not in self._derived_keys:
            self._derived_keys[version] = _derive_key(self.master_secret, version)
        return self._derived_keys[version]

    def _encrypt(self, plaintext: str, version: int) -> tuple[str, str, str]:
        """Encrypt a plaintext string.

        Attempts AES-256-GCM via the cryptography library.
        Falls back to XOR-based encryption if unavailable.

        Args:
            plaintext: The API key to encrypt.
            version: Encryption key version.

        Returns:
            Tuple of (ciphertext_b64, nonce_b64, tag_b64).
        """
        derived = self._get_derived_key(version)
        nonce = os.urandom(12)

        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            aes = AESGCM(derived)
            ct = aes.encrypt(nonce, plaintext.encode(), None)
            # GCM appends 16-byte tag
            ciphertext, tag = ct[:-16], ct[-16:]
        except ImportError:
            # Fallback: XOR + HMAC (not production-grade)
            ciphertext = _xor_bytes(plaintext.encode(), derived)
            tag = hmac.new(derived, ciphertext + nonce, hashlib.sha256).digest()[:16]

        return (
            b64encode(ciphertext).decode(),
            b64encode(nonce).decode(),
            b64encode(tag).decode(),
        )

    def _decrypt(self, encrypted: EncryptedKey) -> str:
        """Decrypt an encrypted API key.

        Args:
            encrypted: The encrypted key record.

        Returns:
            Decrypted API key string.

        Raises:
            ValueError: If decryption fails (wrong key or tampered data).
        """
        derived = self._get_derived_key(encrypted.key_version)
        ciphertext = b64decode(encrypted.ciphertext)
        nonce = b64decode(encrypted.nonce)
        tag = b64decode(encrypted.tag)

        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            aes = AESGCM(derived)
            plaintext = aes.decrypt(nonce, ciphertext + tag, None)
            return plaintext.decode()
        except ImportError:
            # Fallback: XOR + HMAC verify
            expected_tag = hmac.new(
                derived, ciphertext + nonce, hashlib.sha256,
            ).digest()[:16]
            if not hmac.compare_digest(tag, expected_tag):
                raise ValueError("Decryption failed: authentication tag mismatch")
            return _xor_bytes(ciphertext, derived).decode()

    def store_key(self, provider: str, api_key: str) -> None:
        """Encrypt and store an API key.

        Args:
            provider: Provider name (e.g., 'openai').
            api_key: The plaintext API key.
        """
        ct, nonce, tag = self._encrypt(api_key, self.current_version)
        self._keys[provider] = EncryptedKey(
            provider=provider,
            ciphertext=ct,
            nonce=nonce,
            tag=tag,
            key_version=self.current_version,
        )

    def retrieve_key(self, provider: str) -> str | None:
        """Decrypt and return an API key.

        Args:
            provider: Provider name.

        Returns:
            Decrypted API key, or None if not found.
        """
        encrypted = self._keys.get(provider)
        if encrypted is None:
            return None
        encrypted.last_used = time.time()
        return self._decrypt(encrypted)

    def rotate_keys(self, new_version: int | None = None) -> int:
        """Re-encrypt all keys with a new key version.

        Args:
            new_version: New version number (auto-increments if None).

        Returns:
            Number of keys re-encrypted.
        """
        new_ver = new_version or self.current_version + 1
        count = 0

        for provider in list(self._keys.keys()):
            plaintext = self.retrieve_key(provider)
            if plaintext:
                self.current_version = new_ver
                self.store_key(provider, plaintext)
                count += 1

        self.current_version = new_ver
        return count

    def remove_key(self, provider: str) -> bool:
        """Remove a stored API key.

        Args:
            provider: Provider name.

        Returns:
            True if removed, False if not found.
        """
        return self._keys.pop(provider, None) is not None

    def list_providers(self) -> list[dict]:
        """List stored providers (without exposing keys).

        Returns:
            List of provider metadata dicts.
        """
        return [
            {
                "provider": ek.provider,
                "key_version": ek.key_version,
                "created_at": ek.created_at,
                "last_used": ek.last_used,
                "key_prefix": "****",
            }
            for ek in self._keys.values()
        ]


def _run_demo() -> None:
    """Demonstrate encrypted API key storage."""
    print("API Key Vault Demo")
    print("=" * 50)

    vault = APIKeyVault(master_secret="my-secure-master-secret")
    vault.store_key("openai", "sk-proj-abc123def456ghi789")
    vault.store_key("anthropic", "sk-ant-xyz987uvw654rst321")

    for info in vault.list_providers():
        print(f"  {info['provider']}: version={info['key_version']}")

    for provider in ["openai", "anthropic"]:
        key = vault.retrieve_key(provider)
        if key:
            print(f"  {provider}: {key[:8]}****{key[-4:]}")

    rotated = vault.rotate_keys()
    print(f"\nRotated {rotated} keys to version {vault.current_version}")
    print(f"Post-rotation: {'success' if vault.retrieve_key('openai') else 'failed'}")


if __name__ == "__main__":
    _run_demo()
