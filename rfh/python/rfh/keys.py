"""Ed25519 signing keys, JWK export and detached signatures over canonical JSON."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Iterable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .canonical import canonicalize


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


@dataclass
class SigningKey:
    kid: str
    private: Ed25519PrivateKey

    @classmethod
    def generate(cls, kid: str) -> "SigningKey":
        return cls(kid, Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, kid: str, seed: bytes) -> "SigningKey":
        """Load a key from its 32-byte seed (store the seed, base64url, in a secret env var)."""
        return cls(kid, Ed25519PrivateKey.from_private_bytes(seed))

    def seed(self) -> bytes:
        return self.private.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                          serialization.NoEncryption())

    def public_jwk(self) -> dict:
        raw = self.private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return {"kty": "OKP", "crv": "Ed25519", "kid": self.kid, "x": b64u(raw)}

    def sign(self, data: bytes) -> str:
        return b64u(self.private.sign(data))


def sign_object(key: SigningKey, obj: dict, field: str = "sig") -> dict:
    """Return a copy of obj with kid and a signature over the canonical JSON of obj (minus `field`)."""
    body = {k: v for k, v in obj.items() if k != field}
    body["kid"] = key.kid
    return {**body, field: key.sign(canonicalize(body))}


def _public_key(jwk: dict) -> Ed25519PublicKey:
    if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
        raise ValueError("not an Ed25519 JWK")
    return Ed25519PublicKey.from_public_bytes(b64u_decode(jwk["x"]))


def verify_bytes(jwks: Iterable[dict], kid: str, data: bytes, sig: str) -> bool:
    for jwk in jwks:
        if jwk.get("kid") == kid:
            try:
                _public_key(jwk).verify(b64u_decode(sig), data)
                return True
            except (InvalidSignature, ValueError):
                return False
    return False


def verify_object(jwks: Iterable[dict], obj: dict[str, Any], field: str = "sig") -> bool:
    """Check a signed object (e.g. a receipt) against a provider's published keys."""
    sig = obj.get(field)
    kid = obj.get("kid")
    if not isinstance(sig, str) or not isinstance(kid, str):
        return False
    body = {k: v for k, v in obj.items() if k != field}
    return verify_bytes(jwks, kid, canonicalize(body), sig)
