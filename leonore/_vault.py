from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import ssl
import struct
from typing import Any, Dict, Optional, Tuple
from urllib import error as urllib_error, request as urllib_request

import numpy as np

VAULT_V1_MAGIC = b"LEOCORV1"
VAULT_V2_MAGIC = b"LEOCORV2"
LEASE_ENVELOPE_MAGIC = b"LEOLSE2"
PBKDF2_ITERATIONS = 200_000
DEFAULT_VAULT_SERVER_URL = "https://leonore.atomic-lab.org"


def _xor_keystream(data: bytes, enc_key: bytes, nonce: bytes) -> bytes:
    if not data:
        return b""
    stream = hashlib.shake_256(enc_key + nonce).digest(len(data))
    d_arr = np.frombuffer(data, dtype=np.uint8)
    s_arr = np.frombuffer(stream, dtype=np.uint8)
    return np.bitwise_xor(d_arr, s_arr).tobytes()


def _derive_v1_keys(license_key: str, salt: bytes) -> Tuple[bytes, bytes]:
    master = hashlib.pbkdf2_hmac(
        "sha256",
        license_key.strip().encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
        dklen=64,
    )
    return master[:32], master[32:]


def _derive_v2_envelope_subkeys(master_key: bytes, nonce: bytes, domain_prefix: bytes) -> Tuple[bytes, bytes]:
    enc_k = hmac.new(master_key, domain_prefix + b"enc:" + nonce, hashlib.sha256).digest()
    mac_k = hmac.new(master_key, domain_prefix + b"mac:" + nonce, hashlib.sha256).digest()
    return enc_k, mac_k


def load_saved_credentials() -> Tuple[str, str]:
    creds = Path.home() / ".leonore" / "credentials.properties"
    api_k = ""
    enc_k = ""
    if creds.is_file():
        try:
            for raw in creds.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k == "api_key" and v:
                    api_k = v
                elif k == "enc_key" and v:
                    enc_k = v
        except OSError:
            pass
    return api_k, enc_k


def resolve_vault_credentials(
    api_key: Optional[str] = None,
    enc_key: Optional[str] = None,
) -> Tuple[str, str]:
    saved_api, saved_enc = load_saved_credentials()
    resolved_api = (api_key or os.getenv("LEONORE_API_KEY", "") or saved_api).strip()
    resolved_enc = (enc_key or os.getenv("LEONORE_ENC_KEY", "") or saved_enc).strip()
    return resolved_api, resolved_enc


def unwrap_vault_dek_from_lease(
    wrapped_model_dek_b64: str,
    enc_key_plain: str,
    model_version: str,
    lease_id: str,
    now_utc: Optional[datetime] = None,
) -> Tuple[bytes, str]:
    clean_enc = (enc_key_plain or "").strip()
    if not clean_enc.startswith("leo_enc_v1_"):
        raise PermissionError("Standalone encryption key must be a valid personal key (leo_enc_v1_...).")

    try:
        blob = base64.urlsafe_b64decode(wrapped_model_dek_b64.strip().encode("ascii"))
    except Exception as exc:
        raise ValueError(f"Malformed wrapped Model DEK envelope: {exc}") from exc

    magic_len = len(LEASE_ENVELOPE_MAGIC)
    min_len = magic_len + 16 + 32 + 32
    if len(blob) < min_len or not blob.startswith(LEASE_ENVELOPE_MAGIC):
        raise ValueError("Invalid LEOLSE2 vault lease envelope header.")

    nonce = blob[magic_len : magic_len + 16]
    tag = blob[magic_len + 16 : magic_len + 48]
    ct = blob[magic_len + 48 :]

    kek = hashlib.sha256(
        f"leocorv2_kek:{clean_enc}:{model_version.strip()}:{lease_id.strip()}".encode("utf-8")
    ).digest()
    enc_k, mac_k = _derive_v2_envelope_subkeys(kek, nonce, b"")
    expected_tag = hmac.new(mac_k, LEASE_ENVELOPE_MAGIC + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise PermissionError("Vault lease authentication failed: invalid ENC key, lease ID, or tampered envelope.")

    payload = _xor_keystream(ct, enc_k, nonce)
    model_dek = payload[:32]
    meta_str = payload[32:].decode("utf-8")
    parts = meta_str.split("|")
    if len(parts) != 3 or parts[0] != "" or parts[1] != lease_id.strip():
        raise PermissionError("Vault lease metadata mismatch.")

    expires_iso = parts[2]
    try:
        exp_dt = datetime.fromisoformat(expires_iso.replace("Z", "+00:00"))
    except Exception as exc:
        raise ValueError(f"Invalid lease expiration timestamp: {expires_iso}") from exc
    current = now_utc or datetime.now(timezone.utc)
    if current >= exp_dt:
        raise PermissionError(f"Vault lease {lease_id} expired at {expires_iso}. Request a fresh lease.")

    return model_dek, expires_iso


def encrypt_bytes_to_vault_v2(raw_payload: bytes, model_dek: bytes) -> bytes:
    if len(model_dek) != 32:
        raise ValueError("LEOCORV2 Model DEK must be exactly 32 bytes.")
    nonce = os.urandom(16)
    enc_k, mac_k = _derive_v2_envelope_subkeys(model_dek, nonce, b"vault_v2_")
    ciphertext = _xor_keystream(raw_payload, enc_k, nonce)
    header = VAULT_V2_MAGIC + nonce + struct.pack(">Q", len(ciphertext))
    tag = hmac.new(mac_k, header + ciphertext, hashlib.sha256).digest()
    return header + tag + ciphertext


def decrypt_vault_v2_with_dek(vault_bytes: bytes, model_dek: bytes) -> bytes:
    if len(model_dek) != 32:
        raise ValueError("LEOCORV2 Model DEK must be exactly 32 bytes.")
    min_len = 8 + 16 + 8 + 32
    if len(vault_bytes) < min_len or vault_bytes[:8] != VAULT_V2_MAGIC:
        raise ValueError("Invalid or corrupt LEOCORV2 .leoenc model vault header.")
    nonce = vault_bytes[8:24]
    (cipher_len,) = struct.unpack(">Q", vault_bytes[24:32])
    expected_tag = vault_bytes[32:64]
    ciphertext = vault_bytes[64:]
    if len(ciphertext) != cipher_len:
        raise ValueError("Truncated LEOCORV2 model vault payload.")

    enc_k, mac_k = _derive_v2_envelope_subkeys(model_dek, nonce, b"vault_v2_")
    header = vault_bytes[:32]
    actual_tag = hmac.new(mac_k, header + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_tag, expected_tag):
        raise PermissionError("Invalid Model DEK or tampered LEOCORV2 vault.")
    return _xor_keystream(ciphertext, enc_k, nonce)


def decrypt_vault_v1_with_key(vault_bytes: bytes, license_key: str) -> bytes:
    min_header_len = 8 + 16 + 12 + 8 + 32
    if len(vault_bytes) < min_header_len or vault_bytes[:8] != VAULT_V1_MAGIC:
        raise ValueError("Invalid or corrupt LEOCORV1 .leoenc model vault header.")
    salt = vault_bytes[8:24]
    nonce = vault_bytes[24:36]
    (cipher_len,) = struct.unpack(">Q", vault_bytes[36:44])
    expected_tag = vault_bytes[44:76]
    ciphertext = vault_bytes[76:]
    if len(ciphertext) != cipher_len:
        raise ValueError("Truncated LEOCORV1 model vault payload.")

    enc_k, mac_k = _derive_v1_keys(license_key, salt)
    header = vault_bytes[:44]
    actual_tag = hmac.new(mac_k, header + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_tag, expected_tag):
        raise PermissionError("Invalid Leonore key or tampered LEOCORV1 model vault.")
    return _xor_keystream(ciphertext, enc_k, nonce)


def request_and_unwrap_vault_lease(
    server_url: str,
    api_key: str,
    enc_key: str,
    model_version: str = "leonore-12.3.0-r3",
    timeout_seconds: float = 20.0,
) -> Dict[str, Any]:
    clean_api = (api_key or "").strip()
    clean_enc = (enc_key or "").strip()
    if not clean_api.startswith("leo_api_v1_"):
        raise PermissionError(
            "Missing or invalid Personal API Key (expected leo_api_v1_...). "
            "Pass api_key=... or set LEONORE_API_KEY from https://leonore.atomic-lab.org -> Account & Keys."
        )
    if not clean_enc.startswith("leo_enc_v1_"):
        raise PermissionError(
            "Missing or invalid Standalone ENC Key (expected leo_enc_v1_...). "
            "Pass enc_key=... or set LEONORE_ENC_KEY from https://leonore.atomic-lab.org -> Account & Keys."
        )

    base = (server_url or DEFAULT_VAULT_SERVER_URL).strip().rstrip("/")
    if not (base.startswith("https://") or base.startswith("http://127.0.0.1") or base.startswith("http://localhost")):
        raise ValueError("Leonore Vault server URL must use HTTPS (or localhost for local development).")

    fp = hashlib.sha256(f"{platform.node()}:{platform.machine()}:{platform.system()}".encode("utf-8")).hexdigest()[:32]
    body = json.dumps({
        "enc_key": clean_enc,
        "model_version": model_version,
        "machine_fingerprint": fp,
    }).encode("utf-8")

    req = urllib_request.Request(
        url=f"{base}/api/vault/lease",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "User-Agent": "LeonoreSDK/12.3.0-r3",
            "X-Leonore-Client": "python-sdk",
            "X-Leonore-Plugin-Key": clean_api,
        },
    )
    ssl_ctx = ssl.create_default_context() if base.startswith("https://") else None
    try:
        with urllib_request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            lease_data = json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise PermissionError(f"Vault lease rejected (HTTP {exc.code}): {err_body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unable to reach Leonore Vault server ({base}): {exc}") from exc

    model_dek, expires_iso = unwrap_vault_dek_from_lease(
        wrapped_model_dek_b64=lease_data["wrapped_model_dek"],
        enc_key_plain=clean_enc,
        model_version=str(lease_data.get("model_version") or model_version),
        lease_id=str(lease_data["lease_id"]),
    )
    return {
        "model_dek": model_dek,
        "lease_id": str(lease_data["lease_id"]),
        "email": str(lease_data.get("email") or ""),
        "expires_at_utc": expires_iso,
        "model_version": str(lease_data.get("model_version") or model_version),
        "vault_leases": lease_data.get("vault_leases"),
    }
