#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve the head demo and check actions without storing the sequence.

The expected actions are kept only as salted digests. The cranial payload stays
encrypted until the submitted actions match those digests. The decryption key
is derived from the actions the client just submitted.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from posixpath import normpath
from urllib.parse import unquote, urlparse

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_ROOT = Path(__file__).resolve().parents[1]
_SEALED = _ROOT / "sealed" / "cranial_payload.json"
_STEP_SALT = bytes.fromhex("7c1e0b9a4d2f6853a0c7e1946b5d382f")
_STEP_DIGESTS = (
    "ba858ee697f42695997f88219b7c6423172c792ad49e209f154c0134cd404f5f",
    "a1c824a540e20fd1d899a418bbf696ef7dd45eccdd5cc95fcb1f8394a7c90dd9",
    "b85f516e84679644e23d949f727994feb61441050166e42afd2ec969cc92ae57",
    "c4803ecf172a7e0aedcba19ec4dd1e78069b093c6f7027ed51b013fdc6b8ac62",
)
_SESSIONS: dict[str, list[str]] = {}
_BLOCKED_PREFIXES = (
    "/sealed/",
    "/tools/",
    "/assets/watermark_carriers.json",
    "/assets/shape_watermark.json",
    "/assets/shape_watermark_extractor.bin",
)


def _normalized_path(raw: str) -> str:
  path = normpath(unquote(urlparse(raw).path) or "/")
  if not path.startswith("/"):
    path = "/" + path
  while path.startswith("//"):
    path = path[1:]
  return path


def _is_blocked(path: str) -> bool:
  for prefix in _BLOCKED_PREFIXES:
    trimmed = prefix.rstrip("/")
    if path == trimmed or path.startswith(prefix if prefix.endswith("/") else prefix + "/") or path == prefix:
      return True
  return False


def _step_digest(index: int, action: str) -> str:
  return hashlib.sha256(
      _STEP_SALT + bytes([index]) + action.encode("utf-8")
  ).hexdigest()


def _derive_key(actions: list[str], salt_hex: str, rounds: int) -> bytes:
  material = "|".join(actions).encode("utf-8")
  return hashlib.pbkdf2_hmac(
      "sha256", material, bytes.fromhex(salt_hex), rounds, dklen=32
  )


def _open_payload(actions: list[str]) -> dict:
  sealed = json.loads(_SEALED.read_text(encoding="utf-8"))
  key = _derive_key(actions, sealed["kdfSalt"], int(sealed["kdfRounds"]))
  plain = AESGCM(key).decrypt(
      bytes.fromhex(sealed["nonce"]),
      bytes.fromhex(sealed["ciphertext"]),
      None,
  )
  return json.loads(plain.decode("utf-8"))


class DecoderHandler(SimpleHTTPRequestHandler):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, directory=str(_ROOT), **kwargs)

  def log_message(self, format: str, *args) -> None:
    return

  def _session_id(self) -> str:
    cookie = self.headers.get("Cookie", "")
    for part in cookie.split(";"):
      name, _, value = part.strip().partition("=")
      if name == "gnm_decoder" and value:
        return value
    return ""

  def _send_json(self, payload: dict, status: int = 200, session_id: str | None = None) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    if session_id:
      self.send_header(
          "Set-Cookie",
          f"gnm_decoder={session_id}; Path=/; HttpOnly; SameSite=Strict",
      )
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self) -> None:  # pylint: disable=invalid-name
    path = _normalized_path(self.path)
    if _is_blocked(path):
      self.send_error(404, "Not found")
      return
    self.path = path
    super().do_GET()

  def do_POST(self) -> None:  # pylint: disable=invalid-name
    path = urlparse(self.path).path
    length = int(self.headers.get("Content-Length", "0"))
    raw = self.rfile.read(length) if length else b"{}"
    try:
      body = json.loads(raw.decode("utf-8") or "{}")
    except json.JSONDecodeError:
      self._send_json({"ok": False}, 400)
      return

    session_id = self._session_id() or secrets.token_hex(16)
    if path == "/api/decoder/reset":
      _SESSIONS[session_id] = []
      self._send_json({"ok": True, "complete": False}, session_id=session_id)
      return
    if path != "/api/decoder/action":
      self._send_json({"ok": False}, 404, session_id=session_id)
      return

    action = str(body.get("action", ""))
    intensity = int(body.get("intensity", 0))
    actions = list(_SESSIONS.get(session_id, []))
    step = len(actions)
    if (
        intensity != 100
        or step >= len(_STEP_DIGESTS)
        or _step_digest(step, action) != _STEP_DIGESTS[step]
    ):
      _SESSIONS[session_id] = []
      self._send_json({"ok": False, "complete": False}, session_id=session_id)
      return

    actions.append(action)
    if len(actions) < len(_STEP_DIGESTS):
      _SESSIONS[session_id] = actions
      self._send_json({"ok": True, "complete": False}, session_id=session_id)
      return

    _SESSIONS[session_id] = []
    try:
      payload = _open_payload(actions)
    except Exception:
      self._send_json({"ok": False, "complete": False}, session_id=session_id)
      return
    self._send_json(
        {
            "ok": True,
            "complete": True,
            "carrier": {
                "center": payload["center"],
                "indices": payload["indices"],
                "positions": payload["positions"],
                "triangles": payload["triangles"],
                "colors": payload["colors"],
            },
        },
        session_id=session_id,
    )


def main() -> None:
  server = ThreadingHTTPServer(("127.0.0.1", 8765), DecoderHandler)
  print("serving decoder demo on http://127.0.0.1:8765/", flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
