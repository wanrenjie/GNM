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

"""Serve the head demo and check the agreed action sequence on the server.

The page never receives the expected sequence. The sealed cranial payload is
not served as a static file. It is returned only after the server accepts the
full action sequence.
"""

from __future__ import annotations

import json
import secrets
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

_ROOT = Path(__file__).resolve().parents[1]
_SEALED = _ROOT / "sealed" / "cranial_payload.json"
_EXPECTED = ("surprise", "wink_left", "pucker", "squint")
_SESSIONS: dict[str, int] = {}
_BLOCKED_PREFIXES = ("/sealed/", "/tools/", "/assets/watermark_carriers.json")


def _payload() -> dict:
  return json.loads(_SEALED.read_text(encoding="utf-8"))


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
    path = urlparse(self.path).path
    if path.startswith(_BLOCKED_PREFIXES) or path in _BLOCKED_PREFIXES:
      self.send_error(404, "Not found")
      return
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
      _SESSIONS[session_id] = 0
      self._send_json({"ok": True, "complete": False}, session_id=session_id)
      return
    if path != "/api/decoder/action":
      self._send_json({"ok": False}, 404, session_id=session_id)
      return

    action = str(body.get("action", ""))
    intensity = int(body.get("intensity", 0))
    step = _SESSIONS.get(session_id, 0)
    if intensity != 100 or action != _EXPECTED[step]:
      _SESSIONS[session_id] = 0
      self._send_json({"ok": False, "complete": False}, session_id=session_id)
      return

    step += 1
    if step < len(_EXPECTED):
      _SESSIONS[session_id] = step
      self._send_json({"ok": True, "complete": False}, session_id=session_id)
      return

    _SESSIONS[session_id] = 0
    payload = _payload()
    self._send_json(
        {
            "ok": True,
            "complete": True,
            "text": payload["watermarkText"],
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
