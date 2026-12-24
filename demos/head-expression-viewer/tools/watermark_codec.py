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

"""Embed and extract the cranial mesh watermark during head generation."""

from __future__ import annotations

import numpy as np

MAGIC = bytes((0x47, 0x4E, 0x4D, 0x57))  # GNMW
VERSION = 1
DELTA = 4e-5
MAX_TEXT_BYTES = 48
DEFAULT_WATERMARK_TEXT = "GNM-WM-01"


def crc16(data: bytes) -> int:
  crc = 0xFFFF
  for byte in data:
    crc ^= byte << 8
    for _ in range(8):
      crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
  return crc


def encode_payload(text: str) -> bytes:
  encoded = text.encode("utf-8")
  if not encoded:
    raise ValueError("水印文字不能为空")
  if len(encoded) > MAX_TEXT_BYTES:
    raise ValueError(f"水印文字最多 {MAX_TEXT_BYTES} 字节")
  body = MAGIC + bytes((VERSION, len(encoded))) + encoded
  crc = crc16(body)
  return body + bytes(((crc >> 8) & 0xFF, crc & 0xFF))


def bytes_to_bits(payload: bytes) -> list[int]:
  bits: list[int] = []
  for byte in payload:
    for shift in range(7, -1, -1):
      bits.append((byte >> shift) & 1)
  return bits


def bits_to_bytes(bits: list[int]) -> bytes:
  out = bytearray()
  for index in range(0, len(bits) - 7, 8):
    value = 0
    for bit in bits[index:index + 8]:
      value = (value << 1) | bit
    out.append(value)
  return bytes(out)


def qim_embed(value: float, bit: int, delta: float = DELTA) -> float:
  shift = delta / 2 if bit else 0.0
  lattice = np.round((value - shift) / delta)
  return float(lattice * delta + shift)


def qim_extract(value: float, delta: float = DELTA) -> int:
  period = ((value % delta) + delta) % delta
  dist0 = min(period, delta - period)
  dist1 = abs(period - delta / 2)
  return 1 if dist1 < dist0 else 0


def decode_payload(payload: bytes) -> str:
  if len(payload) < 8:
    raise ValueError("未找到完整水印头")
  if payload[:4] != MAGIC:
    raise ValueError("未检测到网格水印")
  if payload[4] != VERSION:
    raise ValueError(f"不支持的水印版本 {payload[4]}")
  length = payload[5]
  end = 6 + length
  if len(payload) < end + 2:
    raise ValueError("水印数据被截断")
  body = payload[:end]
  expected = (payload[end] << 8) | payload[end + 1]
  if crc16(body) != expected:
    raise ValueError("水印校验失败")
  return body[6:end].decode("utf-8")


def embed_watermark(
    positions: np.ndarray,
    carrier_indices: np.ndarray,
    text: str,
) -> tuple[np.ndarray, float]:
  """Writes `text` into carrier Z coordinates and returns the new mesh."""
  bits = bytes_to_bits(encode_payload(text))
  if len(bits) > len(carrier_indices):
    raise ValueError("内侧载体顶点不足以容纳这段文字")
  next_positions = np.array(positions, dtype=np.float32, copy=True)
  max_move = 0.0
  for bit_index, bit in enumerate(bits):
    vertex = int(carrier_indices[bit_index])
    before = float(next_positions[vertex, 2])
    after = qim_embed(before, bit)
    next_positions[vertex, 2] = np.float32(after)
    max_move = max(max_move, abs(float(next_positions[vertex, 2]) - before))
  return next_positions, max_move


def extract_watermark(positions: np.ndarray, carrier_indices: np.ndarray) -> str:
  max_bits = min(len(carrier_indices), (6 + MAX_TEXT_BYTES + 2) * 8)
  bits = [
      qim_extract(float(positions[int(vertex), 2]))
      for vertex in carrier_indices[:max_bits]
  ]
  return decode_payload(bits_to_bytes(bits))
