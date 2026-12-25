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

"""Encode and recover a watermark from GNM identity coefficients."""

from __future__ import annotations

import numpy as np

from watermark_codec import (
    DEFAULT_WATERMARK_TEXT,
    bits_to_bytes,
    bytes_to_bits,
    decode_payload,
    encode_payload,
    qim_extract,
)

IDENTITY_DELTA = 1.0
FIT_VERTEX_COUNT = 2000
FIT_SEED = 20261224


def payload_bits(text: str = DEFAULT_WATERMARK_TEXT) -> list[int]:
  return bytes_to_bits(encode_payload(text))


def identity_from_text(
    identity_dim: int,
    text: str = DEFAULT_WATERMARK_TEXT,
    delta: float = IDENTITY_DELTA,
) -> np.ndarray:
  """Writes payload bits into the leading identity coefficients with QIM."""
  bits = payload_bits(text)
  if len(bits) > identity_dim:
    raise ValueError("身份参数不足以容纳这段水印")
  identity = np.zeros((identity_dim,), dtype=np.float32)
  for index, bit in enumerate(bits):
    # Coefficients start at 0, so bit 0 stays 0 and bit 1 becomes delta / 2.
    identity[index] = np.float32(delta / 2 if bit else 0.0)
  return identity


def choose_fit_vertices(vertex_count: int, count: int = FIT_VERTEX_COUNT) -> np.ndarray:
  rng = np.random.default_rng(FIT_SEED)
  return np.sort(rng.choice(vertex_count, size=count, replace=False)).astype(np.int32)


def identity_projector(
    identity_basis: np.ndarray,
    fit_indices: np.ndarray,
) -> np.ndarray:
  """Returns the least-squares map from fitted vertex offsets to identity."""
  basis = np.asarray(identity_basis, dtype=np.float64)
  design = basis[:, fit_indices, :].reshape(basis.shape[0], -1).T
  return np.linalg.pinv(design)


def recover_identity(
    vertices: np.ndarray,
    template: np.ndarray,
    fit_indices: np.ndarray,
    projector: np.ndarray,
    expression_delta: np.ndarray | None = None,
) -> np.ndarray:
  sample = np.asarray(vertices, dtype=np.float64)[fit_indices]
  if expression_delta is not None:
    sample = sample - np.asarray(expression_delta, dtype=np.float64)[fit_indices]
  offset = (sample - np.asarray(template, dtype=np.float64)[fit_indices]).reshape(-1)
  return projector @ offset


def decode_identity(
    identity: np.ndarray,
    text_bits: int,
    delta: float = IDENTITY_DELTA,
) -> str:
  bits = [qim_extract(float(identity[index]), delta) for index in range(text_bits)]
  return decode_payload(bits_to_bytes(bits))
