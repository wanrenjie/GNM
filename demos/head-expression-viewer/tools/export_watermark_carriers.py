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

"""Export a cranial interior carrier already marked during generation.

GNM Head is a surface mesh: it has outer skin, eyes, teeth and a mouth cavity,
but no closed inner skull volume. This script builds a small sphere inside the
cranial cavity, embeds the watermark into that sphere, and writes the marked
carrier so the generated head already contains the watermark.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gnm.shape import gnm_numpy
import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(_TOOLS_DIR))

from watermark_codec import DEFAULT_WATERMARK_TEXT, embed_watermark, extract_watermark

_CENTER = np.array([0.0, 0.328, 0.012], dtype=np.float64)
_RADIUS = 0.012
_SLICES = 32
_STACKS = 18
_MAX_PAYLOAD_BITS = (6 + 48 + 2) * 8


def _group_mask(gnm: gnm_numpy.GNM, name: str) -> np.ndarray:
  names = [str(item) for item in np.asarray(gnm.vertex_group_names)]
  groups = np.asarray(gnm.vertex_groups)
  return groups[names.index(name)] > 0.5


def _mesh_is_hollow(gnm: gnm_numpy.GNM) -> bool:
  """Returns True only if the head has a closed inner volume.

  A hollow solid would be a watertight two-shell mesh. GNM Head has boundary
  edges at the neck, gums and eye interiors, and no inner skull component.
  """
  triangles = np.asarray(gnm.triangles, dtype=np.int64)
  edges: dict[tuple[int, int], int] = {}
  for a, b, c in triangles:
    for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
      key = (u, v) if u < v else (v, u)
      edges[key] = edges.get(key, 0) + 1
  boundary = sum(1 for count in edges.values() if count == 1)
  return boundary == 0


def _outer_triangles(gnm: gnm_numpy.GNM) -> np.ndarray:
  triangles = np.asarray(gnm.triangles, dtype=np.int64)
  skin = _group_mask(gnm, "skin_exterior")
  return triangles[np.all(skin[triangles], axis=1)]


def _ray_hit_count(
    vertices: np.ndarray,
    triangles: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
) -> int:
  v0 = vertices[triangles[:, 0]]
  v1 = vertices[triangles[:, 1]]
  v2 = vertices[triangles[:, 2]]
  edge1 = v1 - v0
  edge2 = v2 - v0
  pvec = np.cross(direction, edge2)
  det = np.einsum("ij,ij->i", edge1, pvec)
  valid = np.abs(det) > 1e-12
  inv = np.zeros_like(det)
  inv[valid] = 1.0 / det[valid]
  tvec = origin - v0
  u = np.einsum("ij,ij->i", tvec, pvec) * inv
  qvec = np.cross(tvec, edge1)
  v = np.einsum("j,ij->i", direction, qvec) * inv
  t = np.einsum("ij,ij->i", edge2, qvec) * inv
  hit = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.0 + 1e-8) & (t > 1e-7)
  return int(np.count_nonzero(hit))


def _inside_outer_shell(vertices: np.ndarray, triangles: np.ndarray, point: np.ndarray) -> bool:
  return _ray_hit_count(vertices, triangles, point, np.array([1.0, 0.0, 0.0])) % 2 == 1


def _uv_sphere(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
  vertices = [center + np.array([0.0, radius, 0.0])]
  for stack in range(1, _STACKS):
    phi = np.pi * stack / _STACKS
    for slice_index in range(_SLICES):
      theta = 2.0 * np.pi * slice_index / _SLICES
      vertices.append(
          center
          + radius
          * np.array([
              np.sin(phi) * np.cos(theta),
              np.cos(phi),
              np.sin(phi) * np.sin(theta),
          ])
      )
  vertices.append(center + np.array([0.0, -radius, 0.0]))
  positions = np.asarray(vertices, dtype=np.float64)

  triangles: list[list[int]] = []
  for slice_index in range(_SLICES):
    nxt = (slice_index + 1) % _SLICES
    triangles.append([0, 1 + slice_index, 1 + nxt])
  for stack in range(_STACKS - 2):
    row = 1 + stack * _SLICES
    next_row = row + _SLICES
    for slice_index in range(_SLICES):
      nxt = (slice_index + 1) % _SLICES
      a = row + slice_index
      b = row + nxt
      c = next_row + slice_index
      d = next_row + nxt
      triangles.append([a, c, b])
      triangles.append([b, c, d])
  bottom = len(positions) - 1
  last_row = 1 + (_STACKS - 2) * _SLICES
  for slice_index in range(_SLICES):
    nxt = (slice_index + 1) % _SLICES
    triangles.append([bottom, last_row + nxt, last_row + slice_index])
  return positions, np.asarray(triangles, dtype=np.int32)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument(
      "--watermark-text",
      default=DEFAULT_WATERMARK_TEXT,
      help="Text baked into the cranial carrier while the head is generated.",
  )
  parser.add_argument(
      "--out",
      type=Path,
      default=Path(__file__).resolve().parents[1]
      / "assets"
      / "watermark_carriers.json",
  )
  args = parser.parse_args()

  gnm = gnm_numpy.GNM.from_custom_file(args.model)
  vertices = np.asarray(gnm.template_vertex_positions, dtype=np.float64)
  outer = _outer_triangles(gnm)
  skin = _group_mask(gnm, "skin_exterior")
  hollow = _mesh_is_hollow(gnm)
  if hollow:
    raise RuntimeError("Unexpected closed mesh; expected a surface head.")

  carrier_positions, local_triangles = _uv_sphere(_CENTER, _RADIUS)
  if len(carrier_positions) < _MAX_PAYLOAD_BITS:
    raise RuntimeError("Interior carrier does not have enough vertices.")
  if not all(_inside_outer_shell(vertices, outer, point) for point in carrier_positions):
    raise RuntimeError("Interior carrier left the cranial cavity.")
  clearance = min(
      float(np.linalg.norm(vertices[skin] - point, axis=1).min())
      for point in carrier_positions
  )
  if clearance < 0.04:
    raise RuntimeError(f"Interior carrier is too close to the outer skin: {clearance}")

  base_count = int(gnm.num_vertices)
  indices = np.arange(base_count, base_count + len(carrier_positions))
  combined = np.zeros((base_count + len(carrier_positions), 3), dtype=np.float32)
  combined[base_count:] = carrier_positions.astype(np.float32)
  marked, max_move = embed_watermark(combined, indices, args.watermark_text)
  recovered = extract_watermark(marked, indices)
  if recovered != args.watermark_text:
    raise RuntimeError("Generated cranial carrier did not keep the watermark.")
  marked_carrier = marked[base_count:]
  payload = {
      "region": "cranial_interior",
      "description": (
          "Interior sphere generated with the head. The watermark is written "
          "into this carrier during export, not after the page loads."
      ),
      "originalMeshHollow": False,
      "watermarkBaked": True,
      "watermarkText": args.watermark_text,
      "watermarkMaxMove": max_move,
      "baseVertexCount": base_count,
      "vertexCount": base_count + len(marked_carrier),
      "carrierCount": int(len(marked_carrier)),
      "center": [float(x) for x in _CENTER],
      "radius": _RADIUS,
      "clearance": clearance,
      "indices": indices.astype(int).tolist(),
      "positions": [float(x) for x in marked_carrier.reshape(-1)],
      "triangles": [int(x) for x in local_triangles.reshape(-1)],
  }
  args.out.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
  )
  print(
      f"wrote {args.out} ({len(marked_carrier)} carriers, "
      f"watermark={args.watermark_text!r}, max_move={max_move:.3e}, "
      f"clearance {clearance:.4f}, hollow={hollow})"
  )


if __name__ == "__main__":
  main()
