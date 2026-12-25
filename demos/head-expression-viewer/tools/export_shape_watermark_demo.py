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

"""Export identity-watermarked GNM Head meshes without replacing the demo mesh.

The head demo page uses the cranial decoder mesh. This script keeps the shape
watermark generator that main already merged: it writes the watermark into
identity coefficients and can emit a separate identity-watermarked mesh plus
the browser extractor. The default output directory is not the live demo
assets, so it does not overwrite the protected cranial mesh.

Example:
  python tools/export_shape_watermark_demo.py \\
      --model /path/to/gnm_head.npz \\
      --out-dir /tmp/gnm-shape-watermark
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(_TOOLS_DIR))

from gnm.shape import gnm_numpy
from gnm.shape import semantic_sampler
import numpy as np

from shape_watermark import (  # pylint: disable=g-import-not-at-top
    FIT_VERTEX_COUNT,
    IDENTITY_DELTA,
    choose_fit_vertices,
    decode_identity,
    identity_from_text,
    identity_projector,
    payload_bits,
    recover_identity,
)
from watermark_codec import DEFAULT_WATERMARK_TEXT  # pylint: disable=g-import-not-at-top

_MAGIC = b"GNMHEAD1"
_EXTRACTOR_MAGIC = b"SHPWEXT1"
_DEFAULT_EXPRESSIONS = (
    ("neutral", "中性", None),
    ("happy", "开心", semantic_sampler.Expression.HAPPY),
    ("surprise", "惊讶", semantic_sampler.Expression.SURPRISE),
    ("smile_wide", "大笑", semantic_sampler.Expression.SMILE_WIDE),
    ("disgust", "厌恶", semantic_sampler.Expression.DISGUST),
    ("wink_left", "左眨眼", semantic_sampler.Expression.WINK_LEFT),
    ("pucker", "嘟嘴", semantic_sampler.Expression.PUCKER),
    ("squint", "眯眼", semantic_sampler.Expression.SQUINT),
)

_SAMPLE_SEED = 20261224
_SAMPLE_COUNT = 24
_MAX_DELTA = 0.75


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--model",
      type=Path,
      default=None,
      help="Local gnm_head.npz. If omitted, download GNM Head v4 from the CDN.",
  )
  parser.add_argument(
      "--out-dir",
      type=Path,
      default=Path("/tmp/gnm-shape-watermark"),
      help="Directory that receives the identity-watermarked mesh and extractor.",
  )
  parser.add_argument(
      "--watermark-text",
      default=DEFAULT_WATERMARK_TEXT,
      help="Text written into GNM identity coefficients during generation.",
  )
  return parser.parse_args()


def _load_head(model_path: Path | None) -> gnm_numpy.GNM:
  if model_path is not None:
    return gnm_numpy.GNM.from_custom_file(model_path)
  return gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )


def _group_mask(gnm: gnm_numpy.GNM, name: str) -> np.ndarray:
  names = [str(item) for item in np.asarray(gnm.vertex_group_names)]
  groups = np.asarray(gnm.vertex_groups)
  return groups[names.index(name)] > 0.5


def _vertex_colors(gnm: gnm_numpy.GNM) -> np.ndarray:
  vertex_count = int(gnm.num_vertices)
  colors = np.tile(np.array([0.82, 0.62, 0.52], dtype=np.float32), (vertex_count, 1))

  def paint(name: str, rgb: tuple[float, float, float]) -> None:
    colors[_group_mask(gnm, name)] = rgb

  paint("mouth_sock", (0.38, 0.18, 0.18))
  paint("gums", (0.70, 0.36, 0.38))
  paint("teeth", (0.93, 0.91, 0.86))
  paint("tongue", (0.74, 0.36, 0.40))
  paint("scleras", (0.95, 0.95, 0.93))
  paint("irises", (0.28, 0.42, 0.55))
  paint("pupils", (0.05, 0.05, 0.06))
  return np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)


def _split_triangles(
    gnm: gnm_numpy.GNM,
) -> tuple[np.ndarray, np.ndarray]:
  triangles = np.asarray(gnm.triangles, dtype=np.uint32)
  cornea = _group_mask(gnm, "eye_exteriors")
  cornea_tri = np.all(cornea[triangles], axis=1)
  return triangles[~cornea_tri], triangles[cornea_tri]


def _sample_expression(
    sampler: semantic_sampler.ExpressionSampler,
    gnm: gnm_numpy.GNM,
    label: semantic_sampler.Expression,
    reference: np.ndarray,
    identity: np.ndarray,
) -> np.ndarray:
  """Picks a readable semantic sample on the watermarked identity."""
  one_hot = np.zeros((1, sampler._num_classes), dtype=np.float32)
  one_hot[0, int(label)] = 1.0
  rng = np.random.default_rng(_SAMPLE_SEED + int(label))
  best_coeffs = None
  best_delta = -1.0
  fallback_coeffs = None
  fallback_delta = float("inf")
  for _ in range(_SAMPLE_COUNT):
    latent = rng.normal(size=(1, sampler._latent_dim)).astype(np.float32)
    coeffs = sampler._decoder.predict([latent, one_hot])[0]
    vertices = np.asarray(gnm(identity=identity, expression=coeffs), dtype=np.float32)
    delta = float(np.linalg.norm(vertices - reference))
    if delta < fallback_delta:
      fallback_delta = delta
      fallback_coeffs = coeffs
    if delta <= _MAX_DELTA and delta > best_delta:
      best_delta = delta
      best_coeffs = coeffs
  chosen = best_coeffs if best_coeffs is not None else fallback_coeffs
  if chosen is None:
    raise RuntimeError(f"Failed to sample expression {label}.")
  return chosen


def _write_binary(
    path: Path,
    opaque_triangles: np.ndarray,
    cornea_triangles: np.ndarray,
    colors: np.ndarray,
    expression_vertices: list[np.ndarray],
) -> None:
  vertex_count = colors.shape[0]
  with path.open("wb") as handle:
    handle.write(_MAGIC)
    handle.write(
        struct.pack(
            "<IIII",
            vertex_count,
            int(opaque_triangles.shape[0]),
            int(cornea_triangles.shape[0]),
            len(expression_vertices),
        )
    )
    handle.write(np.ascontiguousarray(opaque_triangles, dtype=np.uint32).tobytes())
    handle.write(np.ascontiguousarray(cornea_triangles, dtype=np.uint32).tobytes())
    color_bytes = np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
    handle.write(color_bytes)
    padding = (4 - (len(color_bytes) % 4)) % 4
    handle.write(b"\x00" * padding)
    for vertices in expression_vertices:
      handle.write(
          np.ascontiguousarray(vertices, dtype=np.float32).tobytes()
      )


def _write_extractor(
    path: Path,
    fit_indices: np.ndarray,
    template: np.ndarray,
    projector: np.ndarray,
    expression_deltas: list[np.ndarray],
    text_bits: int,
) -> None:
  with path.open("wb") as handle:
    handle.write(_EXTRACTOR_MAGIC)
    handle.write(
        struct.pack(
            "<IIIfI",
            int(fit_indices.size),
            int(projector.shape[0]),
            len(expression_deltas),
            float(IDENTITY_DELTA),
            int(text_bits),
        )
    )
    handle.write(np.ascontiguousarray(fit_indices, dtype=np.uint32).tobytes())
    handle.write(
        np.ascontiguousarray(template[fit_indices], dtype=np.float32).tobytes()
    )
    handle.write(np.ascontiguousarray(projector, dtype=np.float32).tobytes())
    for delta in expression_deltas:
      handle.write(
          np.ascontiguousarray(delta[fit_indices], dtype=np.float32).tobytes()
      )


def main() -> None:
  args = _parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)

  gnm = _load_head(args.model)
  sampler = semantic_sampler.ExpressionSampler.from_local(
      semantic_sampler.gnm_specs.GNMMajorVersion.V3
  )
  opaque_triangles, cornea_triangles = _split_triangles(gnm)
  colors = _vertex_colors(gnm)
  template = np.asarray(gnm.template_vertex_positions, dtype=np.float32)
  identity = identity_from_text(int(gnm.identity_dim), args.watermark_text)
  watermarked_neutral = np.asarray(gnm(identity=identity), dtype=np.float32)
  displacement = np.linalg.norm(watermarked_neutral - template, axis=1)

  fit_indices = choose_fit_vertices(int(gnm.num_vertices), FIT_VERTEX_COUNT)
  projector = identity_projector(np.asarray(gnm.vertex_identity_basis), fit_indices)
  text_bits = len(payload_bits(args.watermark_text))

  expressions = []
  vertices_per_expression: list[np.ndarray] = []
  expression_deltas: list[np.ndarray] = []
  zero_identity = np.zeros((gnm.identity_dim,), dtype=np.float32)
  for key, label_zh, expression in _DEFAULT_EXPRESSIONS:
    if expression is None:
      coeffs = np.zeros((gnm.expression_dim,), dtype=np.float32)
    else:
      coeffs = _sample_expression(
          sampler, gnm, expression, watermarked_neutral, identity
      )
    base_expr = np.asarray(
        gnm(identity=zero_identity, expression=coeffs), dtype=np.float32
    )
    vertices = np.asarray(
        gnm(identity=identity, expression=coeffs), dtype=np.float32
    )
    recovered_identity = recover_identity(
        vertices,
        template,
        fit_indices,
        projector,
        expression_delta=base_expr - template,
    )
    recovered = decode_identity(recovered_identity, text_bits)
    if recovered != args.watermark_text:
      raise RuntimeError(f"{key} mesh did not keep the identity watermark.")
    delta = float(np.linalg.norm(vertices - watermarked_neutral))
    expressions.append({
        "id": key,
        "label": label_zh,
        "deltaFromNeutral": round(delta, 6),
    })
    vertices_per_expression.append(vertices)
    expression_deltas.append(base_expr - template)
    print(f"{key:12s} delta={delta:.4f} watermark={recovered}")

  binary_path = args.out_dir / "gnm_head_demo.bin"
  _write_binary(
      binary_path,
      opaque_triangles,
      cornea_triangles,
      colors,
      vertices_per_expression,
  )
  extractor_path = args.out_dir / "shape_watermark_extractor.bin"
  _write_extractor(
      extractor_path,
      fit_indices,
      template,
      projector,
      expression_deltas,
      text_bits,
  )

  marked = [
      {
          "index": int(index),
          "name": str(np.asarray(gnm.identity_names)[index]),
          "value": float(identity[index]),
      }
      for index in range(text_bits)
      if identity[index] != 0
  ]
  bbox_min = watermarked_neutral.min(axis=0)
  bbox_max = watermarked_neutral.max(axis=0)
  manifest = {
      "model": "GNM Head",
      "version": "4.0",
      "variant": "head",
      "vertexCount": int(gnm.num_vertices),
      "opaqueTriangleCount": int(opaque_triangles.shape[0]),
      "corneaTriangleCount": int(cornea_triangles.shape[0]),
      "identity": "watermarked GNM identity coefficients",
      "expressionSource": (
          "semantic_sampler.ExpressionSampler samples with a fixed seed; "
          "the strongest mesh under a delta cap is kept for each label"
      ),
      "watermarkKind": "identity_parameters",
      "watermarkText": args.watermark_text,
      "watermarkIdentityDelta": IDENTITY_DELTA,
      "watermarkIdentityCount": text_bits,
      "watermarkMaxDisplacement": float(displacement.max()),
      "watermarkMeanDisplacement": float(displacement.mean()),
      "watermarkedIdentity": [float(x) for x in identity],
      "watermarkedIdentityNonzero": marked,
      "extractor": extractor_path.name,
      "binary": binary_path.name,
      "bboxMin": [float(x) for x in bbox_min],
      "bboxMax": [float(x) for x in bbox_max],
      "lookAt": [0.0, 0.27, 0.07],
      "cameraPosition": [0.0, 0.27, 0.58],
      "expressions": expressions,
  }
  manifest_path = args.out_dir / "manifest.json"
  manifest_path.write_text(
      json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
  )
  sidecar = {
      "kind": "identity_parameters",
      "text": args.watermark_text,
      "identityDelta": IDENTITY_DELTA,
      "parameterNames": [item["name"] for item in marked],
      "maxDisplacement": float(displacement.max()),
      "meanDisplacement": float(displacement.mean()),
  }
  sidecar_path = args.out_dir / "shape_watermark.json"
  sidecar_path.write_text(
      json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
  )
  print(
      f"identity watermark max_disp={displacement.max():.5f} "
      f"mean_disp={displacement.mean():.5f}"
  )
  print(f"wrote {binary_path} ({binary_path.stat().st_size} bytes)")
  print(f"wrote {extractor_path} ({extractor_path.stat().st_size} bytes)")
  print(f"wrote {manifest_path}")
  print(f"wrote {sidecar_path}")


if __name__ == "__main__":
  main()
