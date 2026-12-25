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

"""Pack a public head mesh with a cranial protection shell.

The public binary keeps the GNM head and adds a closed shell around the
cranial carrier. The watermarked carrier itself is written to a sealed
payload that the page does not load. The decoder server releases that
payload only after the agreed action sequence succeeds.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(_TOOLS_DIR))

from export_watermark_carriers import (  # pylint: disable=g-import-not-at-top
    _CENTER,
    _inside_outer_shell,
    _outer_triangles,
    _uv_sphere,
)
from gnm.shape import gnm_numpy
from watermark_codec import extract_watermark

_MAGIC = b"GNMHEAD1"
_SHELL_RADIUS = 0.022
_SHELL_COLOR = np.array([46, 58, 74], dtype=np.uint8)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--model",
      type=Path,
      default=Path("/tmp/gnm-models/gnm_head.npz"),
      help="Local gnm_head.npz used to confirm the shell stays inside the skin.",
  )
  parser.add_argument(
      "--assets",
      type=Path,
      default=Path(__file__).resolve().parents[1] / "assets",
  )
  parser.add_argument(
      "--sealed",
      type=Path,
      default=Path(__file__).resolve().parents[1] / "sealed",
  )
  return parser.parse_args()


def _read_binary(path: Path, manifest: dict) -> dict:
  data = path.read_bytes()
  if data[:8] != _MAGIC:
    raise RuntimeError("网格文件格式不正确")
  vertex_count, opaque_count, cornea_count, expression_count = struct.unpack_from(
      "<IIII", data, 8
  )
  if vertex_count != manifest["vertexCount"]:
    raise RuntimeError("清单与网格顶点数量不一致")
  offset = 24
  opaque = np.frombuffer(
      data, dtype=np.uint32, count=opaque_count * 3, offset=offset
  ).reshape(-1, 3)
  offset += opaque_count * 3 * 4
  cornea = np.frombuffer(
      data, dtype=np.uint32, count=cornea_count * 3, offset=offset
  ).reshape(-1, 3)
  offset += cornea_count * 3 * 4
  colors = np.frombuffer(
      data, dtype=np.uint8, count=vertex_count * 3, offset=offset
  ).reshape(vertex_count, 3)
  offset += vertex_count * 3
  offset += (4 - ((vertex_count * 3) % 4)) % 4
  expressions = []
  float_count = vertex_count * 3
  for _ in range(expression_count):
    expressions.append(
        np.frombuffer(
            data, dtype=np.float32, count=float_count, offset=offset
        ).reshape(vertex_count, 3).copy()
    )
    offset += float_count * 4
  return {
      "opaque": opaque.copy(),
      "cornea": cornea.copy(),
      "colors": colors.copy(),
      "expressions": expressions,
  }


def _write_binary(
    path: Path,
    opaque: np.ndarray,
    cornea: np.ndarray,
    colors: np.ndarray,
    expressions: list[np.ndarray],
) -> None:
  vertex_count = colors.shape[0]
  with path.open("wb") as handle:
    handle.write(_MAGIC)
    handle.write(
        struct.pack(
            "<IIII",
            vertex_count,
            int(opaque.shape[0]),
            int(cornea.shape[0]),
            len(expressions),
        )
    )
    handle.write(np.ascontiguousarray(opaque, dtype=np.uint32).tobytes())
    handle.write(np.ascontiguousarray(cornea, dtype=np.uint32).tobytes())
    color_bytes = np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
    handle.write(color_bytes)
    padding = (4 - (len(color_bytes) % 4)) % 4
    handle.write(b"\x00" * padding)
    for vertices in expressions:
      handle.write(np.ascontiguousarray(vertices, dtype=np.float32).tobytes())


def main() -> None:
  args = _parse_args()
  manifest = json.loads((args.assets / "manifest.json").read_text(encoding="utf-8"))
  carriers = json.loads(
      (args.assets / "watermark_carriers.json").read_text(encoding="utf-8")
  )
  mesh = _read_binary(args.assets / manifest["binary"], manifest)
  base_count = int(manifest["baseVertexCount"])
  carrier_positions = np.asarray(carriers["positions"], dtype=np.float32).reshape(-1, 3)
  carrier_triangles = np.asarray(carriers["triangles"], dtype=np.uint32).reshape(-1, 3)
  carrier_indices = np.arange(len(carrier_positions))
  recovered = extract_watermark(
      np.concatenate(
          [np.zeros((base_count, 3), dtype=np.float32), carrier_positions], axis=0
      ),
      carrier_indices + base_count,
  )
  if recovered != carriers["watermarkText"]:
    raise RuntimeError("密封载体没有保住水印")

  gnm = gnm_numpy.GNM.from_custom_file(args.model)
  template = np.asarray(gnm.template_vertex_positions, dtype=np.float64)
  outer = _outer_triangles(gnm)
  shell_positions, shell_triangles = _uv_sphere(_CENTER, _SHELL_RADIUS)
  if not all(_inside_outer_shell(template, outer, point) for point in shell_positions):
    raise RuntimeError("保护壳离开了颅腔")

  skin_triangles = mesh["opaque"][np.all(mesh["opaque"] < base_count, axis=1)]
  shell_triangles = np.asarray(shell_triangles, dtype=np.uint32) + base_count
  public_opaque = np.concatenate([skin_triangles, shell_triangles], axis=0)
  public_colors = np.concatenate(
      [
          mesh["colors"][:base_count],
          np.tile(_SHELL_COLOR, (shell_positions.shape[0], 1)),
      ],
      axis=0,
  )
  public_expressions = []
  for vertices in mesh["expressions"]:
    public_expressions.append(
        np.concatenate(
            [vertices[:base_count], shell_positions.astype(np.float32)], axis=0
        )
    )

  args.sealed.mkdir(parents=True, exist_ok=True)
  _write_binary(
      args.assets / "gnm_head_demo.bin",
      public_opaque,
      mesh["cornea"],
      public_colors,
      public_expressions,
  )
  sealed = {
      "region": "cranial_interior",
      "watermarkText": carriers["watermarkText"],
      "baseVertexCount": base_count,
      "shellVertexCount": int(shell_positions.shape[0]),
      "carrierCount": int(carrier_positions.shape[0]),
      "center": carriers["center"],
      "carrierRadius": carriers["radius"],
      "shellRadius": _SHELL_RADIUS,
      "indices": list(
          range(
              base_count + int(shell_positions.shape[0]),
              base_count + int(shell_positions.shape[0]) + int(carrier_positions.shape[0]),
          )
      ),
      "positions": [float(x) for x in carrier_positions.reshape(-1)],
      "triangles": [int(x) for x in carrier_triangles.reshape(-1)],
      "colors": [28, 18, 18] * int(carrier_positions.shape[0]),
  }
  sealed_path = args.sealed / "cranial_payload.json"
  if sealed_path.exists():
    existing = json.loads(sealed_path.read_text(encoding="utf-8"))
    if "ciphertext" in existing:
      print(f"kept encrypted {sealed_path}")
    else:
      raise RuntimeError("拒绝把未加密的颅内载体写进 sealed/")
  else:
    raise RuntimeError("缺少已加密的 sealed/cranial_payload.json")

  manifest.update({
      "vertexCount": base_count + int(shell_positions.shape[0]),
      "opaqueTriangleCount": int(public_opaque.shape[0]),
      "shellVertexCount": int(shell_positions.shape[0]),
      "shellRadius": _SHELL_RADIUS,
      "shellCenter": [float(x) for x in _CENTER],
      "protectionShell": True,
      "carrierInPublicMesh": False,
  })
  manifest.pop("watermarkText", None)
  (args.assets / "manifest.json").write_text(
      json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
  )
  public_sidecar = args.assets / "watermark_carriers.json"
  if public_sidecar.exists():
    public_sidecar.unlink()
  print(
      f"public vertices={manifest['vertexCount']} "
      f"shell={manifest['shellVertexCount']} "
      f"sealed carrier={sealed['carrierCount']}"
  )
  print(f"wrote {args.assets / 'gnm_head_demo.bin'}")
  print(f"wrote {sealed_path}")


if __name__ == "__main__":
  main()
