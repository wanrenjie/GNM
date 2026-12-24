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

"""Export interior mouth-cavity vertex indices used as watermark carriers.

The browser demo hides the mark on `mouth_sock` vertices. Those vertices are
not part of `skin_exterior`, so the rendered outer head stays visually
unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gnm.shape import gnm_numpy
import numpy as np


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument(
      "--out",
      type=Path,
      default=Path(__file__).resolve().parents[1]
      / "assets"
      / "watermark_carriers.json",
  )
  args = parser.parse_args()

  gnm = gnm_numpy.GNM.from_custom_file(args.model)
  names = [str(name) for name in np.asarray(gnm.vertex_group_names)]
  groups = np.asarray(gnm.vertex_groups)
  mouth_sock = groups[names.index("mouth_sock")] > 0.5
  skin_exterior = groups[names.index("skin_exterior")] > 0.5
  if np.any(mouth_sock & skin_exterior):
    raise RuntimeError("mouth_sock unexpectedly overlaps skin_exterior.")
  indices = np.flatnonzero(mouth_sock).astype(int)
  payload = {
      "region": "mouth_sock",
      "description": (
          "Interior mouth cavity vertices. Not part of skin_exterior."
      ),
      "vertexCount": int(gnm.num_vertices),
      "carrierCount": int(indices.size),
      "indices": indices.tolist(),
  }
  args.out.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
  )
  print(f"wrote {args.out} ({indices.size} carriers)")


if __name__ == "__main__":
  main()
