import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { meshToObj, parseObjVertices } from "./watermark.js";
import { extractShapeWatermark, parseExtractor } from "./shape_extract.js";

const MAGIC = "GNMHEAD1";
const MORPH_MS = 280;

const canvas = document.querySelector("#viewport");
const statusEl = document.querySelector("#status");
const expressionList = document.querySelector("#expression-list");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const resetViewButton = document.querySelector("#reset-view");
const watermarkTextInput = document.querySelector("#watermark-text");
const exportButton = document.querySelector("#export-obj");
const extractButton = document.querySelector("#extract-watermark");
const objFileInput = document.querySelector("#obj-file");
const watermarkResult = document.querySelector("#watermark-result");

const demoState = {
  ready: false,
  expression: "neutral",
  intensity: 1,
  vertexChecksum: 0,
  vertexCount: 0,
  error: null,
  watermark: {
    kind: "identity_parameters",
    embeddedText: null,
    extractedText: null,
    match: null,
    source: null,
    failureReason: null,
  },
};
window.__gnmDemo = demoState;

function setStatus(text, state) {
  statusEl.textContent = text;
  statusEl.dataset.state = state;
}

function setWatermarkResult(text, state) {
  watermarkResult.textContent = text;
  watermarkResult.dataset.state = state;
}

function checksum(positions) {
  let hash = 2166136261;
  const step = Math.max(1, Math.floor(positions.length / 2048));
  for (let i = 0; i < positions.length; i += step) {
    hash ^= Math.round(positions[i] * 1e6);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function parseBinary(buffer, manifest) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 8));
  if (magic !== MAGIC) {
    throw new Error(`网格文件格式不正确: ${magic}`);
  }
  const vertexCount = view.getUint32(8, true);
  const opaqueTriangleCount = view.getUint32(12, true);
  const corneaTriangleCount = view.getUint32(16, true);
  const expressionCount = view.getUint32(20, true);
  if (vertexCount !== manifest.vertexCount) {
    throw new Error("清单与网格顶点数量不一致");
  }
  if (manifest.watermarkKind !== "identity_parameters") {
    throw new Error("当前演示需要身份参数水印网格");
  }
  if (expressionCount !== manifest.expressions.length) {
    throw new Error("清单与表情数量不一致");
  }

  let offset = 24;
  const opaqueIndexCount = opaqueTriangleCount * 3;
  const corneaIndexCount = corneaTriangleCount * 3;
  const opaqueIndices = new Uint32Array(buffer, offset, opaqueIndexCount);
  offset += opaqueIndexCount * 4;
  const corneaIndices = new Uint32Array(buffer, offset, corneaIndexCount);
  offset += corneaIndexCount * 4;
  const colorByteCount = vertexCount * 3;
  const colors = new Uint8Array(buffer, offset, colorByteCount);
  offset += colorByteCount;
  offset += (4 - (colorByteCount % 4)) % 4;

  const expressions = {};
  const floatCount = vertexCount * 3;
  for (const expression of manifest.expressions) {
    expressions[expression.id] = new Float32Array(buffer, offset, floatCount);
    offset += floatCount * 4;
  }
  return { vertexCount, opaqueIndices, corneaIndices, colors, expressions };
}

function makeGeometry(indices, colors) {
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.setAttribute(
    "color",
    new THREE.Uint8BufferAttribute(colors, 3, true)
  );
  geometry.setAttribute(
    "position",
    new THREE.BufferAttribute(new Float32Array(colors.length), 3)
  );
  return geometry;
}

function writePositions(geometry, positions) {
  geometry.getAttribute("position").array.set(positions);
  geometry.getAttribute("position").needsUpdate = true;
  geometry.computeVertexNormals();
}

function lerpPositions(out, from, to, t) {
  const u = 1 - t;
  for (let i = 0; i < out.length; i += 1) {
    out[i] = from[i] * u + to[i] * t;
  }
}

async function main() {
  const manifest = await fetch("./assets/manifest.json").then((response) => {
    if (!response.ok) {
      throw new Error("无法读取 manifest.json");
    }
    return response.json();
  });
  const binary = await fetch(`./assets/${manifest.binary}`).then((response) => {
    if (!response.ok) {
      throw new Error("无法读取头部网格");
    }
    return response.arrayBuffer();
  });
  const extractorBuffer = await fetch(`./assets/${manifest.extractor}`).then((response) => {
    if (!response.ok) {
      throw new Error("无法读取身份水印提取器");
    }
    return response.arrayBuffer();
  });
  const mesh = parseBinary(binary, manifest);
  const extractor = parseExtractor(extractorBuffer);
  if (extractor.expressionCount !== manifest.expressions.length) {
    throw new Error("提取器与表情数量不一致");
  }

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 10);
  const defaultCamera = new THREE.Vector3(...manifest.cameraPosition);
  const lookAt = new THREE.Vector3(...manifest.lookAt);
  camera.position.copy(defaultCamera);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.target.copy(lookAt);
  controls.minDistance = 0.22;
  controls.maxDistance = 1.4;
  controls.update();
  controls.saveState();

  scene.add(new THREE.HemisphereLight(0xf2f5ff, 0x3a2a24, 1.05));
  const key = new THREE.DirectionalLight(0xfff4ea, 1.35);
  key.position.set(0.35, 0.7, 0.8);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x9eb6ff, 0.35);
  fill.position.set(-0.6, 0.2, 0.3);
  scene.add(fill);

  const opaqueGeometry = makeGeometry(mesh.opaqueIndices, mesh.colors);
  const corneaGeometry = makeGeometry(mesh.corneaIndices, mesh.colors);
  const opaqueMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.02,
  });
  const corneaMaterial = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.12,
    roughness: 0.05,
    metalness: 0,
    transmission: 0.7,
    thickness: 0.01,
  });
  const head = new THREE.Mesh(opaqueGeometry, opaqueMaterial);
  const cornea = new THREE.Mesh(corneaGeometry, corneaMaterial);
  scene.add(head, cornea);

  const current = new Float32Array(mesh.expressions.neutral);
  const morphFrom = new Float32Array(current);
  const morphTo = new Float32Array(current);
  let morphStart = 0;
  let morphing = false;
  let selected = "neutral";
  let lastObjText = null;
  const bakedText = manifest.watermarkText;
  const exportTriangles = new Uint32Array(
    mesh.opaqueIndices.length + mesh.corneaIndices.length
  );
  exportTriangles.set(mesh.opaqueIndices, 0);
  exportTriangles.set(mesh.corneaIndices, mesh.opaqueIndices.length);
  watermarkTextInput.value = bakedText;

  function expressionIndex(id) {
    return manifest.expressions.findIndex((item) => item.id === id);
  }

  function reportExtraction(text, source, extra) {
    const expected = watermarkTextInput.value.trim();
    const match = text === bakedText && text === expected;
    demoState.watermark.extractedText = text;
    demoState.watermark.match = match;
    demoState.watermark.source = source;
    demoState.watermark.failureReason = match ? null : extra || "提取文字与生成文字不一致";
    if (match) {
      setWatermarkResult(
        `提取成功：${text}（身份参数水印，来源：${source}）`,
        "ok"
      );
    } else {
      setWatermarkResult(
        `提取到「${text}」，与生成文字「${expected || "空"}」不一致（来源：${source}）`,
        "bad"
      );
    }
    return match;
  }

  function reportFailure(error, source) {
    const reason = error.message || String(error);
    demoState.watermark.match = false;
    demoState.watermark.extractedText = null;
    demoState.watermark.source = source;
    demoState.watermark.failureReason = reason;
    setWatermarkResult(`提取失败：${reason}（来源：${source}）`, "bad");
  }

  function applyIntensityTarget() {
    const intensity = Number(intensityInput.value) / 100;
    demoState.intensity = intensity;
    intensityValue.textContent = `${intensityInput.value}%`;
    lerpPositions(
      morphTo,
      mesh.expressions.neutral,
      mesh.expressions[selected],
      selected === "neutral" ? 0 : intensity
    );
  }

  function commitPositions() {
    writePositions(opaqueGeometry, current);
    writePositions(corneaGeometry, current);
    demoState.vertexChecksum = checksum(current);
    demoState.expression = selected;
    demoState.vertexCount = mesh.vertexCount;
  }

  function startMorph() {
    morphFrom.set(current);
    applyIntensityTarget();
    morphStart = performance.now();
    morphing = true;
  }

  function setExpression(id) {
    selected = id;
    for (const button of expressionList.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.id === id));
    }
    intensityInput.disabled = id === "neutral";
    startMorph();
    setStatus(`当前表情：${manifest.expressions.find((item) => item.id === id).label}`, "ready");
  }

  for (const expression of manifest.expressions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "expression-btn";
    button.dataset.id = expression.id;
    button.textContent = expression.label;
    button.setAttribute("aria-pressed", String(expression.id === "neutral"));
    button.addEventListener("click", () => setExpression(expression.id));
    expressionList.append(button);
  }

  intensityInput.disabled = true;
  intensityInput.addEventListener("input", () => {
    startMorph();
  });
  resetViewButton.addEventListener("click", () => {
    controls.reset();
    controls.update();
  });

  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
  }

  function exportCurrentObj() {
    if (morphing) {
      throw new Error("请等待表情切换完成后再导出");
    }
    commitPositions();
    lastObjText = meshToObj(
      current,
      exportTriangles,
      `${selected} identity watermark`
    );
    const blob = new Blob([lastObjText], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `gnm-head-${selected}.obj`;
    link.click();
    URL.revokeObjectURL(url);
    setWatermarkResult("已导出当前网格 OBJ，可用「提取水印」从身份参数读回。", "ok");
    return lastObjText;
  }

  function extractFromPositions(positions, source, expressionId) {
    const index = expressionId == null ? null : expressionIndex(expressionId);
    const extracted = extractShapeWatermark(extractor, positions, index);
    const extra = extracted.recoveredAfterFallback
      ? "当前表情拟合失败，改用其他表情位移后才读出"
      : null;
    return reportExtraction(extracted.text, source, extra);
  }

  exportButton.addEventListener("click", () => {
    try {
      exportCurrentObj();
    } catch (error) {
      setWatermarkResult(error.message || String(error), "bad");
    }
  });
  extractButton.addEventListener("click", () => {
    try {
      if (lastObjText) {
        extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ", selected);
      } else {
        extractFromPositions(current, "当前生成网格", selected);
      }
    } catch (error) {
      reportFailure(error, lastObjText ? "导出的 OBJ" : "当前生成网格");
    }
  });
  objFileInput.addEventListener("change", async () => {
    const file = objFileInput.files && objFileInput.files[0];
    if (!file) {
      return;
    }
    try {
      const text = await file.text();
      lastObjText = text;
      extractFromPositions(parseObjVertices(text), file.name, null);
    } catch (error) {
      reportFailure(error, file.name);
    }
  });

  demoState.exportObj = exportCurrentObj;
  demoState.extractWatermark = () => {
    if (lastObjText) {
      return extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ", selected);
    }
    return extractFromPositions(current, "当前生成网格", selected);
  };
  demoState.getLastObj = () => lastObjText;

  writePositions(opaqueGeometry, current);
  writePositions(corneaGeometry, current);
  commitPositions();
  demoState.watermark.embeddedText = bakedText;
  demoState.ready = true;
  setStatus("当前表情：中性", "ready");
  try {
    extractFromPositions(current, "生成时写入身份参数的网格", "neutral");
  } catch (error) {
    reportFailure(error, "生成时写入身份参数的网格");
  }

  function tick(now) {
    if (morphing) {
      const t = Math.min(1, (now - morphStart) / MORPH_MS);
      const eased = t * t * (3 - 2 * t);
      lerpPositions(current, morphFrom, morphTo, eased);
      if (t >= 1) {
        morphing = false;
      }
      commitPositions();
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", resize);
  resize();
  requestAnimationFrame(tick);
}

main().catch((error) => {
  console.error(error);
  demoState.error = String(error);
  setStatus(`加载失败：${error.message || error}`, "error");
});
