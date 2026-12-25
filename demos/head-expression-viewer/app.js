import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  embedWatermark,
  extractWatermark,
  meshToObj,
  parseObjVertices,
} from "./watermark.js";

const MAGIC = "GNMHEAD1";
const MORPH_MS = 280;

const canvas = document.querySelector("#viewport");
const statusEl = document.querySelector("#status");
const expressionList = document.querySelector("#expression-list");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const resetViewButton = document.querySelector("#reset-view");
const cutawayButton = document.querySelector("#toggle-cutaway");
const watermarkTextInput = document.querySelector("#watermark-text");
const embedButton = document.querySelector("#embed-watermark");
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
    embeddedText: null,
    extractedText: null,
    match: null,
    source: null,
    maxMove: 0,
  },
  cutaway: false,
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
  const target = geometry.getAttribute("position").array;
  target.set(positions.length === target.length ? positions : positions.subarray(0, target.length));
  geometry.getAttribute("position").needsUpdate = true;
  geometry.computeVertexNormals();
}

function appendCarrierPositions(basePositions, carrierPositions) {
  const combined = new Float32Array(basePositions.length + carrierPositions.length);
  combined.set(basePositions, 0);
  combined.set(carrierPositions, basePositions.length);
  return combined;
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
  const carriers = await fetch("./assets/watermark_carriers.json").then((response) => {
    if (!response.ok) {
      throw new Error("无法读取水印载体顶点");
    }
    return response.json();
  });
  if (
    carriers.region !== "cranial_interior" ||
    carriers.baseVertexCount !== manifest.vertexCount ||
    !Array.isArray(carriers.positions) ||
    !Array.isArray(carriers.triangles)
  ) {
    throw new Error("水印载体不是颅腔内载体");
  }
  const binary = await fetch(`./assets/${manifest.binary}`).then((response) => {
    if (!response.ok) {
      throw new Error("无法读取头部网格");
    }
    return response.arrayBuffer();
  });
  const mesh = parseBinary(binary, manifest);
  const carrierPositions = Float32Array.from(carriers.positions);
  const carrierTriangles = Uint32Array.from(
    carriers.triangles,
    (index) => index + mesh.vertexCount
  );
  const carrierLocalTriangles = Uint32Array.from(carriers.triangles);
  const carrierColors = new Uint8Array(carrierPositions.length);
  for (let i = 0; i < carrierColors.length; i += 3) {
    carrierColors[i] = 28;
    carrierColors[i + 1] = 18;
    carrierColors[i + 2] = 18;
  }
  const opaqueIndices = new Uint32Array(
    mesh.opaqueIndices.length + carrierTriangles.length
  );
  opaqueIndices.set(mesh.opaqueIndices, 0);
  opaqueIndices.set(carrierTriangles, mesh.opaqueIndices.length);
  const combinedExpressions = {};
  for (const expression of manifest.expressions) {
    combinedExpressions[expression.id] = appendCarrierPositions(
      mesh.expressions[expression.id],
      carrierPositions
    );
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

  const shellGeometry = makeGeometry(mesh.opaqueIndices, mesh.colors);
  const carrierGeometry = makeGeometry(carrierLocalTriangles, carrierColors);
  const corneaGeometry = makeGeometry(mesh.corneaIndices, mesh.colors);
  const shellMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.02,
  });
  const carrierMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.04,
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
  const head = new THREE.Mesh(shellGeometry, shellMaterial);
  const carrier = new THREE.Mesh(carrierGeometry, carrierMaterial);
  const cornea = new THREE.Mesh(corneaGeometry, corneaMaterial);
  scene.add(head, carrier, cornea);

  const clipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0);
  const carrierCenter = new THREE.Vector3(...carriers.center);
  const cutawayCamera = new THREE.Vector3(0.34, 0.33, 0.22);
  let cutawayOpen = false;
  renderer.localClippingEnabled = true;

  const current = new Float32Array(combinedExpressions.neutral);
  const morphFrom = new Float32Array(current);
  const morphTo = new Float32Array(current);
  let morphStart = 0;
  let morphing = false;
  let selected = "neutral";
  let embeddedText = null;
  let lastObjText = null;
  const exportTriangles = new Uint32Array(
    opaqueIndices.length + mesh.corneaIndices.length
  );
  exportTriangles.set(opaqueIndices, 0);
  exportTriangles.set(mesh.corneaIndices, opaqueIndices.length);

  function applyEmbeddedWatermark() {
    if (!embeddedText) {
      return;
    }
    const embedded = embedWatermark(current, carriers.indices, embeddedText);
    current.set(embedded.positions);
    demoState.watermark.maxMove = embedded.maxMove;
  }

  function reportExtraction(text, source) {
    const expected = watermarkTextInput.value.trim();
    const match = Boolean(embeddedText) && text === embeddedText && text === expected;
    demoState.watermark.extractedText = text;
    demoState.watermark.match = match;
    demoState.watermark.source = source;
    if (match) {
      setWatermarkResult(`提取成功：${text}（与嵌入文字一致，来源：${source}）`, "ok");
    } else {
      setWatermarkResult(
        `提取到「${text}」，与当前输入「${expected || "空"}」不一致（来源：${source}）`,
        "bad"
      );
    }
    return match;
  }

  function applyIntensityTarget() {
    const intensity = Number(intensityInput.value) / 100;
    demoState.intensity = intensity;
    intensityValue.textContent = `${intensityInput.value}%`;
    lerpPositions(
      morphTo,
      combinedExpressions.neutral,
      combinedExpressions[selected],
      selected === "neutral" ? 0 : intensity
    );
    if (embeddedText) {
      const marked = embedWatermark(morphTo, carriers.indices, embeddedText);
      morphTo.set(marked.positions);
    }
  }

  function commitPositions() {
    writePositions(shellGeometry, current.subarray(0, mesh.vertexCount * 3));
    writePositions(carrierGeometry, current.subarray(mesh.vertexCount * 3));
    writePositions(corneaGeometry, current);
    demoState.vertexChecksum = checksum(current);
    demoState.expression = selected;
    demoState.vertexCount = carriers.vertexCount;
  }

  function setCutaway(open) {
    cutawayOpen = open;
    demoState.cutaway = open;
    cutawayButton.setAttribute("aria-pressed", String(open));
    cutawayButton.textContent = open ? "闭合外壳" : "剖开外壳";
    const planes = open ? [clipPlane] : [];
    shellMaterial.clippingPlanes = planes;
    corneaMaterial.clippingPlanes = planes;
    shellMaterial.side = open ? THREE.DoubleSide : THREE.FrontSide;
    shellMaterial.needsUpdate = true;
    corneaMaterial.needsUpdate = true;
    if (open) {
      carrierMaterial.vertexColors = false;
      carrierMaterial.color.set(0xe0a15a);
      camera.position.copy(cutawayCamera);
      controls.target.copy(carrierCenter);
    } else {
      carrierMaterial.vertexColors = true;
      carrierMaterial.color.set(0xffffff);
      camera.position.copy(defaultCamera);
      controls.target.copy(lookAt);
    }
    carrierMaterial.needsUpdate = true;
    controls.update();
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
    setCutaway(false);
    controls.reset();
    controls.update();
  });
  cutawayButton.addEventListener("click", () => {
    setCutaway(!cutawayOpen);
  });

  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
  }

  function embedCurrentText() {
    const text = watermarkTextInput.value.trim();
    const embedded = embedWatermark(current, carriers.indices, text);
    current.set(embedded.positions);
    embeddedText = text;
    demoState.watermark.embeddedText = text;
    demoState.watermark.maxMove = embedded.maxMove;
    demoState.watermark.extractedText = null;
    demoState.watermark.match = null;
    commitPositions();
    setWatermarkResult(
      `已写入颅腔内载体：${text}。最大位移 ${embedded.maxMove.toExponential(2)}，外观保持不变。`,
      "ok"
    );
    return embedded;
  }

  function exportCurrentObj() {
    if (morphing) {
      throw new Error("请等待表情切换完成后再导出");
    }
    applyEmbeddedWatermark();
    commitPositions();
    lastObjText = meshToObj(
      current,
      exportTriangles,
      `${selected}${embeddedText ? " watermarked" : ""}`
    );
    const blob = new Blob([lastObjText], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `gnm-head-${selected}.obj`;
    link.click();
    URL.revokeObjectURL(url);
    setWatermarkResult("已导出当前网格 OBJ，可用「提取水印」读回。", "ok");
    return lastObjText;
  }

  function extractFromPositions(positions, source) {
    const extracted = extractWatermark(positions, carriers.indices);
    return reportExtraction(extracted.text, source);
  }

  embedButton.addEventListener("click", () => {
    try {
      embedCurrentText();
    } catch (error) {
      setWatermarkResult(error.message || String(error), "bad");
    }
  });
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
        extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ");
      } else {
        extractFromPositions(current, "当前网格");
      }
    } catch (error) {
      demoState.watermark.match = false;
      setWatermarkResult(error.message || String(error), "bad");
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
      extractFromPositions(parseObjVertices(text), file.name);
    } catch (error) {
      demoState.watermark.match = false;
      setWatermarkResult(error.message || String(error), "bad");
    }
  });

  demoState.embedWatermark = embedCurrentText;
  demoState.exportObj = exportCurrentObj;
  demoState.extractWatermark = () => {
    if (lastObjText) {
      return extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ");
    }
    return extractFromPositions(current, "当前网格");
  };
  demoState.getLastObj = () => lastObjText;
  demoState.setCutaway = setCutaway;

  setCutaway(false);
  commitPositions();
  demoState.ready = true;
  setStatus("当前表情：中性", "ready");

  function tick(now) {
    if (morphing) {
      const t = Math.min(1, (now - morphStart) / MORPH_MS);
      const eased = t * t * (3 - 2 * t);
      lerpPositions(current, morphFrom, morphTo, eased);
      if (t >= 1) {
        applyEmbeddedWatermark();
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
