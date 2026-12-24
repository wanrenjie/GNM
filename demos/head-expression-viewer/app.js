import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  extractWatermark,
  meshToObj,
  parseObjVertices,
} from "./watermark.js";

const MAGIC = "GNMHEAD1";
const MORPH_MS = 280;
const DECODER_SEQUENCE = ["surprise", "wink_left", "pucker", "squint"];
const DECODER_LABELS = {
  surprise: "惊讶",
  wink_left: "左眨眼",
  pucker: "嘟嘴",
  squint: "眯眼",
};

const canvas = document.querySelector("#viewport");
const statusEl = document.querySelector("#status");
const expressionList = document.querySelector("#expression-list");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const resetViewButton = document.querySelector("#reset-view");
const closeCutawayButton = document.querySelector("#close-cutaway");
const decoderSteps = document.querySelector("#decoder-steps");
const decoderStatus = document.querySelector("#decoder-status");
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
    embeddedText: null,
    extractedText: null,
    match: null,
    source: null,
    maxMove: 0,
  },
  cutaway: false,
  decoder: {
    unlocked: false,
    step: 0,
    failed: false,
    reason: null,
    sequence: DECODER_SEQUENCE.slice(),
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

function setDecoderStatus(text, state) {
  decoderStatus.textContent = text;
  decoderStatus.dataset.state = state;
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
  if (!manifest.watermarkBaked || !manifest.baseVertexCount) {
    throw new Error("网格不是生成时写入水印的头部");
  }
  if (manifest.baseVertexCount >= vertexCount) {
    throw new Error("生成网格缺少颅腔内载体");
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

function splitOpaqueTriangles(indices, baseVertexCount) {
  const shell = [];
  const carrier = [];
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    if (a < baseVertexCount && b < baseVertexCount && c < baseVertexCount) {
      shell.push(a, b, c);
    } else if (
      a >= baseVertexCount &&
      b >= baseVertexCount &&
      c >= baseVertexCount
    ) {
      carrier.push(
        a - baseVertexCount,
        b - baseVertexCount,
        c - baseVertexCount
      );
    } else {
      throw new Error("网格三角面跨越了外壳和颅内载体");
    }
  }
  return {
    shell: Uint32Array.from(shell),
    carrier: Uint32Array.from(carrier),
  };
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
    carriers.baseVertexCount !== manifest.baseVertexCount ||
    carriers.vertexCount !== manifest.vertexCount ||
    !carriers.watermarkBaked ||
    !Array.isArray(carriers.triangles)
  ) {
    throw new Error("水印载体不是生成时写入的颅腔内载体");
  }
  const binary = await fetch(`./assets/${manifest.binary}`).then((response) => {
    if (!response.ok) {
      throw new Error("无法读取头部网格");
    }
    return response.arrayBuffer();
  });
  const mesh = parseBinary(binary, manifest);
  const baseVertexCount = manifest.baseVertexCount;
  const split = splitOpaqueTriangles(mesh.opaqueIndices, baseVertexCount);
  const shellColors = mesh.colors.subarray(0, baseVertexCount * 3);
  const carrierColors = mesh.colors.subarray(baseVertexCount * 3);
  const combinedExpressions = mesh.expressions;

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

  const shellGeometry = makeGeometry(split.shell, shellColors);
  const carrierGeometry = makeGeometry(split.carrier, carrierColors);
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
  const bakedText = manifest.watermarkText;
  let lastObjText = null;
  let decoderStep = 0;
  let decoderUnlocked = false;
  const exportTriangles = new Uint32Array(
    mesh.opaqueIndices.length + mesh.corneaIndices.length
  );
  exportTriangles.set(mesh.opaqueIndices, 0);
  exportTriangles.set(mesh.corneaIndices, mesh.opaqueIndices.length);
  watermarkTextInput.value = bakedText;

  function reportExtraction(text, source) {
    const expected = watermarkTextInput.value.trim();
    const match = text === bakedText && text === expected;
    demoState.watermark.extractedText = text;
    demoState.watermark.match = match;
    demoState.watermark.source = source;
    if (match) {
      setWatermarkResult(`提取成功：${text}（与生成文字一致，来源：${source}）`, "ok");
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
  }

  function commitPositions() {
    writePositions(shellGeometry, current.subarray(0, baseVertexCount * 3));
    writePositions(carrierGeometry, current.subarray(baseVertexCount * 3));
    writePositions(corneaGeometry, current);
    demoState.vertexChecksum = checksum(current);
    demoState.expression = selected;
    demoState.vertexCount = manifest.vertexCount;
  }

  function renderDecoderProgress() {
    const items = decoderSteps.querySelectorAll("li");
    items.forEach((item, index) => {
      if (decoderUnlocked || index < decoderStep) {
        item.dataset.state = "done";
      } else if (!decoderUnlocked && index === decoderStep) {
        item.dataset.state = "next";
      } else {
        item.dataset.state = "idle";
      }
    });
    demoState.decoder.unlocked = decoderUnlocked;
    demoState.decoder.step = decoderStep;
  }

  function lockDecoder(reason) {
    decoderUnlocked = false;
    decoderStep = 0;
    demoState.decoder.failed = Boolean(reason);
    demoState.decoder.reason = reason || null;
    demoState.watermark.extractedText = null;
    demoState.watermark.match = null;
    demoState.watermark.source = null;
    closeCutawayButton.hidden = true;
    setCutaway(false);
    renderDecoderProgress();
    if (reason) {
      setDecoderStatus(reason, "bad");
      setWatermarkResult("头部保持闭合，颅内水印读不出来。", "bad");
    } else {
      setDecoderStatus("约定动作尚未完成，脑袋保持闭合，颅内内容读不出来。", "locked");
      setWatermarkResult("头部闭合，约定动作未完成，颅内水印读不出来。", "idle");
    }
  }

  function unlockDecoder() {
    decoderUnlocked = true;
    decoderStep = DECODER_SEQUENCE.length;
    demoState.decoder.failed = false;
    demoState.decoder.reason = null;
    closeCutawayButton.hidden = false;
    setCutaway(true);
    renderDecoderProgress();
    setDecoderStatus("约定动作已按顺序完成，脑袋已剖开。", "ok");
    try {
      extractFromPositions(current, "剖开后的颅内载体");
    } catch (error) {
      demoState.watermark.match = false;
      setWatermarkResult(`剖开后仍未能解出：${error.message || error}`, "bad");
    }
  }

  function recordDecoderAction(id) {
    if (decoderUnlocked) {
      return;
    }
    const intensity = Number(intensityInput.value);
    if (id !== "neutral" && intensity !== 100) {
      lockDecoder("动作强度不是 100%，脑袋保持闭合，颅内内容读不出来。请从「惊讶」重新开始。");
      return;
    }
    const expected = DECODER_SEQUENCE[decoderStep];
    if (id !== expected) {
      const expectedLabel = DECODER_LABELS[expected];
      const actualLabel = manifest.expressions.find((item) => item.id === id)?.label || id;
      lockDecoder(
        `动作不符：当前需要「${expectedLabel}」，实际是「${actualLabel}」。脑袋保持闭合，请从「惊讶」重新开始。`
      );
      return;
    }
    decoderStep += 1;
    demoState.decoder.failed = false;
    demoState.decoder.reason = null;
    renderDecoderProgress();
    if (decoderStep === DECODER_SEQUENCE.length) {
      unlockDecoder();
      return;
    }
    const nextLabel = DECODER_LABELS[DECODER_SEQUENCE[decoderStep]];
    setDecoderStatus(`已完成 ${decoderStep} / 4 步。下一步是「${nextLabel}」。脑袋仍保持闭合。`, "locked");
    setWatermarkResult("头部闭合，约定动作未完成，颅内水印读不出来。", "idle");
  }

  function setCutaway(open) {
    if (open && !decoderUnlocked) {
      return;
    }
    cutawayOpen = open;
    demoState.cutaway = open;
    closeCutawayButton.hidden = !open;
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
    recordDecoderAction(id);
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
    lockDecoder();
    controls.reset();
    controls.update();
  });
  closeCutawayButton.addEventListener("click", () => {
    lockDecoder();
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
      `${selected} generated watermark`
    );
    const blob = new Blob([lastObjText], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `gnm-head-${selected}.obj`;
    link.click();
    URL.revokeObjectURL(url);
    if (decoderUnlocked) {
      setWatermarkResult("已导出当前网格 OBJ，脑袋已剖开，可用「提取水印」读回。", "ok");
    } else {
      setWatermarkResult("已导出当前网格 OBJ。脑袋仍闭合，约定动作未完成，颅内水印读不出来。", "idle");
    }
    return lastObjText;
  }

  function extractFromPositions(positions, source) {
    if (!decoderUnlocked) {
      throw new Error("头部闭合，约定动作未完成，颅内水印读不出来");
    }
    const extracted = extractWatermark(positions, carriers.indices);
    return reportExtraction(extracted.text, source);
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

  demoState.exportObj = exportCurrentObj;
  demoState.extractWatermark = () => {
    if (lastObjText) {
      return extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ");
    }
    return extractFromPositions(current, "当前网格");
  };
  demoState.getLastObj = () => lastObjText;
  lockDecoder();
  commitPositions();
  demoState.watermark.embeddedText = bakedText;
  demoState.ready = true;
  setStatus("当前表情：中性", "ready");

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
