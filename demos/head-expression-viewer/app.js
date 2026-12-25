import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { createSophon, SOPHON_DECODE_THRESHOLD } from "./sophon.js";
import {
  extractWatermark,
  extractWatermarkDetails,
  meshToObj,
  parseObjVertices,
} from "./watermark.js";

const MAGIC = "GNMHEAD1";
const MORPH_MS = 280;
const CUTAWAY_MS = 1100;
const UNFOLD_MS = 1400;
const CLIP_START = 0.16;
const LOCKED_MESSAGE = "动作不符，脑袋保持闭合，颅内内容读不出来。";
const FOLDED_EXTRACT_MESSAGE = "智子尚未展开，请先展开智子";

const canvas = document.querySelector("#viewport");
const statusEl = document.querySelector("#status");
const expressionList = document.querySelector("#expression-list");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const resetViewButton = document.querySelector("#reset-view");
const closeCutawayButton = document.querySelector("#close-cutaway");
const decoderStatus = document.querySelector("#decoder-status");
const watermarkTextInput = document.querySelector("#watermark-text");
const exportButton = document.querySelector("#export-obj");
const extractButton = document.querySelector("#extract-watermark");
const objFileInput = document.querySelector("#obj-file");
const watermarkResult = document.querySelector("#watermark-result");
const sophonRow = document.querySelector("#sophon-row");
const unfoldButton = document.querySelector("#unfold-sophon");
const foldButton = document.querySelector("#fold-sophon");
const unfoldSlider = document.querySelector("#sophon-unfold");
const unfoldValue = document.querySelector("#sophon-unfold-value");
const sophonStatus = document.querySelector("#sophon-status");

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
  },
  cutaway: false,
  decoder: {
    unlocked: false,
    failed: false,
    reason: null,
  },
  protectionShell: true,
  sophon: {
    unfold: 0,
    unfolded: false,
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

function setSophonStatus(text, state) {
  sophonStatus.textContent = text;
  sophonStatus.dataset.state = state;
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
  if (!manifest.protectionShell || !manifest.baseVertexCount || !manifest.shellVertexCount) {
    throw new Error("网格缺少颅内保护层");
  }
  if (manifest.carrierInPublicMesh) {
    throw new Error("公开网格不应包含颅内载体");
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

function splitPublicTriangles(indices, baseVertexCount, shellEnd) {
  const skin = [];
  const shell = [];
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    if (a < baseVertexCount && b < baseVertexCount && c < baseVertexCount) {
      skin.push(a, b, c);
    } else if (
      a >= baseVertexCount &&
      b >= baseVertexCount &&
      c >= baseVertexCount &&
      a < shellEnd &&
      b < shellEnd &&
      c < shellEnd
    ) {
      shell.push(a - baseVertexCount, b - baseVertexCount, c - baseVertexCount);
    } else {
      throw new Error("公开网格三角面划分不正确");
    }
  }
  return {
    skin: Uint32Array.from(skin),
    shell: Uint32Array.from(shell),
  };
}

function lerpPositions(out, from, to, t) {
  const u = 1 - t;
  for (let i = 0; i < out.length; i += 1) {
    out[i] = from[i] * u + to[i] * t;
  }
}

function easeInOut(t) {
  return t * t * (3 - 2 * t);
}

async function postDecoder(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    body: JSON.stringify(body || {}),
  });
  if (!response.ok) {
    throw new Error("校验服务不可用");
  }
  return response.json();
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
  const mesh = parseBinary(binary, manifest);
  const baseVertexCount = manifest.baseVertexCount;
  const shellVertexCount = manifest.shellVertexCount;
  const shellEnd = baseVertexCount + shellVertexCount;
  const split = splitPublicTriangles(mesh.opaqueIndices, baseVertexCount, shellEnd);
  const skinColors = mesh.colors.subarray(0, baseVertexCount * 3);
  const shellColors = mesh.colors.subarray(baseVertexCount * 3);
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

  const skinGeometry = makeGeometry(split.skin, skinColors);
  const shellGeometry = makeGeometry(split.shell, shellColors);
  const corneaGeometry = makeGeometry(mesh.corneaIndices, mesh.colors);
  const skinMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.02,
  });
  const shellMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.4,
    metalness: 0.08,
    side: THREE.DoubleSide,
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
  const head = new THREE.Mesh(skinGeometry, skinMaterial);
  const protection = new THREE.Mesh(shellGeometry, shellMaterial);
  const cornea = new THREE.Mesh(corneaGeometry, corneaMaterial);
  scene.add(head, protection, cornea);

  const clipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), CLIP_START);
  const shellCenter = new THREE.Vector3(...manifest.shellCenter);
  const cutawayCamera = new THREE.Vector3(0.34, 0.33, 0.22);
  renderer.localClippingEnabled = true;

  const current = new Float32Array(combinedExpressions.neutral);
  const morphFrom = new Float32Array(current);
  const morphTo = new Float32Array(current);
  let morphStart = 0;
  let morphing = false;
  let selected = "neutral";
  let lastObjText = null;
  let lastExportIncludedCarrier = false;
  let decoderUnlocked = false;
  let carrierPositions = null;
  let carrierIndices = null;
  let carrierTriangles = null;
  let decodedDetails = null;
  let sophon = null;
  let cutawayProgress = 0;
  let cutawayFrom = 0;
  let cutawayTo = 0;
  let cutawayStart = 0;
  let cutawayAnimating = false;
  let unfoldFrom = 0;
  let unfoldTo = 0;
  let unfoldStart = 0;
  let unfoldAnimating = false;
  let lastUnfoldValue = 0;
  const closedExportTriangles = new Uint32Array(
    mesh.opaqueIndices.length + mesh.corneaIndices.length
  );
  closedExportTriangles.set(mesh.opaqueIndices, 0);
  closedExportTriangles.set(mesh.corneaIndices, mesh.opaqueIndices.length);

  function hidePlaintext() {
    watermarkTextInput.value = "";
    demoState.watermark.extractedText = null;
    demoState.watermark.match = null;
    demoState.watermark.source = null;
    decodedDetails = null;
    if (sophon) {
      sophon.setDecodedData(null);
    }
  }

  function showPlaintext(details) {
    watermarkTextInput.value = details.text;
    demoState.watermark.extractedText = details.text;
    demoState.watermark.match = true;
    demoState.watermark.source = "展开后的颅内载体";
  }

  function reportExtraction(text, source) {
    const expected = watermarkTextInput.value.trim();
    const match = Boolean(decodedDetails) && text === decodedDetails.text && (!expected || text === expected);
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
    writePositions(skinGeometry, current.subarray(0, baseVertexCount * 3));
    writePositions(shellGeometry, current.subarray(baseVertexCount * 3));
    writePositions(corneaGeometry, current);
    demoState.vertexChecksum = checksum(current);
    demoState.expression = selected;
    demoState.vertexCount = decoderUnlocked
      ? shellEnd + (carrierPositions ? carrierPositions.length / 3 : 0)
      : shellEnd;
  }

  function setSophonControlsEnabled(enabled) {
    sophonRow.hidden = !enabled;
    unfoldButton.disabled = !enabled;
    foldButton.disabled = !enabled;
    unfoldSlider.disabled = !enabled;
  }

  function syncUnfoldUi(value) {
    const percent = Math.round(value * 100);
    unfoldSlider.value = String(percent);
    unfoldValue.textContent = `${percent}%`;
    demoState.sophon.unfold = value;
    demoState.sophon.unfolded = value >= SOPHON_DECODE_THRESHOLD && Boolean(decodedDetails);
  }

  function clearSophon() {
    if (sophon) {
      scene.remove(sophon.group);
      sophon.dispose();
      sophon = null;
    }
    unfoldAnimating = false;
    lastUnfoldValue = 0;
    syncUnfoldUi(0);
  }

  function clearCarrier() {
    carrierPositions = null;
    carrierIndices = null;
    carrierTriangles = null;
    lastExportIncludedCarrier = false;
    hidePlaintext();
    clearSophon();
    protection.visible = true;
    demoState.protectionShell = true;
    setSophonControlsEnabled(false);
    setSophonStatus("脑袋闭合，智子不可见。", "locked");
  }

  function installCarrier(carrier) {
    clearCarrier();
    carrierPositions = Float32Array.from(carrier.positions);
    carrierIndices = Uint32Array.from(carrier.indices);
    carrierTriangles = Uint32Array.from(carrier.triangles);
    protection.visible = false;
    demoState.protectionShell = false;
    sophon = createSophon({
      center: shellCenter,
      radius: 0.012,
      cameraTarget: cutawayCamera,
    });
    scene.add(sophon.group);
    sophon.setUnfold(0);
    sophon.setDecodedData(null);
    setSophonControlsEnabled(true);
    syncUnfoldUi(0);
    setSophonStatus("智子处于折叠态，信息不可读。", "locked");
  }

  function applyCutaway(progress) {
    cutawayProgress = progress;
    const open = progress > 0.001;
    demoState.cutaway = progress >= 0.999;
    closeCutawayButton.hidden = !decoderUnlocked;
    const planes = open ? [clipPlane] : [];
    clipPlane.constant = CLIP_START * (1 - progress);
    skinMaterial.clippingPlanes = planes;
    corneaMaterial.clippingPlanes = planes;
    skinMaterial.side = open ? THREE.DoubleSide : THREE.FrontSide;
    skinMaterial.needsUpdate = true;
    corneaMaterial.needsUpdate = true;
    camera.position.lerpVectors(defaultCamera, cutawayCamera, progress);
    controls.target.lerpVectors(lookAt, shellCenter, progress);
    controls.update();
  }

  function startCutaway(target) {
    cutawayFrom = cutawayProgress;
    cutawayTo = target;
    cutawayStart = performance.now();
    cutawayAnimating = true;
    controls.enabled = false;
  }

  function applyUnfold(value) {
    if (sophon) {
      sophon.setUnfold(value);
    }
    syncUnfoldUi(value);
    const unfolding = value > lastUnfoldValue + 1e-6;
    lastUnfoldValue = value;
    if (value >= SOPHON_DECODE_THRESHOLD) {
      decodeIfNeeded();
    } else if (decodedDetails || watermarkTextInput.value) {
      hidePlaintext();
      setSophonStatus("智子处于折叠态，信息不可读。", "locked");
      setDecoderStatus("保护层已打开，智子处于折叠态。", "ok");
      setWatermarkResult("智子尚未展开，请先展开智子。", "idle");
    } else if (decoderUnlocked) {
      setSophonStatus("智子处于折叠态，信息不可读。", "locked");
      setDecoderStatus("保护层已打开，智子处于折叠态。", "ok");
      if (unfolding && value > 0) {
        setWatermarkResult("智子正在展开，达到阈值后才会解码。", "idle");
      } else {
        setWatermarkResult("智子尚未展开，请先展开智子。", "idle");
      }
    }
  }

  function startUnfold(target) {
    unfoldFrom = demoState.sophon.unfold;
    unfoldTo = target;
    unfoldStart = performance.now();
    unfoldAnimating = true;
  }

  function decodeIfNeeded() {
    if (!decoderUnlocked || !carrierPositions || !carrierIndices) {
      return;
    }
    if (demoState.sophon.unfold < SOPHON_DECODE_THRESHOLD) {
      return;
    }
    if (decodedDetails) {
      return;
    }
    try {
      const details = extractWatermarkDetails(openedPositions(), carrierIndices);
      if (!details.crcOk) {
        throw new Error("水印校验失败");
      }
      decodedDetails = details;
      if (sophon) {
        sophon.setDecodedData(details);
      }
      showPlaintext(details);
      demoState.sophon.unfolded = true;
      setSophonStatus("智子已展开，水印已从原始载体解码。", "ok");
      setDecoderStatus("保护层已打开，智子已低维展开。", "ok");
      setWatermarkResult(`展开后解码：${details.text}`, "ok");
    } catch (error) {
      hidePlaintext();
      demoState.watermark.match = false;
      setWatermarkResult(`展开后仍未能解出：${error.message || error}`, "bad");
    }
  }

  function lockDecoder(reason) {
    decoderUnlocked = false;
    demoState.decoder.unlocked = false;
    demoState.decoder.failed = Boolean(reason);
    demoState.decoder.reason = reason || null;
    hidePlaintext();
    lastExportIncludedCarrier = false;
    lastObjText = null;
    clearCarrier();
    closeCutawayButton.hidden = true;
    cutawayAnimating = false;
    applyCutaway(0);
    controls.enabled = true;
    if (reason) {
      setDecoderStatus(reason, "bad");
      setWatermarkResult("脑袋保持闭合，颅内水印读不出来。", "bad");
    } else {
      setDecoderStatus("脑袋保持闭合，颅内内容读不出来。", "locked");
      setWatermarkResult("脑袋保持闭合，颅内水印读不出来。", "idle");
    }
  }

  function unlockDecoder(result) {
    if (!result.carrier) {
      lockDecoder(LOCKED_MESSAGE);
      return;
    }
    installCarrier(result.carrier);
    decoderUnlocked = true;
    demoState.decoder.unlocked = true;
    demoState.decoder.failed = false;
    demoState.decoder.reason = null;
    closeCutawayButton.hidden = false;
    hidePlaintext();
    startCutaway(1);
    setDecoderStatus("保护层已打开，智子处于折叠态。", "ok");
    setWatermarkResult("智子尚未展开，请先展开智子。", "idle");
  }

  function openedPositions() {
    if (!carrierPositions) {
      throw new Error("颅内载体尚未释放");
    }
    const positions = new Float32Array(current.length + carrierPositions.length);
    positions.set(current, 0);
    positions.set(carrierPositions, current.length);
    return positions;
  }

  async function recordDecoderAction(id) {
    if (decoderUnlocked) {
      return;
    }
    const intensity = id === "neutral" ? 100 : Number(intensityInput.value);
    try {
      const result = await postDecoder("/api/decoder/action", { action: id, intensity });
      if (!result.ok) {
        lockDecoder(LOCKED_MESSAGE);
        return;
      }
      if (result.complete) {
        unlockDecoder(result);
        return;
      }
      setDecoderStatus("脑袋保持闭合，颅内内容读不出来。", "locked");
      setWatermarkResult("脑袋保持闭合，颅内水印读不出来。", "idle");
    } catch (error) {
      lockDecoder(error.message || LOCKED_MESSAGE);
    }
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

  function closeAndReset() {
    postDecoder("/api/decoder/reset", {}).catch(() => {});
    if (sophon) {
      applyUnfold(0);
    }
    lockDecoder();
    controls.reset();
    controls.update();
  }

  resetViewButton.addEventListener("click", () => {
    closeAndReset();
  });
  closeCutawayButton.addEventListener("click", () => {
    closeAndReset();
  });
  unfoldButton.addEventListener("click", () => {
    if (!decoderUnlocked || !sophon) {
      return;
    }
    startUnfold(1);
  });
  foldButton.addEventListener("click", () => {
    if (!decoderUnlocked || !sophon) {
      return;
    }
    startUnfold(0);
  });
  unfoldSlider.addEventListener("input", () => {
    if (!decoderUnlocked || !sophon) {
      return;
    }
    unfoldAnimating = false;
    applyUnfold(Number(unfoldSlider.value) / 100);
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
    lastExportIncludedCarrier = decoderUnlocked && Boolean(carrierPositions);
    if (lastExportIncludedCarrier) {
      const positions = openedPositions();
      const triangles = new Uint32Array(
        closedExportTriangles.length + carrierTriangles.length
      );
      triangles.set(closedExportTriangles, 0);
      for (let i = 0; i < carrierTriangles.length; i += 1) {
        triangles[closedExportTriangles.length + i] = carrierTriangles[i] + shellEnd;
      }
      lastObjText = meshToObj(positions, triangles, `${selected} opened cranial watermark`);
    } else {
      lastObjText = meshToObj(current, closedExportTriangles, `${selected} closed head`);
    }
    const blob = new Blob([lastObjText], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `gnm-head-${selected}.obj`;
    link.click();
    URL.revokeObjectURL(url);
    if (decoderUnlocked) {
      setWatermarkResult("已导出打开后的网格 OBJ，载体坐标保持原始未变形数据。", "ok");
    } else {
      setWatermarkResult("已导出闭合网格 OBJ。脑袋保持闭合，颅内水印读不出来。", "idle");
    }
    return lastObjText;
  }

  function requireReadable() {
    if (!decoderUnlocked || !carrierIndices) {
      throw new Error("脑袋保持闭合，颅内水印读不出来");
    }
    if (demoState.sophon.unfold < SOPHON_DECODE_THRESHOLD) {
      throw new Error(FOLDED_EXTRACT_MESSAGE);
    }
  }

  function extractFromPositions(positions, source) {
    requireReadable();
    const extracted = extractWatermark(positions, carrierIndices);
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
      requireReadable();
      if (lastObjText && lastExportIncludedCarrier) {
        extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ");
      } else {
        extractFromPositions(openedPositions(), "当前网格");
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
      requireReadable();
      const text = await file.text();
      lastObjText = text;
      lastExportIncludedCarrier = decoderUnlocked;
      extractFromPositions(parseObjVertices(text), file.name);
    } catch (error) {
      demoState.watermark.match = false;
      setWatermarkResult(error.message || String(error), "bad");
    }
  });

  demoState.exportObj = exportCurrentObj;
  demoState.extractWatermark = () => {
    requireReadable();
    if (lastObjText && lastExportIncludedCarrier) {
      return extractFromPositions(parseObjVertices(lastObjText), "导出的 OBJ");
    }
    return extractFromPositions(openedPositions(), "当前网格");
  };
  demoState.getLastObj = () => lastObjText;

  await postDecoder("/api/decoder/reset", {});
  lockDecoder();
  commitPositions();
  demoState.ready = true;
  setStatus("当前表情：中性", "ready");

  function tick(now) {
    if (morphing) {
      const t = Math.min(1, (now - morphStart) / MORPH_MS);
      lerpPositions(current, morphFrom, morphTo, easeInOut(t));
      if (t >= 1) {
        morphing = false;
      }
      commitPositions();
    }
    if (cutawayAnimating) {
      const t = Math.min(1, (now - cutawayStart) / CUTAWAY_MS);
      applyCutaway(cutawayFrom + (cutawayTo - cutawayFrom) * easeInOut(t));
      if (t >= 1) {
        cutawayAnimating = false;
        controls.enabled = true;
      }
    }
    if (unfoldAnimating) {
      const t = Math.min(1, (now - unfoldStart) / UNFOLD_MS);
      applyUnfold(unfoldFrom + (unfoldTo - unfoldFrom) * easeInOut(t));
      if (t >= 1) {
        unfoldAnimating = false;
      }
    }
    if (sophon) {
      sophon.update(now / 1000);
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
