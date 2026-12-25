import * as THREE from "three";

const SLICES = 36;
const STACKS = 22;
const BOARD_WIDTH = 0.132;
const BOARD_HEIGHT = 0.0825;
const UNFOLD_OFFSET = new THREE.Vector3(0.072, 0.008, 0.052);
const DECODE_THRESHOLD = 0.85;
const FOLDED_TEX_SIZE = 512;
const UNFOLD_TEX_W = 1024;
const UNFOLD_TEX_H = 640;

function clamp01(value) {
  return Math.min(1, Math.max(0, value));
}

function hash2(x, y) {
  let n = Math.imul(x * 374761393 + y * 668265263, 1274126177);
  n = (n ^ (n >>> 13)) >>> 0;
  return n / 4294967295;
}

function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function paintFoldedTexture(canvas) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  const gradient = ctx.createRadialGradient(
    width * 0.38,
    height * 0.32,
    width * 0.04,
    width * 0.5,
    height * 0.5,
    width * 0.62
  );
  gradient.addColorStop(0, "#2a2d33");
  gradient.addColorStop(0.45, "#121418");
  gradient.addColorStop(1, "#050608");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(168, 132, 52, 0.16)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 16; i += 1) {
    const p = (i / 16) * width;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(width, p);
    ctx.stroke();
  }

  ctx.strokeStyle = "rgba(196, 158, 64, 0.22)";
  for (let ring = 1; ring <= 7; ring += 1) {
    ctx.beginPath();
    ctx.arc(width * 0.5, height * 0.5, ring * width * 0.06, 0, Math.PI * 2);
    ctx.stroke();
  }

  for (let y = 0; y < 48; y += 1) {
    for (let x = 0; x < 48; x += 1) {
      const n = hash2(x + 3, y + 11);
      if (n < 0.82) {
        continue;
      }
      const px = ((x + 0.5) / 48) * width + (hash2(x, y + 19) - 0.5) * 6;
      const py = ((y + 0.5) / 48) * height + (hash2(x + 7, y) - 0.5) * 6;
      const glow = 0.18 + n * 0.35;
      ctx.fillStyle = `rgba(214, 176, 78, ${glow.toFixed(3)})`;
      ctx.fillRect(px, py, 1.4, 1.4);
    }
  }
}

function bitColor(index, details) {
  const headerBits = 48;
  const payloadBits = details.length * 8;
  if (index < headerBits) {
    return details.bits[index] ? "#6eb6ff" : "#1b3a5c";
  }
  if (index < headerBits + payloadBits) {
    return details.bits[index] ? "#e0b15a" : "#5a4318";
  }
  return details.bits[index] ? "#7dcea0" : "#1e4a34";
}

function paintUnfoldedTexture(canvas, details, fade) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.globalAlpha = fade;
  ctx.strokeStyle = "#c9a227";
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, width - 20, height - 20);
  ctx.strokeStyle = "rgba(201, 162, 39, 0.35)";
  ctx.lineWidth = 2;
  ctx.strokeRect(22, 22, width - 44, height - 44);

  ctx.fillStyle = "#f0d78a";
  ctx.font = "600 28px 'PingFang SC', 'Noto Sans SC', sans-serif";
  const crcLabel = details.crcOk ? "CRC16 OK" : "CRC16 FAIL";
  ctx.fillText(
    `SOPHON · 低维展开态  |  MAGIC ${details.magicHex}  |  VER ${details.version}  |  ${crcLabel}`,
    40,
    62
  );

  const cols = 16;
  const rows = Math.ceil(details.bits.length / cols);
  const gridLeft = 56;
  const gridTop = 92;
  const gridWidth = width - 112;
  const gridHeight = 400;
  const cellW = gridWidth / cols;
  const cellH = gridHeight / Math.max(rows, 1);
  const centers = [];

  for (let i = 0; i < details.bits.length; i += 1) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = gridLeft + col * cellW;
    const y = gridTop + row * cellH;
    ctx.fillStyle = bitColor(i, details);
    ctx.fillRect(x + 2, y + 2, cellW - 4, cellH - 4);
    centers.push({
      x: x + cellW / 2,
      y: y + cellH / 2,
      on: Boolean(details.bits[i]),
    });
  }

  ctx.strokeStyle = "rgba(232, 196, 92, 0.85)";
  ctx.lineWidth = 2;
  for (let i = 0; i < centers.length - 1; i += 1) {
    if (!centers[i].on || !centers[i + 1].on) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(centers[i].x, centers[i].y);
    ctx.lineTo(centers[i + 1].x, centers[i + 1].y);
    ctx.stroke();
  }

  ctx.fillStyle = "#f4efe2";
  ctx.font = "600 32px 'PingFang SC', 'Noto Sans SC', sans-serif";
  ctx.fillText(details.crcOk ? details.text : "校验失败", 40, height - 48);

  ctx.strokeStyle = "rgba(126, 182, 255, 0.18)";
  ctx.lineWidth = 1;
  for (let y = 28; y < height - 28; y += 6) {
    ctx.beginPath();
    ctx.moveTo(28, y);
    ctx.lineTo(width - 28, y);
    ctx.stroke();
  }
  ctx.restore();
}

function buildSeamSplitSphere(radius) {
  const cols = SLICES + 1;
  const rows = STACKS + 1;
  const vertexCount = cols * rows;
  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const lambdas = new Float32Array(vertexCount);
  const phis = new Float32Array(vertexCount);
  const indices = [];

  for (let row = 0; row < rows; row += 1) {
    const v = row / STACKS;
    const phi = (0.5 - v) * Math.PI;
    for (let col = 0; col < cols; col += 1) {
      const u = col / SLICES;
      const lambda = (u - 0.5) * Math.PI * 2;
      const index = row * cols + col;
      lambdas[index] = lambda;
      phis[index] = phi;
      uvs[index * 2] = u;
      uvs[index * 2 + 1] = 1 - v;
      const ring = radius * Math.cos(phi);
      positions[index * 3] = ring * Math.sin(lambda);
      positions[index * 3 + 1] = radius * Math.sin(phi);
      positions[index * 3 + 2] = ring * Math.cos(lambda);
    }
  }

  for (let row = 0; row < STACKS; row += 1) {
    for (let col = 0; col < SLICES; col += 1) {
      const a = row * cols + col;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return { geometry, lambdas, phis, cols, rows };
}

function curlVertex(lambda, phi, radius, t, target) {
  const remain = 1 - t;
  if (remain <= 1e-4) {
    target.set(radius * lambda, radius * phi, 0);
    return;
  }
  const rhoPhi = radius / remain;
  const latAngle = phi * remain;
  const y = rhoPhi * Math.sin(latAngle);
  const ring = rhoPhi * Math.cos(latAngle);
  const lonAngle = lambda * remain;
  const x = ring * Math.sin(lonAngle);
  const z = ring * Math.cos(lonAngle) - rhoPhi + radius * remain;
  target.set(x, y, z);
}

export function createSophon({ center, radius, cameraTarget }) {
  const shellCenter = new THREE.Vector3().fromArray(
    Array.isArray(center) ? center : center.toArray()
  );
  const lookTarget = new THREE.Vector3().fromArray(
    Array.isArray(cameraTarget) ? cameraTarget : cameraTarget.toArray()
  );
  const unfoldPosition = shellCenter.clone().add(UNFOLD_OFFSET);
  const foldedQuat = new THREE.Quaternion();
  const unfoldedQuat = new THREE.Quaternion();
  const orient = new THREE.Object3D();
  orient.position.copy(unfoldPosition);
  orient.up.set(0, 1, 0);
  // For a non-camera Object3D, lookAt aims local +Z at the target, so the
  // textured front of the board faces the cutaway camera.
  orient.lookAt(lookTarget);
  unfoldedQuat.copy(orient.quaternion);

  const group = new THREE.Group();
  group.position.copy(shellCenter);

  const meshData = buildSeamSplitSphere(radius);
  const foldedCanvas = makeCanvas(FOLDED_TEX_SIZE, FOLDED_TEX_SIZE);
  paintFoldedTexture(foldedCanvas);
  const foldedTexture = new THREE.CanvasTexture(foldedCanvas);
  foldedTexture.colorSpace = THREE.SRGBColorSpace;
  foldedTexture.anisotropy = 4;

  const unfoldCanvas = makeCanvas(UNFOLD_TEX_W, UNFOLD_TEX_H);
  const unfoldTexture = new THREE.CanvasTexture(unfoldCanvas);
  unfoldTexture.colorSpace = THREE.SRGBColorSpace;
  unfoldTexture.anisotropy = 4;

  const material = new THREE.MeshStandardMaterial({
    map: foldedTexture,
    metalness: 0.78,
    roughness: 0.22,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(meshData.geometry, material);
  group.add(mesh);

  const wireMaterial = new THREE.LineBasicMaterial({
    color: 0xc9a227,
    transparent: true,
    opacity: 0.55,
  });
  const wire = new THREE.LineSegments(
    new THREE.WireframeGeometry(meshData.geometry),
    wireMaterial
  );
  group.add(wire);

  const ringMaterialA = new THREE.MeshBasicMaterial({
    color: 0xd4af57,
    transparent: true,
    opacity: 0.9,
  });
  const ringMaterialB = ringMaterialA.clone();
  const ringA = new THREE.Mesh(
    new THREE.TorusGeometry(radius * 1.38, radius * 0.035, 8, 64),
    ringMaterialA
  );
  const ringB = new THREE.Mesh(
    new THREE.TorusGeometry(radius * 1.62, radius * 0.028, 8, 64),
    ringMaterialB
  );
  ringA.rotation.x = Math.PI * 0.42;
  ringB.rotation.y = Math.PI * 0.38;
  group.add(ringA, ringB);

  const scratch = new THREE.Vector3();
  let unfold = 0;
  let decoded = null;
  let lastFade = -1;

  function applyGeometry(t) {
    const positions = meshData.geometry.getAttribute("position");
    const scaleX = 1 + (BOARD_WIDTH / (Math.PI * 2 * radius) - 1) * t;
    const scaleY = 1 + (BOARD_HEIGHT / (Math.PI * radius) - 1) * t;
    for (let i = 0; i < meshData.lambdas.length; i += 1) {
      curlVertex(meshData.lambdas[i], meshData.phis[i], radius, t, scratch);
      positions.setXYZ(i, scratch.x * scaleX, scratch.y * scaleY, scratch.z);
    }
    positions.needsUpdate = true;
    meshData.geometry.computeVertexNormals();
    wire.geometry.dispose();
    wire.geometry = new THREE.WireframeGeometry(meshData.geometry);
  }

  function refreshTexture() {
    const fade =
      decoded && decoded.crcOk && unfold >= DECODE_THRESHOLD
        ? clamp01((unfold - DECODE_THRESHOLD) / (1 - DECODE_THRESHOLD))
        : 0;
    if (Math.abs(fade - lastFade) < 0.01 && fade !== 0 && fade !== 1) {
      return;
    }
    lastFade = fade;
    if (fade <= 0) {
      material.map = foldedTexture;
      material.needsUpdate = true;
      return;
    }
    paintFoldedTexture(unfoldCanvas);
    paintUnfoldedTexture(unfoldCanvas, decoded, fade);
    unfoldTexture.needsUpdate = true;
    material.map = unfoldTexture;
    material.needsUpdate = true;
  }

  function setUnfold(t) {
    unfold = clamp01(t);
    applyGeometry(unfold);
    group.position.lerpVectors(shellCenter, unfoldPosition, unfold);
    group.quaternion.slerpQuaternions(foldedQuat, unfoldedQuat, unfold);
    const folded = 1 - unfold;
    wireMaterial.opacity = 0.55 * folded;
    ringMaterialA.opacity = 0.9 * folded;
    ringMaterialB.opacity = 0.9 * folded;
    ringA.visible = folded > 0.04;
    ringB.visible = folded > 0.04;
    wire.visible = folded > 0.04;
    refreshTexture();
  }

  function setDecodedData(details) {
    decoded = details && details.crcOk ? details : null;
    lastFade = -1;
    refreshTexture();
  }

  function update(timeSec) {
    ringA.rotation.z = timeSec * 0.55;
    ringB.rotation.z = -timeSec * 0.72;
    ringA.rotation.y = timeSec * 0.18;
    ringB.rotation.x = -timeSec * 0.14;
  }

  function dispose() {
    meshData.geometry.dispose();
    wire.geometry.dispose();
    material.dispose();
    wireMaterial.dispose();
    ringA.geometry.dispose();
    ringB.geometry.dispose();
    ringMaterialA.dispose();
    ringMaterialB.dispose();
    foldedTexture.dispose();
    unfoldTexture.dispose();
  }

  setUnfold(0);
  return { group, setUnfold, setDecodedData, update, dispose };
}

export const SOPHON_DECODE_THRESHOLD = DECODE_THRESHOLD;
