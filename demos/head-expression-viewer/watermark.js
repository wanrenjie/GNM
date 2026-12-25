const MAGIC = [0x47, 0x4e, 0x4d, 0x57]; // GNMW
const VERSION = 1;
const DELTA = 4e-5;
const MAX_TEXT_BYTES = 48;

function crc16(bytes) {
  let crc = 0xffff;
  for (const byte of bytes) {
    crc ^= byte << 8;
    for (let i = 0; i < 8; i += 1) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

function encodePayload(text) {
  const encoded = new TextEncoder().encode(text);
  if (!encoded.length) {
    throw new Error("水印文字不能为空");
  }
  if (encoded.length > MAX_TEXT_BYTES) {
    throw new Error(`水印文字最多 ${MAX_TEXT_BYTES} 字节`);
  }
  const body = new Uint8Array(6 + encoded.length);
  body.set(MAGIC, 0);
  body[4] = VERSION;
  body[5] = encoded.length;
  body.set(encoded, 6);
  const crc = crc16(body);
  const payload = new Uint8Array(body.length + 2);
  payload.set(body, 0);
  payload[body.length] = (crc >> 8) & 0xff;
  payload[body.length + 1] = crc & 0xff;
  return payload;
}

function bytesToBits(bytes) {
  const bits = [];
  for (const byte of bytes) {
    for (let i = 7; i >= 0; i -= 1) {
      bits.push((byte >> i) & 1);
    }
  }
  return bits;
}

function bitsToBytes(bits) {
  const bytes = [];
  for (let i = 0; i + 7 < bits.length; i += 8) {
    let value = 0;
    for (let j = 0; j < 8; j += 1) {
      value = (value << 1) | bits[i + j];
    }
    bytes.push(value);
  }
  return Uint8Array.from(bytes);
}

function qimEmbed(value, bit, delta) {
  const shift = bit ? delta / 2 : 0;
  const lattice = Math.round((value - shift) / delta);
  return lattice * delta + shift;
}

function qimExtract(value, delta) {
  const period = ((value % delta) + delta) % delta;
  const dist0 = Math.min(period, delta - period);
  const dist1 = Math.abs(period - delta / 2);
  return dist1 < dist0 ? 1 : 0;
}

function decodePayload(bytes) {
  if (bytes.length < 8) {
    throw new Error("未找到完整水印头");
  }
  if (
    bytes[0] !== MAGIC[0] ||
    bytes[1] !== MAGIC[1] ||
    bytes[2] !== MAGIC[2] ||
    bytes[3] !== MAGIC[3]
  ) {
    throw new Error("未检测到网格水印");
  }
  if (bytes[4] !== VERSION) {
    throw new Error(`不支持的水印版本 ${bytes[4]}`);
  }
  const length = bytes[5];
  const end = 6 + length;
  if (bytes.length < end + 2) {
    throw new Error("水印数据被截断");
  }
  const body = bytes.subarray(0, end);
  const expected = (bytes[end] << 8) | bytes[end + 1];
  if (crc16(body) !== expected) {
    throw new Error("水印校验失败");
  }
  return new TextDecoder().decode(bytes.subarray(6, end));
}

export function embedWatermark(positions, carrierIndices, text) {
  const bits = bytesToBits(encodePayload(text));
  if (bits.length > carrierIndices.length) {
    throw new Error("内侧载体顶点不足以容纳这段文字");
  }
  const next = new Float32Array(positions);
  let maxMove = 0;
  for (let i = 0; i < bits.length; i += 1) {
    const vertex = carrierIndices[i];
    const offset = vertex * 3 + 2;
    const before = next[offset];
    const after = qimEmbed(before, bits[i], DELTA);
    next[offset] = after;
    maxMove = Math.max(maxMove, Math.abs(after - before));
  }
  return { positions: next, bitCount: bits.length, maxMove, delta: DELTA };
}

function readCarrierBits(positions, carrierIndices) {
  const maxBits = Math.min(carrierIndices.length, (6 + MAX_TEXT_BYTES + 2) * 8);
  const bits = [];
  for (let i = 0; i < maxBits; i += 1) {
    const vertex = carrierIndices[i];
    const offset = vertex * 3 + 2;
    if (offset >= positions.length) {
      throw new Error("网格缺少颅腔内载体顶点");
    }
    bits.push(qimExtract(positions[offset], DELTA));
  }
  return bits;
}

function toHex(bytes) {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0"))
    .join("")
    .toUpperCase();
}

export function extractWatermark(positions, carrierIndices) {
  const bits = readCarrierBits(positions, carrierIndices);
  const bytes = bitsToBytes(bits);
  const text = decodePayload(bytes);
  return { text, bitCount: bytesToBits(encodePayload(text)).length };
}

export function extractWatermarkDetails(positions, carrierIndices) {
  const rawBits = readCarrierBits(positions, carrierIndices);
  const rawBytes = bitsToBytes(rawBits);
  if (rawBytes.length < 8) {
    throw new Error("未找到完整水印头");
  }
  if (
    rawBytes[0] !== MAGIC[0] ||
    rawBytes[1] !== MAGIC[1] ||
    rawBytes[2] !== MAGIC[2] ||
    rawBytes[3] !== MAGIC[3]
  ) {
    throw new Error("未检测到网格水印");
  }
  const version = rawBytes[4];
  const length = rawBytes[5];
  const end = 6 + length;
  if (rawBytes.length < end + 2) {
    throw new Error("水印数据被截断");
  }
  const body = rawBytes.subarray(0, end);
  const crc = (rawBytes[end] << 8) | rawBytes[end + 1];
  const crcOk = crc16(body) === crc && version === VERSION;
  const bytes = rawBytes.subarray(0, end + 2);
  const bits = rawBits.slice(0, bytes.length * 8);
  const text = crcOk ? new TextDecoder().decode(rawBytes.subarray(6, end)) : "";
  return {
    text,
    bitCount: bits.length,
    bits,
    bytes: Array.from(bytes),
    magicHex: toHex(rawBytes.subarray(0, 4)),
    version,
    length,
    crcHex: crc.toString(16).toUpperCase().padStart(4, "0"),
    crcOk,
  };
}

export function parseObjVertices(objText) {
  const vertices = [];
  for (const rawLine of objText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line.startsWith("v ")) {
      continue;
    }
    const parts = line.split(/\s+/);
    vertices.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
  }
  if (vertices.length < 3) {
    throw new Error("OBJ 中没有顶点");
  }
  return Float32Array.from(vertices);
}

export function meshToObj(positions, triangleIndices, label) {
  const lines = [
    "# GNM Head mesh",
    `# ${label || "export"}`,
  ];
  for (let i = 0; i < positions.length; i += 3) {
    lines.push(
      `v ${positions[i].toFixed(8)} ${positions[i + 1].toFixed(8)} ${positions[i + 2].toFixed(8)}`
    );
  }
  for (let i = 0; i < triangleIndices.length; i += 3) {
    lines.push(
      `f ${triangleIndices[i] + 1} ${triangleIndices[i + 1] + 1} ${triangleIndices[i + 2] + 1}`
    );
  }
  return `${lines.join("\n")}\n`;
}

export const WATERMARK_DELTA = DELTA;
